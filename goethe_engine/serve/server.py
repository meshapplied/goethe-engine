"""The Server: one engine thread fanning token deltas out to request queues, the watchdog, metrics and receipts."""
import bisect
import hashlib
import json
import math
import platform
import queue
import re
import sys
import threading
import time
import uuid

from ..core import numerics as NK
from ..core.errors import InvalidParameter
from . import openai as SO


GAUGES = ("running", "waiting", "kv_blocks_total", "kv_blocks_free", "kv_tree_blocks", "spec_acceptance", "step_seconds")   # Engine.metrics' levels; the rest are counts
STALL_FLOOR_S, STALL_STEPS = 30.0, 100   # the watchdog: a step may take STALL_STEPS x its bucket's priced step, never under the floor
RID = re.compile(r"[\w.:-]{1,128}")        # a client's X-Request-Id we echo; anything else is replaced
HIST = {"time_to_first_token_seconds": (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),   # serve's latencies: histogram bucket bounds
        "inter_token_latency_seconds": (0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1)}
OLD_RECEIPTS = 64   # rl mode: replaced receipts still served under their ids, the newest this many
KIND_WORD = {"decoder": "text", "embedding": "embedding", "encoder-decoder": "speech", "media": "speech"}   # the words customers see


class Server:
    def __init__(self, engine, tok, name, ctx, api_key=None, max_waiting_requests=None, request_timeout=None):
        if max_waiting_requests is not None and (isinstance(max_waiting_requests, bool) or not isinstance(max_waiting_requests, int) or max_waiting_requests < 1):
            raise InvalidParameter("max_waiting_requests must be an integer >= 1", "max_waiting_requests")
        if request_timeout is not None and (isinstance(request_timeout, bool) or not isinstance(request_timeout, (int, float))
                                            or not math.isfinite(request_timeout) or request_timeout <= 0):
            raise InvalidParameter("request_timeout must be a finite number > 0", "request_timeout")
        self.engine, self.tok, self.name, self.ctx, self.key = engine, tok, name, ctx, api_key
        self.max_waiting_requests = max_waiting_requests
        self.request_timeout = None if request_timeout is None else float(request_timeout)
        self.embedding = hasattr(engine, "submit") and hasattr(engine, "embed")
        self.seq2seq = hasattr(engine, "frames")
        self.media = hasattr(engine, "text") and hasattr(engine, "transcribe")      # MediaRunner: a media model (audio into a decoder)
        self.lock, self.glock, self.instruction = threading.Lock(), threading.Lock(), None   # glock: the grammar compiler's build only
        self.pending, self.wake, self.stop, self.dead, self.active = {}, threading.Event(), False, None, 0   # active: POSTs being answered
        self.created = int(time.time())
        self.receipt, self.old, self.weights_dir = None, [], None   # old: receipts an rl weight update replaced (OLD_RECEIPTS newest), still served
        self.rl = getattr(engine, "mode", None) == "rl"
        self.hist = {k: [[0] * (len(b) + 1), 0.0] for k, b in HIST.items()}   # per bucket (the last: above every bound), sum
        self.thread = threading.Thread(target=self._loop, daemon=True, name="engine")
        self.watchdog = threading.Thread(target=self._watch, daemon=True, name="watchdog")

    def _loop(self):
        try:
            while not self.stop:
                if self.embedding or self.media or not self.engine.has_work():   # embedding / media runners: no engine loop
                    self.wake.wait(0.05)
                    self.wake.clear()
                    continue
                for o in self.engine.step():
                    q = self.pending.get(o.rid)
                    if q is not None:
                        q.put(o)
        except BaseException as e:   # the engine is gone: every waiting request fails, /health turns 503
            self._die(f"{type(e).__name__}: {e}")

    def _die(self, why):
        with self.lock:   # submit checks dead under it: no request joins pending after this snapshot
            self.dead = self.dead or why
            qs = list(self.pending.values())
        for q in qs:
            q.put(None)

    def stall_s(self, e):
        """Seconds a decoder engine may hold work without finishing a step: STALL_STEPS x its bucket's priced step_us, at least STALL_FLOOR_S."""
        us = (getattr(e.backend, "bucket", None) or {}).get("step_us") or 0
        return max(STALL_FLOOR_S, STALL_STEPS * us / 1e6)

    def _watch(self, tick=1.0):
        """Liveness: an engine (each replica) with work pending that finished no step for its stall_s is hung (a device that never
        returns), which a step that raises never shows: dead, so /health is 503 and a supervisor restarts. Idle time does not count."""
        engines = [e for e in getattr(self.engine, "engines", None) or [self.engine] if hasattr(e, "stepped")]
        mark = [time.monotonic()] * len(engines)   # the last moment each engine was idle, else its start
        while not self.stop and not self.dead:
            time.sleep(tick)
            now = time.monotonic()
            for i, e in enumerate(engines):
                if not e.has_work():
                    mark[i] = now
                elif now - max(mark[i], e.stepped) > self.stall_s(e):
                    self._die(f"stalled: work pending and no step finished for {now - max(mark[i], e.stepped):.0f} s")

    def update(self, weights):
        """rl mode: swap the engine's weights once its queued requests finished (Engine.update_weights); the new policy, and the receipt that
        carries it replaces the current one (which stays served under its id)."""
        job = self.engine.update_weights(weights)
        self.wake.set()
        while not job.done.wait(1.0):
            if self.dead:
                raise SO.ApiError(503, f"engine stopped: {self.dead}", "server_error", code="device_fault")
        policy = job.result()
        r = self.receipt_of(policy)
        with self.lock:   # waiters wake in any order: the served receipt is the newest policy's
            new = policy["version"] > self.receipt["policy"]["version"]
            self.old.append(self.receipt if new else r)
            del self.old[:-OLD_RECEIPTS]
            self.receipt = r if new else self.receipt
        return policy, r

    def receipt_of(self, policy):
        """The receipt naming the policy a request ran on (rl mode: its final stats), else the open's."""
        r = self.receipt
        if not policy or r is None or r.get("policy") == policy:
            return r
        r = dict(r, policy=policy)
        r["id"] = receipt_id(r)
        return r

    def fault(self, e):
        """a device fault outside the engine loop (embedding, media): /health turns 503 and new requests are refused, so a supervisor restarts."""
        with self.lock:
            self.dead = self.dead or f"{type(e).__name__}: {e}"

    def grammar(self):
        """The engine's grammar compiler, built once from the tokenizer (O(vocab)) on the first request that needs one."""
        with self.glock:
            if self.engine.grammar is None:
                try:
                    from ..text.grammar import XGrammarCompiler
                    self.engine.grammar = XGrammarCompiler(getattr(self.tok, "t", None) or self.tok.pieces, self.tok.eos_ids,
                                                           self.engine.backend.vocab_size)
                except ImportError:
                    raise SO.ApiError(400, "response_format and a forced tool_choice need the grammar extra: pip install 'goethe-engine[grammar]'",
                                   code="unsupported_parameter", param="response_format")

    def observe(self, k, v):
        """One latency (seconds) into its histogram. O(log buckets)."""
        h = self.hist[k]
        with self.lock:
            h[0][bisect.bisect_left(HIST[k], v)] += 1
            h[1] += v

    def metrics_text(self):
        """Prometheus text exposition: the engine's counts and levels (Engine.metrics), then serve's latency histograms."""
        for _ in range(3):   # the engine thread may change the prefix tree while it is counted
            try:
                m = getattr(self.engine, "metrics", dict)()
                break
            except RuntimeError:
                continue
        else:
            raise SO.ApiError(503, "the engine changed while its metrics were read: retry", "server_error")
        out = []
        for k, v in m.items():
            n = f"goethe_engine_{k}" + ("" if k in GAUGES else "_total")
            out += [f"# TYPE {n} {'gauge' if k in GAUGES else 'counter'}", f"{n} {v}"]
        for k, b in HIST.items():
            n, (cs, total), acc = f"goethe_engine_{k}", self.hist[k], 0
            out.append(f"# TYPE {n} histogram")
            for le, c in zip([*b, "+Inf"], cs):
                acc += c
                out.append(f'{n}_bucket{{le="{le}"}} {acc}')
            out += [f"{n}_sum {total}", f"{n}_count {acc}"]
        return "\n".join(out) + "\n"

    def _max_inflight(self):
        cap = getattr(getattr(self.engine, "cfg", None), "max_num_seqs", None) or 1
        cap *= len(getattr(self.engine, "engines", ())) or 1   # data parallel: every replica runs its own lanes
        return cap + (self.max_waiting_requests or 4 * cap)   # default: 4 waiting per lane, so a burst gets 429s, not an unbounded queue

    def submit(self, prompt, params, **kw):
        rid, q, limit = uuid.uuid4().hex, queue.Queue(), self._max_inflight()
        with self.lock:
            if self.dead:
                raise SO.ApiError(503, f"engine stopped: {self.dead}", "server_error", code="device_fault")
            if len(self.pending) >= limit:
                raise SO.ApiError(429, "server overloaded: too many waiting requests", "server_error", code="server_overloaded")
            self.pending[rid] = q
        try:
            self.engine.add_request(rid, prompt, params, **kw)
        except BaseException as e:
            self.release(rid)
            if isinstance(e, ValueError):
                raise SO.ApiError(400, str(e), code=getattr(e, "code", "invalid_request"), param=getattr(e, "param", None))
            raise
        self.wake.set()
        return rid, q

    def release(self, rid):
        with self.lock:
            self.pending.pop(rid, None)

    def cancel(self, rid):
        self.release(rid)
        self.engine.abort(rid)
        self.wake.set()


def receipt_id(r):
    return "rcpt_" + hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "id"}, sort_keys=True).encode()).hexdigest()[:24]


def make_receipt(backend, args, policy=None):
    """The receipt of this open (computed once, here): what a client needs to re-verify the pack that answers. A field the open does not know is
    None, never a guess; a backend without a pack (the reference model, a mock) has pack None and tier "reference"."""
    from .. import __version__
    st, b = getattr(backend, "stage", None), getattr(backend, "bucket", None)
    r = dict(pack=getattr(st, "manifest_sha256", None), engine=__version__, platform=f"{sys.platform}/{platform.machine()}",
             arch=((b or {}).get("requires") or {}).get("arch"), tier="reference", det=None, check=None, signer=getattr(st, "keyid", None))
    if st is not None and b is not None:
        r["tier"], r["det"] = NK.tier(backend), args.numerics
        if getattr(args, "pack", None) and backend.record(args.pack):   # a passing record only: the file's bytes, as pack check wrote them
            with open(args.pack + ".check.json", "rb") as f:
                r["check"] = hashlib.sha256(f.read()).hexdigest()
    if policy:   # rl mode: the weights version that answers
        r["policy"] = policy
    r["id"] = receipt_id(r)
    return r
