"""goethe-engine serve: the OpenAI-compatible upstream goethed proxies to (stdlib http.server, one engine thread).

Routes: POST /v1/chat/completions, POST /v1/completions, POST /v1/messages (Anthropic) and /v1/messages/count_tokens, POST /v1/responses
(OpenAI Responses, stateless) (JSON or SSE) for a text model; the last two are chat requests in another shape, translated at this door; POST /v1/embeddings for an embedding model;
POST /v1/audio/transcriptions for an encoder-decoder (JSON {frames: [[f32] * F] * T, prompt: decoder ids, max_tokens}: the features the
model's encoder takes; greedy unless its pack check proved sampled transcription: then temperature and seed too); GET /v1/models, GET /health;
POST /tokenize and /detokenize (a text model's ids); GET /metrics (Prometheus text).
Requests from many handler threads join one Engine; the engine thread steps it (continuous batching) and fans the
token deltas out to per-request queues. Localhost by default."""
import argparse
import base64
import bisect
import hashlib
import hmac
import json
import math
import os
import platform
import queue
import re
import signal
import sys
import threading
import time
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import numerics_kw as NK, pack as P_, registry
from .errors import DeviceFault, EngineError, InvalidParameter, Refused
from .replicas import ReplicaSet
from .spec import caps_of
from .tokenizer import ByteTokenizer, HFTokenizer, Turn, calls, kinds

MAX_BODY = 8 << 20
UNSUPPORTED = ("functions", "function_call", "suffix", "best_of", "echo")
CHAT_ONLY = ("tools", "tool_choice", "parallel_tool_calls", "reasoning_effort")
# The body fields each route reads; any other non-null field is refused (unsupported_parameter), never silently ignored.
FIELDS = {"generate": ("model", "messages", "prompt", "stream", "stream_options", "user", "max_tokens", "max_completion_tokens", "temperature",
                       "top_p", "top_k", "seed", "n", "stop", "frequency_penalty", "presence_penalty", "response_format", "min_p",
                       "repetition_penalty", "logit_bias", "logprobs", "top_logprobs", "prompt_logprobs", "allowed_token_ids", "min_tokens", "priority",
                       "include_stop_str_in_output") +
                      UNSUPPORTED + CHAT_ONLY,
          "embed": ("model", "input", "encoding_format", "user", "normalize", "dimensions", "truncation")}


def known_fields(body, task):
    k = next((k for k, v in body.items() if v is not None and k not in FIELDS[task]), None)
    if k is not None:
        raise ApiError(400, f"{k} is not a parameter of this endpoint", code="unsupported_parameter", param=k)


class ApiError(Exception):
    """An HTTP error in the one shape every engine front door uses: {"error": {type, code (spec/errors.json), param, message}}."""

    def __init__(self, status, msg, kind="invalid_request_error", code=None, param=None):
        super().__init__(msg)
        self.status, self.kind, self.code, self.param = status, kind, code, param

    def body(self):
        return {"error": {"message": str(self), "type": self.kind, "param": self.param, "code": self.code}}


class Choice:
    """One output sequence: its turn's parts, stop strings on its content, the first tool call only when one_call, forced calls."""

    def __init__(self, tok, stops, fmt=None, one_call=False, prompt=(), keep_stop=False, min_tokens=0, forced=False):
        self.keep_stop, self.min_tokens = keep_stop, min_tokens   # include_stop_str_in_output: the stop string ends the content with it;
        # no stop string is looked for before min_tokens tokens (vLLM's rule)
        self.turn, self.stops, self.one_call, self.held, self.text, self.reasoning = Turn(tok, fmt, prompt), stops, one_call, "", "", ""
        self.forced = forced   # the content is forced calls (forced_calls): held whole, then read as calls
        self.calls, self.stopped, self.finish, self.ntok = [], False, None, 0
        self.lp, self.lp_sent, self.lp_off = [], 0, 0   # (token, (log-probability, top)) per token; how many a stream sent; text offset

    def feed(self, ids, final=False, lps=None):
        """The parts safe to send now; a completed stop string ends the content before it."""
        if self.stopped:
            return []
        self.ntok += len(ids)
        self.lp += zip(ids, lps or ())
        out, parts = [], list(self.turn.feed(ids, final))
        if self.forced:
            self.held += "".join(v for k, v in parts if k == "content")
            parts = [(k, v) for k, v in parts if k != "content"] + [("tool", c) for c in (final and calls(self.held, "parameters")) or ()]
            self.held = "" if any(k == "tool" for k, _ in parts) else self.held
        for k, v in parts:
            if k == "content":
                self.held += v
            elif k == "reasoning":
                self.reasoning += v
                out.append((k, v))
            elif not (self.one_call and self.calls):
                self.calls.append(dict(id="call_" + uuid.uuid4().hex[:24], type="function", function=v))
                out.append((k, dict(index=len(self.calls) - 1, **self.calls[-1])))
        cut = min(((i, len(s)) for s in self.stops if (i := self.held.find(s)) >= 0), default=None) if self.ntok >= self.min_tokens else None
        if cut:
            text, self.held, self.stopped, self.finish = self.held[:cut[0] + cut[1] * self.keep_stop], "", True, "stop"
        else:
            keep = 0 if final else len(self.held) if self.forced else max((len(s) - 1 for s in self.stops), default=0)
            text, self.held = self.held[:len(self.held) - keep], self.held[len(self.held) - keep:]
        if text:
            self.text += text
            out.append(("content", text))
        return out

    def unsent(self):
        """The logprobs a stream has not sent yet."""
        out, self.lp_sent = self.lp[self.lp_sent:], len(self.lp)
        return out


def message(m):
    """An OpenAI chat message as a template takes it: text content, tool call arguments parsed from their JSON string."""
    bad = lambda why: ApiError(400, why, code="invalid_parameter", param="messages")
    if not isinstance(m, dict) or not isinstance(m.get("role"), str):
        raise bad("each message needs a role")
    c = m.get("content")
    if isinstance(c, list):
        c = _text(c, ("text",))
    if not isinstance(c, str) and c is not None:
        raise bad("message content must be text")
    out = dict(role=m["role"], content=c or "", **{k: m[k] for k in ("name", "tool_call_id", "reasoning_content") if isinstance(m.get(k), str)})
    calls = m.get("tool_calls") or []
    if not isinstance(calls, list):
        raise bad("tool_calls must be a list")
    for tc in calls:
        f = tc.get("function") if isinstance(tc, dict) else None
        a = f.get("arguments") if isinstance(f, dict) else None
        try:
            a = json.loads(a) if isinstance(a, str) and a.strip() else a or {}
        except ValueError:
            raise bad("a tool call's arguments are not JSON")
        if not (isinstance(f, dict) and isinstance(f.get("name"), str) and isinstance(a, dict)):
            raise bad("a tool call needs function.name and object arguments")
        out.setdefault("tool_calls", []).append(dict(id=tc.get("id"), type="function", function=dict(name=f["name"], arguments=a)))
    return out


def chat_options(body, tok):
    """Template arguments of a chat request; tools the model may choose are refused when the engine cannot read its calls back (a
    forced call is read from the grammar's JSON, forced_calls)."""
    tools, choice = body.get("tools"), body.get("tool_choice")
    if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        raise ApiError(400, "tools must be a list of tool objects", code="invalid_parameter", param="tools")
    names = [(t.get("function") or {}).get("name") if isinstance(t.get("function"), dict) else None for t in tools or []]
    named = isinstance(choice, dict) and choice.get("type") == "function" and isinstance(choice.get("function"), dict)
    if choice not in (None, "auto", "none") and not ((choice == "required" or named and choice["function"].get("name") in names) and names
                                                     and all(isinstance(n, str) for n in names)):
        raise ApiError(400, "tool_choice is auto, none, required or {type: function, function: {name}} naming one of the tools, each "
                       "tool a function with a name", code="invalid_parameter", param="tool_choice")
    if tools and choice in (None, "auto") and "tool" not in kinds(tok.turn):
        raise ApiError(400, "tools are not supported: the engine cannot read this model's tool calls", code="unsupported_parameter", param="tools")
    kw = dict(tools=tools if tools and choice != "none" else None)
    if body.get("reasoning_effort") is not None:
        kw["reasoning_effort"] = body["reasoning_effort"]
    return kw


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
                raise ApiError(503, f"engine stopped: {self.dead}", "server_error", code="device_fault")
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
                    from .grammar import XGrammarCompiler
                    self.engine.grammar = XGrammarCompiler(getattr(self.tok, "t", None) or self.tok.pieces, self.tok.eos_ids,
                                                           self.engine.backend.vocab_size)
                except ImportError:
                    raise ApiError(400, "response_format and a forced tool_choice need the grammar extra: pip install 'goethe-engine[grammar]'",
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
            raise ApiError(503, "the engine changed while its metrics were read: retry", "server_error")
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
                raise ApiError(503, f"engine stopped: {self.dead}", "server_error", code="device_fault")
            if len(self.pending) >= limit:
                raise ApiError(429, "server overloaded: too many waiting requests", "server_error", code="server_overloaded")
            self.pending[rid] = q
        try:
            self.engine.add_request(rid, prompt, params, **kw)
        except BaseException as e:
            self.release(rid)
            if isinstance(e, ValueError):
                raise ApiError(400, str(e), code=getattr(e, "code", "invalid_request"), param=getattr(e, "param", None))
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


def parse_stop(v):
    if v is None:
        return ()
    v = [v] if isinstance(v, str) else v
    if not isinstance(v, list) or len(v) > 4 or not all(isinstance(s, str) and s for s in v):
        raise ApiError(400, "stop must be a non-empty string or up to 4 of them", code="invalid_parameter", param="stop")
    return tuple(v)


def response_format(rf):
    """The structured parameter of OpenAI's response_format (None for text)."""
    t = rf.get("type") if isinstance(rf, dict) else None
    if rf is None or t == "text":
        return None
    js = rf.get("json_schema") if t == "json_schema" else dict(schema={"type": "object"})
    schema = js.get("schema") if isinstance(js, dict) else None
    if t not in ("json_object", "json_schema") or not isinstance(schema, dict):
        raise ApiError(400, "response_format is text, json_object or json_schema with json_schema.schema an object", code="invalid_parameter",
                       param="response_format")
    return dict(kind="json_schema", spec=json.dumps(schema))


def forced_calls(body):
    """The structured parameter of a forced tool call (tool_choice required or a named function, checked by chat_options): JSON
    {name, parameters} per call, a list for required (one item without parallel calls), read back by tokenizer.calls; else None."""
    choice = body.get("tool_choice")
    if choice in (None, "auto", "none"):
        return None
    fs = [t["function"] for t in body.get("tools") or [] if isinstance(t, dict) and isinstance(t.get("function"), dict)]
    one = lambda f: {"type": "object", "properties": {"name": {"const": f["name"]}, "parameters": f.get("parameters") or {"type": "object"}},
                     "required": ["name", "parameters"], "additionalProperties": False}
    if choice != "required":
        return dict(kind="json_schema", spec=json.dumps(one(next(f for f in fs if f["name"] == choice["function"]["name"]))))
    s = dict(type="array", minItems=1, items={"anyOf": [one(f) for f in fs]}, **({"maxItems": 1} if body.get("parallel_tool_calls") is False else {}))
    return dict(kind="json_schema", spec=json.dumps(s))


def sampling(body, srv, chat=False):
    known_fields(body, "generate")
    for k in UNSUPPORTED:
        if body.get(k) not in (None, False):
            raise ApiError(400, f"{k} is not supported", code="unsupported_parameter", param=k)
    if body.get("include_stop_str_in_output") not in (None, True, False):
        raise ApiError(400, "include_stop_str_in_output is a boolean", code="invalid_parameter", param="include_stop_str_in_output")
    if body.get("prompt_logprobs") is not None and body.get("stream"):
        raise ApiError(400, "prompt_logprobs is not streamed: send it without stream", code="unsupported_parameter", param="prompt_logprobs")
    structured, forced = response_format(body.get("response_format")), chat and forced_calls(body)
    if structured and forced:
        raise ApiError(400, "response_format and a forced tool_choice both constrain the output: send one", code="invalid_parameter",
                       param="tool_choice")
    structured = structured or forced or None
    lp, top = body.get("logprobs"), body.get("top_logprobs")   # chat: a boolean and the top count; completions: the top count
    if chat:
        if lp not in (None, True, False):
            raise ApiError(400, "logprobs is a boolean (top_logprobs: how many top tokens)", code="invalid_parameter", param="logprobs")
        if top is not None and not (lp is True and isinstance(top, int) and not isinstance(top, bool) and 0 <= top <= 20):
            raise ApiError(400, "top_logprobs is 0 .. 20 with logprobs true", code="invalid_parameter", param="top_logprobs")
        lp = (top or 0) if lp else None
    elif top is not None:
        raise ApiError(400, "top_logprobs is a chat parameter (completions: logprobs is the top count)", code="unsupported_parameter",
                       param="top_logprobs")
    mt = body.get("max_completion_tokens", body.get("max_tokens"))
    req = dict(temperature=body.get("temperature", 1.0), top_p=body.get("top_p"), top_k=body.get("top_k"), seed=body.get("seed"),
               max_tokens=srv.ctx if mt is None else mt, n=body.get("n"), logprobs=lp,
               structured=structured, **{k: body.get(k) for k in ("min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "logit_bias",
                                                           "prompt_logprobs", "allowed_token_ids", "min_tokens", "priority")})
    from .sampling import from_request
    try:
        req = checked("generate", req, srv)
        if "structured" in req:
            srv.grammar()
        return from_request(req)
    except EngineError as e:   # the pack's refusal of a grammar names the field the client sent
        raise ApiError(400, str(e), code=e.code, param="response_format" if e.param == "structured" else e.param)


def checked(task, req, srv):
    """params.check against the served pack's bucket (the one mechanism of api.Model), as an HTTP 400 with the error code."""
    from . import params
    try:
        return params.check(task, req, getattr(getattr(srv.engine, "be", None) or getattr(srv.engine, "backend", None), "bucket", None))
    except EngineError as e:
        raise ApiError(400, str(e), code=e.code, param=e.param)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Writes are buffered and sent at each flush, without Nagle: a stream's opening (status, headers, first events) leaves with its first
    # token in one segment, so a relay that holds a small segment until the previous one is acknowledged (an ssh tunnel) costs no round
    # trip, and a kept-alive connection no delayed-ACK stall (40 ms per streamed request on loopback, measured).
    wbufsize, disable_nagle_algorithm, hold, srv = 1 << 16, True, False, None
    timeout = 60   # seconds a socket read or write may block: a silent or stalled client cannot hold a thread forever

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass   # the client went away: between requests on a kept-alive connection, or before the last flush

    def log_message(self, *a):
        pass

    def handle_one_request(self):
        self.command, self.status, self.tokens, self.rid, t0 = None, None, None, None, time.monotonic()
        try:
            super().handle_one_request()
        finally:
            if self.command:   # one line per request answered or dropped: status - when the client left before one went out
                print(f"access {self.command} {getattr(self, 'path', '').split('?')[0]} status={self.status or '-'} tokens={'-' if self.tokens is None else self.tokens} "
                      f"ms={(time.monotonic() - t0) * 1000:.0f} id={self.rid}", file=sys.stderr, flush=True)

    def parse_request(self):
        ok = super().parse_request()
        got = self.headers.get("X-Request-Id") if ok else None
        self.rid = got if got and RID.fullmatch(got) else uuid.uuid4().hex   # echoed on every answer, errors included
        return ok

    def send_response(self, code, message=None):
        self.status = code
        super().send_response(code, message)

    def end_headers(self):
        self.send_header("X-Request-Id", self.rid or uuid.uuid4().hex)
        super().end_headers()

    # --- plumbing
    def _json(self, status, obj):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, e):
        self._json(e.status, e.body())

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _sse(self, obj, event=None):
        raw = (f"event: {event}\n".encode() if event else b"") + b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
        if not self.hold:
            self.wfile.flush()

    def _authed(self):
        k = self.srv.key
        if not k:
            return True
        got = self.headers.get("Authorization", "")
        return hmac.compare_digest(got.encode(), f"Bearer {k}".encode())

    def do_GET(self):
        s, path = self.srv, self.path.split("?")[0]
        if path == "/health":
            return self._json(503, {"status": "dead", "error": s.dead}) if s.dead else self._json(200, {"status": "ok"})
        if not self._authed():
            return self._error(ApiError(401, "invalid api key", "authentication_error"))
        if path == "/metrics":
            try:
                raw = s.metrics_text().encode()
            except ApiError as e:
                return self._error(e)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            return self.wfile.write(raw)
        if path == "/v1/models":
            return self._json(200, {"object": "list", "data": [dict(id=s.name, object="model", created=s.created,
                                                                    owned_by="goethe-engine", max_model_len=s.ctx,
                                                                    kind=KIND_WORD["embedding" if s.embedding else "media" if s.media else "encoder-decoder" if s.seq2seq else "decoder"])]})
        if path.startswith("/v1/receipts/") and (r := next((r for r in [s.receipt, *s.old] if r and r["id"] == path[13:]), None)):
            return self._json(200, r)
        self._error(ApiError(404, f"no route {path}", "not_found_error"))

    def do_POST(self):
        with self.srv.lock:
            self.srv.active += 1
        try:
            self._post()
            self.wfile.flush()   # the answer is out before a draining shutdown counts it done
        finally:
            with self.srv.lock:
                self.srv.active -= 1

    def _post(self):
        path = self.path.split("?")[0]
        try:
            n = int(c) if (c := self.headers.get("Content-Length") or "0").isascii() and c.isdigit() else -1
            if not 0 <= n <= MAX_BODY:
                self.close_connection = True     # the body stays unread: the connection cannot carry another request
                raise ApiError(413, "body too large", code="invalid_request") if n > MAX_BODY else ApiError(400, "Content-Length must be a byte count",
                                                                                                    code="invalid_request")
            raw = self.rfile.read(n)             # read before any refusal, else a kept-alive connection parses it as the next request
            if not self._authed():
                raise ApiError(401, "invalid api key", "authentication_error")
            if path == "/v1/rl/weights" and self.srv.rl:   # the one admin route: there is none unless the mode is on
                return self._weights(raw)
            if path not in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/audio/transcriptions", "/v1/messages",
                            "/v1/messages/count_tokens", "/v1/responses", "/tokenize", "/detokenize"):
                raise ApiError(404, f"no route {path}", "not_found_error")
            kind = "embedding" if self.srv.embedding else "encoder-decoder" if self.srv.seq2seq else "media" if self.srv.media else "decoder"
            want = {"/v1/embeddings": ("embedding",), "/v1/audio/transcriptions": ("encoder-decoder", "media")}.get(path, ("decoder",))
            if kind not in want:
                word = KIND_WORD[kind]
                raise ApiError(400, f"{path}: this model is {'an' if word[0] in 'ae' else 'a'} {word} model, not "
                                    f"{' or '.join(('an ' if KIND_WORD[w][0] in 'ae' else 'a ') + KIND_WORD[w] for w in dict.fromkeys(want))} model",
                               code="unsupported_task")
            if self.srv.media:
                return self._transcribe_media(raw)
            try:
                body = json.loads(raw)
            except (ValueError, RecursionError):
                raise ApiError(400, "body is not JSON", code="invalid_request")
            if not isinstance(body, dict):
                raise ApiError(400, "body must be an object", code="invalid_request")
            if self.srv.dead:
                raise ApiError(503, f"engine stopped: {self.srv.dead}", "server_error", code="device_fault")
            if self.srv.embedding:
                return self._embeddings(body)
            if self.srv.seq2seq:
                return self._transcribe(body)
            if path.endswith("tokenize"):
                return self._tokenize(body, path == "/tokenize")
            if path.startswith("/v1/messages"):
                return self._messages(body)
            if path == "/v1/responses":
                return self._responses(body)
            self._complete(body, path.endswith("chat/completions"))
        except ApiError as e:
            self._error(e)
        except DeviceFault as e:   # embedding / media runners call the device on this thread: the handle is poisoned, stop serving
            self.srv.fault(e)
            self._error(ApiError(503, f"engine stopped: {self.srv.dead}", "server_error", code="device_fault"))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as e:   # this request's own failure (its tokenizer, its media): it alone gets a 500, the server serves on
            if self.status is None:
                self._error(ApiError(500, f"{type(e).__name__}: {e}", "server_error"))
            else:   # an answer is under way: only closing the connection ends it
                self.close_connection = True

    def _weights(self, raw):
        """POST /v1/rl/weights {"weights": path | [paths]}: swap the model's weights in place once the requests queued before it finished;
        {"policy": {version, sha256}, "receipt": id}. The paths are the server's own files (a trainer shares a disk with it)."""
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise ApiError(400, "body is not JSON", code="invalid_request")
        w = body.get("weights") if isinstance(body, dict) else None
        w = [w] if isinstance(w, str) else w
        if not (isinstance(w, list) and w and all(isinstance(x, str) for x in w)):
            raise ApiError(400, "weights is a file path or a list of them", code="invalid_parameter", param="weights")
        d = self.srv.weights_dir
        if d is None:
            raise ApiError(400, "no weights directory: serve --rl-weights-dir DIR names the one the server reads", code="refused", param="weights")
        w = [os.path.realpath(os.path.join(d, x)) for x in w]   # relative to it, or absolute inside it; links resolved
        if any(os.path.commonpath([d, x]) != d for x in w):
            raise ApiError(400, "weights must be files inside --rl-weights-dir", code="refused", param="weights")
        try:
            policy, r = self.srv.update(w)
        except DeviceFault:
            raise   # the engine stopped: 503 (_post)
        except EngineError as e:
            raise ApiError(400, str(e), code=e.code, param=e.param)
        self._json(200, dict(policy=policy, receipt=r["id"]))

    # --- embeddings
    def _embeddings(self, body):
        s, inp = self.srv, body.get("input")
        if body.get("encoding_format", "float") not in ("float", "base64"):
            raise ApiError(400, "encoding_format must be float or base64", code="invalid_parameter", param="encoding_format")
        if isinstance(inp, str) or (isinstance(inp, list) and inp and all(isinstance(t, int) for t in inp)):
            inp = [inp]
        if not isinstance(inp, list) or not inp or not all(isinstance(x, str) or (isinstance(x, list) and x and all(
                isinstance(t, int) for t in x)) for x in inp):
            raise ApiError(400, "input must be a string, a list of strings, a list of token ids or a list of such lists", code="invalid_parameter",
                           param="input")
        known_fields(body, "embed")
        items = [s.tok.embed_input(x) if isinstance(x, str) else x for x in inp]
        r = checked("embed", dict(normalize=body.get("normalize", True) is not False, dimensions=body.get("dimensions"),
                                  truncation=body.get("truncation")), s)
        if r.get("truncation") == "right":       # as api.Model.embed: cut each input to the longest the pack embeds
            be = getattr(s.engine, "be", None) or getattr(s.engine, "backend", None)
            items = [list(t)[:min(be.max_len, be.max_cols)] for t in items]
        try:
            res = s.engine.submit(items, norm=r["normalize"] and "dimensions" not in r).get(timeout=s.request_timeout)
        except P_.PackError as e:
            raise ApiError(400, str(e), code=e.code)
        except queue.Empty:
            raise ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
        if isinstance(res, DeviceFault):
            raise res
        if isinstance(res, BaseException):
            raise ApiError(500, f"{type(res).__name__}: {res}", "server_error")
        if "dimensions" in r:
            from .embed import normalize
            res = res[:, :r["dimensions"]]
            res = normalize(res) if r["normalize"] else res
        rows = []
        for i, r in enumerate(res):
            e = base64.b64encode(r.astype("<f4").tobytes()).decode() if body.get("encoding_format") == "base64" else r.tolist()
            rows.append(dict(object="embedding", index=i, embedding=e))
        n = self.tokens = sum(len(t) for t in items)
        self._json(200, dict(object="list", data=rows, model=s.name, usage=dict(prompt_tokens=n, total_tokens=n)))

    # --- transcriptions (media model): OpenAI multipart
    def _transcribe_media(self, raw):
        """POST /v1/audio/transcriptions, multipart/form-data: file (WAV in the core path; other containers through ffmpeg when it is on
        PATH), model, prompt (the instruction: only when the pack declares it), response_format json | text, temperature 0 only,
        language (only when declared). The prompt is the text model's chat template over the media marker and the instruction."""
        import email.parser
        s = self.srv
        ct = self.headers.get("Content-Type", "")
        if not ct.startswith("multipart/form-data"):
            raise ApiError(400, "body must be multipart/form-data (file, model, ...)", code="invalid_request")
        msg = email.parser.BytesParser().parsebytes(b"Content-Type: " + ct.encode() + b"\r\n\r\n" + raw)
        if not msg.is_multipart():
            raise ApiError(400, "multipart body without parts", code="invalid_request")
        fields, upload = {}, None
        for part in msg.get_payload():
            name = part.get_param("name", header="content-disposition")
            if name == "file":
                upload = part.get_payload(decode=True)
            elif name:
                fields[name] = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
        if not upload:
            raise ApiError(400, "file is required", code="invalid_parameter", param="file")
        for k in fields:
            if k not in ("model", "prompt", "response_format", "temperature", "language"):
                raise ApiError(400, f"{k} is not supported", code="unsupported_parameter", param=k)
        if fields.get("temperature") not in (None, "", "0", "0.0"):
            raise ApiError(400, "temperature: transcription is greedy (temperature 0 only)", code="unsupported_parameter", param="temperature")
        fmt = fields.get("response_format", "json")
        if fmt not in ("json", "text"):
            raise ApiError(400, "response_format must be json or text", code="invalid_parameter", param="response_format")
        bucket = s.engine.be.bucket
        req = {k: fields[k] for k in ("language",) if fields.get(k)}
        if fields.get("prompt"):
            req["instruction"] = fields["prompt"]
        r = checked("transcribe", req, s)
        instr = r.get("instruction", (bucket.get("io") or {}).get("instruction", s.instruction or ""))
        pcm = decode_audio(upload, s.engine.be.rate)
        max_new = (bucket.get("io") or {}).get("max_new_tokens") or max(1, bucket["maxctx"] // 4)
        try:
            with s.lock:
                prompt = s.engine.text.render(s.engine.be.marker + instr)
                ids = s.engine.transcribe([pcm], prompt, max_new)
                text = s.engine.text.detokenize(ids)
                usage = dict(input_tokens=s.engine.last_input, output_tokens=len(ids), total_tokens=s.engine.last_input + len(ids))
        except P_.PackError as e:
            raise ApiError(400, str(e), code=e.code)
        if fmt == "text":
            b = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("X-Usage", json.dumps(usage))          # a text reply carries its usage in a header
            self.end_headers()
            self.wfile.write(b)
            return
        self._json(200, dict(text=text, usage=usage))

    # --- transcriptions (encoder-decoder)
    def _transcribe(self, body):
        import numpy as np
        s = self.srv
        try:
            frames = np.asarray(body.get("frames"), dtype=np.float32)
            prompt = body.get("prompt")
            if not (isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt)):
                raise ValueError("prompt must be the decoder's start token ids")
            params = sampling(dict({k: v for k, v in body.items() if k != "frames"}, temperature=body.get("temperature", 0)), s)
            rid, q = s.submit(prompt, params, frames=frames)
        except (ValueError, TypeError, RuntimeError) as e:
            raise ApiError(400, str(e), code=getattr(e, "code", "invalid_request"), param=getattr(e, "param", None))
        deadline = None if s.request_timeout is None else time.monotonic() + s.request_timeout
        ids = []
        try:
            while True:
                wait = None
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                    wait = rem
                try:
                    o = q.get(timeout=wait)
                except queue.Empty:
                    raise ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                if o is None:
                    raise ApiError(503, f"engine stopped: {s.dead}", "server_error", code="device_fault")
                ids += o.token_ids
                if o.finished:
                    break
        except BaseException:
            s.cancel(rid)
            raise
        finally:
            s.release(rid)
        self._json(200, dict(text=s.tok.decode(ids), tokens=ids))

    # --- completions
    def _prompt(self, body, chat):
        """(prompt ids, checkpoint: where a chat prompt's last message starts when the client may replace it next turn, else None)."""
        tok = self.srv.tok
        try:
            if chat:
                ms = body.get("messages")
                if not isinstance(ms, list) or not ms:
                    raise ApiError(400, "messages must be a non-empty list", code="invalid_parameter", param="messages")
                ms = [message(m) for m in ms]
                if not tok.tool_history and any(m.get("tool_calls") for m in ms):
                    raise ApiError(400, "earlier tool calls are not supported: this model's chat template leaves them out of the prompt",
                                   code="unsupported_parameter", param="messages")
                kw = chat_options(body, tok)
                return tok.chat_prompt(ms, checkpoint=ms[-1]["role"] != "tool", **kw)   # a tool result stays in the next turn
            k = next((k for k in CHAT_ONLY if body.get(k) is not None), None)
            if k:
                raise ApiError(400, f"{k} is a chat parameter: use /v1/chat/completions", code="unsupported_parameter", param=k)
            p = body.get("prompt")
            if isinstance(p, list) and len(p) == 1 and isinstance(p[0], str):
                p = p[0]
            if isinstance(p, str):
                return tok.encode(p), None
            if isinstance(p, list) and p and all(isinstance(t, int) and not isinstance(t, bool) for t in p):
                if not all(0 <= t < tok.vocab_size for t in p):
                    raise ApiError(400, f"prompt token ids are 0 .. {tok.vocab_size - 1}", code="invalid_parameter", param="prompt")
                return p, None
        except (KeyError, AttributeError, TypeError) as e:
            raise ApiError(400, f"bad request: {e}", code="invalid_request")
        except ValueError as e:
            raise ApiError(400, str(e), code="invalid_parameter", param=getattr(e, "param", None) or ("messages" if chat else "prompt"))
        raise ApiError(400, "prompt must be a string, a one-element list of one, or a list of token ids", code="invalid_parameter", param="prompt")

    def _complete(self, body, chat, fmt=None):
        s = self.srv
        prompt, mark = self._prompt(body, chat)
        params, stops = replace(sampling(body, s, chat), checkpoint=mark), parse_stop(body.get("stop"))
        if params.grammar and chat and s.tok.turn and (t := Turn(s.tok, s.tok.turn, prompt)).kind is not None:
            params = replace(params, grammar_after=t.close)   # the prompt opened a reasoning block: the output is constrained after it
        stream = bool(body.get("stream"))
        deadline = None if s.request_timeout is None else time.monotonic() + s.request_timeout
        rid, q = s.submit(prompt, params)
        last = time.perf_counter()
        w = (fmt or ChatOut)(self, body, chat, len(prompt))
        chs, closed, engine_done, plp, cached, started = {}, set(), set(), None, None, False
        try:
            while len(closed) < params.n:
                wait = 1.0
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                    wait = min(wait, rem)
                try:
                    o = q.get(timeout=wait)
                except queue.Empty:
                    if s.dead and not s.thread.is_alive():   # dead with a live loop: draining, this request still finishes
                        o = None
                    elif deadline is not None and time.monotonic() >= deadline:
                        raise ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                    else:
                        o = False
                if o is None:
                    raise ApiError(503, f"engine stopped: {s.dead}", "server_error", code="device_fault")
                if o is False:
                    if stream and not started:
                        self._sse_start()
                        self.hold = True
                        w.start(params.n)
                        self.hold = False
                        started = True
                    if started:
                        self.wfile.flush()
                    continue
                if o.finished and o.finish_reason == "error":
                    raise ApiError(500, o.error or "engine error", "server_error")
                if stream and not started:
                    self._sse_start()
                    self.hold = True    # the opening leaves with the first token, or alone after a second without one
                    w.start(params.n)
                    self.hold = False
                    started = True
                if o.finished:
                    engine_done.add(o.index)
                    w.policy = o.stats.get("policy")
                    if o.index == 0:
                        cached = o.stats.get("cached_tokens")
                plp = o.prompt_logprobs or plp
                if o.token_ids:   # serve's latencies: the request's first token, then each later one (a delta's gap shared by its tokens)
                    now, k = time.perf_counter(), len(o.token_ids)
                    for v in [(now - last) / k] * k if chs else [now - last]:
                        s.observe("inter_token_latency_seconds" if chs else "time_to_first_token_seconds", v)
                    last = now
                if o.index in closed:
                    continue
                if (c := chs.get(o.index)) is None:
                    c = chs[o.index] = Choice(s.tok, stops, dict(s.tok.turn, tools=body.get("tools")) if chat and s.tok.turn else None,
                                              body.get("parallel_tool_calls") is False, prompt, body.get("include_stop_str_in_output") is True,
                                              params.min_tokens, chat and forced_calls(body) is not None)
                parts = c.feed(o.token_ids, final=o.finished, lps=o.logprobs)
                if o.finished and not c.finish:
                    c.finish = "length" if o.finish_reason == "length" else "tool_calls" if c.calls else "stop"
                if c.finish:
                    closed.add(o.index)
                if stream:
                    for k, v in parts:
                        w.part(o.index, k, v, c)
                    if c.finish:
                        w.finish(o.index, c)
            if len(engine_done) < params.n:
                s.cancel(rid)   # a stop string ended the choices early: free the engine's work
            u = dict(prompt_tokens=len(prompt), completion_tokens=sum(c.ntok for c in chs.values()))
            u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
            self.tokens = u["completion_tokens"]
            if cached is not None:   # prompt tokens served from the prefix cache; absent when a stop string ended choice 0 before the engine did
                u["prompt_tokens_details"] = dict(cached_tokens=cached)
            if stream:
                w.done(u)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                b = w.body([chs[i] for i in sorted(chs)], u)
                if params.prompt_logprobs is not None:   # vLLM's shape: None for the first prompt token, then {id: {logprob,
                    b["prompt_logprobs"] = [None] + [{str(i): dict(logprob=x, decoded_token=s.tok.decode([i])) for i, x in [(t, lp)] + top}
                                                     for t, (lp, top) in zip(prompt[1:], (plp or [None])[1:])]   # decoded_token}} of it and the top n
                self._json(200, b)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):   # gone, or stalled past Handler.timeout: free the engine's work
            s.cancel(rid)
            self.close_connection = True
        except Exception as e:   # an ApiError, or this request's own failure (its tokenizer): it alone fails, its engine work is aborted
            s.cancel(rid)
            if not isinstance(e, ApiError):
                e = ApiError(500, f"{type(e).__name__}: {e}", "server_error")
            if started:   # headers are out: an error event, then end the stream
                w.error(e)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                raise e
        finally:
            s.release(rid)

    def _tokenize(self, body, enc):
        """POST /tokenize (a prompt, or chat messages through the template: the ids the model reads) and /detokenize (ids: their text)."""
        s = self.srv
        if enc:
            ids = self._prompt(body, "messages" in body)[0]
            return self._json(200, dict(tokens=ids, count=len(ids), max_model_len=s.ctx))
        ids = body.get("tokens")
        if not (isinstance(ids, list) and all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < s.tok.vocab_size for t in ids)):
            raise ApiError(400, "tokens must be a list of token ids", code="invalid_parameter", param="tokens")
        self._json(200, dict(prompt=s.tok.decode(ids)))

    def _messages(self, body):
        """POST /v1/messages (Anthropic Messages) and /v1/messages/count_tokens: the request as a chat request, the answer in Anthropic's shape."""
        chat = converted(from_anthropic, body)
        if self.path.split("?")[0].endswith("/count_tokens"):
            return self._json(200, dict(input_tokens=len(self._prompt(chat, True)[0])))
        self._complete(chat, True, MessagesOut)

    def _responses(self, body):
        """POST /v1/responses (OpenAI Responses, stateless: store and previous_response_id are not kept): the request as a chat request."""
        if body.get("previous_response_id"):
            raise ApiError(400, "previous_response_id is not supported: send the whole conversation as input", code="unsupported_parameter",
                           param="previous_response_id")
        self._complete(converted(from_responses, body), True, ResponsesOut)


def converted(conv, body):
    """conv(body): a request of the wrong shape is refused with a 400, as _prompt refuses a chat one."""
    try:
        return conv(body)
    except (KeyError, AttributeError, TypeError) as e:
        raise ApiError(400, f"bad request: {e}", code="invalid_request")


MEDIA_PARTS = ("image_url", "input_image", "image", "input_audio", "audio_url", "video_url", "file", "input_file", "document")   # parts no
# chat model here reads yet: refused, never dropped


def _text(c, kinds=("text", "input_text", "output_text"), param="messages"):
    """The text of a content value: a string, or the text parts of a list of parts; a media part is refused, never dropped."""
    if isinstance(c, str) or c is None:
        return c or ""
    for p in c:
        if isinstance(p, dict) and p.get("type") in MEDIA_PARTS:
            raise ApiError(400, f"a {p['type']} content part: this model reads text only", code="unsupported_parameter", param=param)
    return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in kinds)


def _call(cid, name, args):
    return dict(id=cid, type="function", function=dict(name=name, arguments=args if isinstance(args, str) else json.dumps(args or {})))


def _common(b, max_key):
    """The sampling fields both front doors share, under their chat names; the rest of what harnesses send (metadata, thinking, store...)
    is not a generation parameter and is dropped."""
    out = {k: b[k] for k in ("temperature", "top_p", "top_k", "stream", "parallel_tool_calls") if b.get(k) is not None}
    if b.get(max_key) is not None:
        out["max_tokens"] = b[max_key]
    if b.get("n") not in (None, 1):
        raise ApiError(400, "n must be 1 on this endpoint", code="unsupported_parameter", param="n")
    return out


def from_anthropic(b):
    """An Anthropic Messages request as a chat request: system, text, thinking, tool_use and tool_result blocks, custom tools; tool_choice
    any or tool forces a call (required, or the named function)."""
    ms = [dict(role="system", content=_text(b["system"]))] if b.get("system") else []
    for m in b.get("messages") or []:
        if not isinstance(m, dict):
            raise ApiError(400, "each message must be an object", code="invalid_parameter", param="messages")
        c = m.get("content")
        if not isinstance(c, list):
            ms.append(dict(role=m.get("role"), content=c))
            continue
        text, think, calls = _text(c, ()), "", []   # refuses media parts
        for p in (p for p in c if isinstance(p, dict)):
            t = p.get("type")
            if t == "text":
                text += p.get("text", "")
            elif t == "thinking":
                think += p.get("thinking", "")
            elif t == "tool_use":
                calls.append(_call(p.get("id"), p.get("name"), p.get("input")))
            elif t == "tool_result":
                ms.append(dict(role="tool", tool_call_id=p.get("tool_use_id"), content=_text(p.get("content"))))
        if text or think or calls:
            ms.append(dict(role=m.get("role"), content=text, **({"reasoning_content": think} if think else {}), **({"tool_calls": calls} if calls else {})))
    out = dict(_common(b, "max_tokens"), messages=ms)
    tools = [dict(type="function", function=dict(name=t["name"], description=t.get("description", ""), parameters=t.get("input_schema") or {}))
             for t in b.get("tools") or [] if isinstance(t, dict) and t.get("name") and t.get("type") in (None, "custom")]
    if tools:
        out["tools"] = tools
    if b.get("tool_choice"):
        c = b["tool_choice"]
        t = c.get("type")   # not an object: a malformed request (converted)
        out["tool_choice"] = dict(type="function", function=dict(name=c.get("name"))) if t == "tool" else \
            dict(auto="auto", any="required", none="none").get(t, c)   # another shape: refused as a chat tool_choice
        if c.get("disable_parallel_tool_use") is True:
            out["parallel_tool_calls"] = False
    if b.get("stop_sequences"):
        out["stop"] = b["stop_sequences"]
    return out


def from_responses(b):
    """An OpenAI Responses request as a chat request: instructions, input messages (developer as system), function_call and
    function_call_output items, function tools; reasoning items are the model's own past thinking and are not replayed."""
    ms = [dict(role="system", content=b["instructions"])] if b.get("instructions") else []
    items = b.get("input")
    for it in [dict(role="user", content=items)] if isinstance(items, str) else items or []:
        if not isinstance(it, dict):
            raise ApiError(400, "each input item must be an object", code="invalid_parameter", param="input")
        t = it.get("type", "message")
        if t == "message":
            ms.append(dict(role="system" if it.get("role") == "developer" else it.get("role"), content=_text(it.get("content"), param="input")))
        elif t == "function_call":
            call = _call(it.get("call_id"), it.get("name"), it.get("arguments"))
            if ms and ms[-1]["role"] == "assistant":
                ms[-1].setdefault("tool_calls", []).append(call)
            else:
                ms.append(dict(role="assistant", content="", tool_calls=[call]))
        elif t == "function_call_output":
            ms.append(dict(role="tool", tool_call_id=it.get("call_id"), content=_text(it.get("output"), param="input")))
    out = dict(_common(b, "max_output_tokens"), messages=ms)
    tools = [dict(type="function", function=dict(name=t["name"], description=t.get("description", ""), parameters=t.get("parameters") or {}))
             for t in b.get("tools") or [] if isinstance(t, dict) and t.get("type") == "function" and t.get("name")]
    if tools:
        out["tools"] = tools
    if b.get("tool_choice") is not None:
        c = b["tool_choice"]
        out["tool_choice"] = dict(type="function", function=dict(name=c.get("name"))) if isinstance(c, dict) else c
    return out


class ChatOut:
    """The OpenAI chat and text completion shapes, streamed (chunks, then [DONE]) or whole."""

    def __init__(self, h, body, chat, plen):
        self.h, self.chat = h, chat
        self.usage_on = bool((body.get("stream_options") or {}).get("include_usage"))
        self.cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        self.obj = "text_completion" if not chat else "chat.completion.chunk" if body.get("stream") else "chat.completion"
        self.lp_on = body.get("logprobs") not in (None, False) or h.srv.rl   # rl mode: always
        self.policy = None   # rl mode: the policy the request ran on, once a choice finished

    def mk(self, ch, receipt=False, **kw):
        r = self.h.srv.receipt_of(self.policy)
        fp = dict(system_fingerprint="fp_" + r["id"][5:]) if r else {}   # fp_<receipt id>: the id the receipt is served under
        return dict(id=self.cid, object=self.obj, created=int(time.time()), model=self.h.srv.name, choices=ch, **fp, **kw,
                    **(dict(x_goethe_receipt=r) if receipt else {}))

    def delta(self, i, k, v, c=None):
        lp = {"logprobs": self.lps(c, c.unsent())} if self.lp_on and c else {}
        if not self.chat:
            return dict(index=i, text=v, finish_reason=None, **lp)
        return dict(index=i, finish_reason=None, delta={"tool_calls": [v]} if k == "tool" else {"reasoning_content" if k == "reasoning" else "content": v},
                    **lp)

    def lps(self, c, got):
        """OpenAI's logprobs of (token, (log-probability, top)) entries: chat content items, or the completions arrays (text_offset
        continues over a stream's chunks)."""
        d = self.h.srv.tok.decode
        if self.chat:
            item = lambda t, x: dict(token=d([t]), logprob=x, bytes=list(d([t]).encode()))
            return dict(content=[dict(item(t, x), top_logprobs=[item(i, y) for i, y in top]) for t, (x, top) in got])
        toks, off = [d([t]) for t, _ in got], []
        for t in toks:
            off.append(c.lp_off)
            c.lp_off += len(t)
        return dict(tokens=toks, token_logprobs=[x for _, (x, _) in got], top_logprobs=[{d([i]): y for i, y in top} for _, (_, top) in got],
                    text_offset=off)

    def start(self, n):
        if self.chat:
            for i in range(n):
                self.h._sse(self.mk([dict(index=i, delta={"role": "assistant", "content": ""}, finish_reason=None)]))

    def part(self, i, k, v, c=None):
        self.h._sse(self.mk([self.delta(i, k, v, c)]))

    def finish(self, i, c):
        self.h._sse(self.mk([dict(self.delta(i, "content", "", c), finish_reason=c.finish)], receipt=True))

    def done(self, u):
        if self.usage_on:
            self.h._sse(self.mk([], usage=u))
        self.h._sse(b"[DONE]")

    def error(self, e):
        self.h._sse(e.body())
        self.h._sse(b"[DONE]")

    def body(self, chs, u):
        def final(i, c):
            lp = {"logprobs": self.lps(c, c.lp)} if self.lp_on else {}
            if not self.chat:
                return dict(index=i, text=c.text, finish_reason=c.finish, **lp)
            msg = dict(role="assistant", content=c.text if c.text or not c.calls else None)
            msg.update({k: v for k, v in (("reasoning_content", c.reasoning), ("tool_calls", c.calls)) if v})
            return dict(index=i, finish_reason=c.finish, message=msg, **lp)
        return self.mk([final(i, c) for i, c in enumerate(chs)], usage=u, receipt=True)


class MessagesOut:
    """Anthropic's Messages shape: thinking, text and tool_use content blocks; streamed as message_start, one start/delta/stop run per
    block, message_delta (stop_reason, output tokens) and message_stop."""
    STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}

    def __init__(self, h, body, chat, plen):
        self.h, self.plen, self.id, self.open, self.n, self.last = h, plen, "msg_" + uuid.uuid4().hex[:24], None, 0, None

    def ev(self, kind, **kw):
        self.h._sse(dict(type=kind, **kw), event=kind)

    def start(self, n):
        self.ev("message_start", message=dict(id=self.id, type="message", role="assistant", content=[], model=self.h.srv.name, stop_reason=None,
                                              stop_sequence=None, usage=dict(input_tokens=self.plen, output_tokens=0)))

    def close(self):
        if self.open:
            self.ev("content_block_stop", index=self.n)
            self.n, self.open = self.n + 1, None

    def part(self, i, k, v, c=None):
        if k == "tool":
            self.close()
            f = v["function"]
            self.ev("content_block_start", index=self.n, content_block=dict(type="tool_use", id=v["id"], name=f["name"], input={}))
            self.ev("content_block_delta", index=self.n, delta=dict(type="input_json_delta", partial_json=f["arguments"]))
            self.open = "tool"
            return self.close()
        kind = "thinking" if k == "reasoning" else "text"
        if self.open != kind:
            self.close()
            self.ev("content_block_start", index=self.n, content_block={"type": kind, kind: ""})
            self.open = kind
        self.ev("content_block_delta", index=self.n, delta={"type": f"{kind}_delta", kind: v})

    def finish(self, i, c):
        self.close()
        self.last = c

    def done(self, u):
        self.ev("message_delta", delta=dict(stop_reason=self.STOP[self.last.finish], stop_sequence=None), usage=usage_of(u))
        self.ev("message_stop")

    def error(self, e):
        self.ev("error", error=dict(type=e.kind, message=str(e)))

    def body(self, chs, u):
        c = chs[0]
        blocks = ([dict(type="thinking", thinking=c.reasoning, signature="")] if c.reasoning else []) + ([dict(type="text", text=c.text)] if c.text else [])
        blocks += [dict(type="tool_use", id=t["id"], name=t["function"]["name"], input=json.loads(t["function"]["arguments"] or "{}")) for t in c.calls]
        return dict(id=self.id, type="message", role="assistant", model=self.h.srv.name, content=blocks, stop_reason=self.STOP[c.finish],
                    stop_sequence=None, usage=usage_of(u))


def usage_of(u):
    """Anthropic's usage: input_tokens leaves out the prompt tokens served from the prefix cache, which cache_read_input_tokens counts."""
    cached = u.get("prompt_tokens_details", {}).get("cached_tokens")
    out = dict(input_tokens=u["prompt_tokens"] - (cached or 0), output_tokens=u["completion_tokens"])
    if cached is not None:
        out["cache_read_input_tokens"] = cached
    return out


class ResponsesOut:
    """OpenAI's Responses shape: reasoning, message and function_call output items; streamed as response.created, output_item.added,
    text deltas and output_item.done per item, then response.completed with the usage."""

    def __init__(self, h, body, chat, plen):
        self.h, self.id, self.items, self.open, self.created, self.finish_reason = h, "resp_" + uuid.uuid4().hex[:24], [], None, int(time.time()), None

    def ev(self, kind, **kw):
        self.h._sse(dict(type=kind, **kw), event=kind)

    def response(self, status, u=None, finish=None):
        r = dict(id=self.id, object="response", created_at=self.created, status=status, model=self.h.srv.name, output=self.items)
        if u is not None:
            r["usage"] = dict(input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"], total_tokens=u["total_tokens"],
                              output_tokens_details=dict(reasoning_tokens=0))
            if "prompt_tokens_details" in u:
                r["usage"]["input_tokens_details"] = u["prompt_tokens_details"]
        if finish == "length":
            r["status"], r["incomplete_details"] = "incomplete", dict(reason="max_output_tokens")
        return r

    @staticmethod
    def item(kind, text="", call=None):
        uid = uuid.uuid4().hex[:24]
        if kind == "tool":
            f = call["function"]
            return dict(type="function_call", id="fc_" + uid, call_id=call["id"], name=f["name"], arguments=f["arguments"], status="completed")
        if kind == "reasoning":
            return dict(type="reasoning", id="rs_" + uid, summary=[], content=[dict(type="reasoning_text", text=text)])
        return dict(type="message", id="msg_" + uid, role="assistant", status="completed", content=[dict(type="output_text", text=text, annotations=[])])

    def start(self, n):
        self.ev("response.created", response=self.response("in_progress"))

    def close(self):
        if self.open:
            self.ev("response.output_item.done", output_index=len(self.items) - 1, item=self.items[-1])
            self.open = None

    def part(self, i, k, v, c=None):
        kind = "reasoning" if k == "reasoning" else "tool" if k == "tool" else "message"
        if self.open != kind or kind == "tool":
            self.close()
            self.items.append(self.item(kind, call=v if kind == "tool" else None))
            self.ev("response.output_item.added", output_index=len(self.items) - 1, item=self.items[-1])
            self.open = kind
        it, at = self.items[-1], len(self.items) - 1
        if kind == "message":
            it["content"][0]["text"] += v
            self.ev("response.output_text.delta", item_id=it["id"], output_index=at, content_index=0, delta=v)
        elif kind == "reasoning":
            it["content"][0]["text"] += v
            self.ev("response.reasoning_text.delta", item_id=it["id"], output_index=at, content_index=0, delta=v)

    def finish(self, i, c):
        self.close()
        self.finish_reason = c.finish

    def done(self, u):
        self.ev("response.completed", response=self.response("completed", u, self.finish_reason))

    def error(self, e):
        self.ev("response.failed", response=dict(self.response("failed"), error=dict(code=e.code or e.kind, message=str(e))))

    def body(self, chs, u):
        c = chs[0]
        self.items = ([self.item("reasoning", c.reasoning)] if c.reasoning else []) + ([self.item("message", c.text)] if c.text else [])
        self.items += [self.item("tool", call=t) for t in c.calls]
        return self.response("completed", u, c.finish)


def decode_audio(data, rate):
    """float32 mono PCM at rate: a WAV at that rate in the core path (stdlib); anything else (another rate, mp3, flac, ogg) through
    ffmpeg when it is on PATH, else refused (code unsupported_media, HTTP 415)."""
    import shutil
    import subprocess
    import numpy as np
    from .media import read_wav
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            return read_wav(data, rate)
        except P_.PackError as e:
            if "Hz" not in str(e) or not shutil.which("ffmpeg"):
                raise ApiError(415 if "Hz" in str(e) else 400, str(e), code="unsupported_media", param="file")
    if not shutil.which("ffmpeg"):
        raise ApiError(415, f"the upload is not a {rate} Hz WAV and ffmpeg is not on PATH to convert it", code="unsupported_media", param="file")
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(rate), "pipe:1"],
                       input=data, capture_output=True, timeout=600)
    if r.returncode or not r.stdout:
        raise ApiError(415, f"ffmpeg could not decode the upload: {r.stderr.decode(errors='replace')[-200:]}", code="unsupported_media", param="file")
    return np.frombuffer(r.stdout, np.float32).copy()


def receipt_id(r):
    return "rcpt_" + hashlib.sha256(json.dumps({k: v for k, v in r.items() if k != "id"}, sort_keys=True).encode()).hexdigest()[:24]


def make_receipt(backend, args, policy=None):
    """The receipt of this open (computed once, here): what a client needs to re-verify the pack that answers. A field the open does not know is
    None, never a guess; a backend without a pack (the reference model, a mock) has pack None and tier "reference"."""
    from . import __version__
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


def build(args):
    """(engine, tokenizer, ctx) from the CLI args: a pack backend, or the CPU reference model with --ref."""
    from .scheduler import Config
    mode = getattr(args, "mode", None)   # a mode is a decoder engine's: not embedding, speech or data parallel
    if mode and (args.dp > 1 or (args.ref and args.ref_type != "decoder")):
        raise InvalidParameter(f"--mode {mode} runs one decoder engine: no --dp, no embedding or speech model", "mode")
    pool = args.kv_pool_tokens   # a pack's KV pool, checked before anything loads: it holds one request at the served context
    if pool is not None and args.ref:
        raise InvalidParameter("--kv-pool-tokens sizes a pack's KV pool; the reference model's is fixed", "kv_pool_tokens")
    if pool is not None and not (args.context_length and pool >= args.context_length):
        raise InvalidParameter(f"--kv-pool-tokens {pool} needs a --context-length of at most {pool}: the pool holds one request at the served context",
                               "kv_pool_tokens")
    budget = args.max_num_batched_tokens if args.max_num_batched_tokens is not None else Config.max_num_batched_tokens
    if args.long_prefill_token_threshold is not None and args.long_prefill_token_threshold > budget:
        raise InvalidParameter(f"--long-prefill-token-threshold {args.long_prefill_token_threshold} exceeds --max-num-batched-tokens {budget}",
                               "long_prefill_token_threshold")
    if args.ref and args.ref_type == "encoder-decoder":
        from .seq2seq import RefSeq2Seq, RefSeq2SeqBackend
        tok, ctx = ByteTokenizer(), args.context_length or 64
        seqs = args.max_running_requests or 4
        be = RefSeq2SeqBackend(RefSeq2Seq(vocab=257, seed=0), num_blocks=seqs * (-(-ctx // 4)) + 8, block_size=4, max_seqs=seqs)
        return registry.runner(be, Config(max_num_seqs=seqs, max_model_len=ctx), eos_ids=tok.eos_ids), tok, ctx
    if args.ref and args.ref_type == "embedding":
        from .embed import RefEmbed
        from .ref import RefModel
        tok, ctx = ByteTokenizer(), args.context_length or 64
        be = RefEmbed(RefModel(vocab=257, seed=0), max_cols=4 * ctx, max_seqs=args.max_running_requests or 8, max_len=ctx)
        return registry.runner(be, None), tok, ctx
    if args.ref:
        from .ref import RefModel, TorchBackend
        tok = ByteTokenizer()
        ctx = args.context_length or 512
        bs, seqs = 16, args.max_running_requests or 8
        be = TorchBackend(RefModel(vocab=tok.vocab_size, seed=0), num_blocks=seqs * (-(-ctx // bs)) + 8, block_size=bs,
                          max_seqs=seqs)
    else:
        if not (args.pack and args.weights):
            raise SystemExit("serve needs --pack FILE and --weights PATH... (or --ref for the CPU reference model)")
        if len(args.weights) > 2 and registry.pack_type(args.pack) != "media":
            raise SystemExit("--weights takes the target model (a GGUF file, or a checkpoint directory) and optionally a drafter file (speculative pair)")
        from . import api
        media = registry.pack_type(args.pack) == "media"         # a media model's weights are its projector and its text model
        def open_one(replica):
            return api.Model([args.pack] + list(args.overlay or []), args.weights if media else args.weights[0],
                           drafter=args.weights[1] if len(args.weights) > 1 and not media else None,
                           mesh=mesh_of({a: getattr(args, a) for a in RANK_AXES}, args.dp, args.device, replica), store=args.store, B=args.max_running_requests or 8, numerics=args.numerics, act=args.act, index=args.index,
                           kv=args.kv, pool_tokens=pool, mode=mode, config=dict(max_num_seqs=args.max_running_requests, max_model_len=args.context_length,
                                                                     max_num_batched_tokens=args.max_num_batched_tokens,
                                                                     long_prefill_token_threshold=args.long_prefill_token_threshold,
                                                                     kv_dtype=None if args.kv == "auto" else args.kv))
        mos = [open_one(i) for i in range(args.dp)]
        mo = mos[0]
        if len(mos) > 1 and mo.type != "decoder":
            raise SystemExit(f"--dp {args.dp}: only decoder packs run data parallel, not {mo.type}")
        if mo.type == "media":                   # the library tokenizes; the text model GGUF carries the template and the pieces
            return mo.runner, None, args.context_length or mo.backend.bucket["maxctx"]
        tdir = args.tokenizer or os.path.dirname(os.path.abspath(args.weights[0]))
        if not os.path.exists(os.path.join(tdir, "tokenizer.json")) and not args.tokenizer:
            raise SystemExit("no tokenizer: pass --tokenizer DIR (a Hugging Face tokenizer directory)")
        tok = HFTokenizer(tdir)
        if mo.type == "decoder":
            mo.runner = ReplicaSet([m.runner for m in mos]) if len(mos) > 1 else mo.runner
            mo.runner.eos = set(tok.eos_ids)        # the pack opens (and is verified) before the tokenizer is read
        ctx = mo.cfg.max_model_len if mo.cfg else args.context_length or mo.backend.max_len   # clamped to the handle's limit
        return mo.runner, tok, ctx
    seqs = min(args.max_running_requests or be.max_seqs, be.max_seqs)
    eng = registry.runner(be, Config(max_num_seqs=seqs, max_model_len=ctx, kv_dtype="f16" if args.kv == "auto" else args.kv, prefix_cache=caps_of(be).prefix_cache,
                                     long_prefill_token_threshold=args.long_prefill_token_threshold,
                                     **({"max_num_batched_tokens": args.max_num_batched_tokens} if args.max_num_batched_tokens is not None else {})),
                 eos_ids=tok.eos_ids, **({"mode": mode} if mode else {}))
    return eng, tok, ctx


RANK_AXES = tuple(a for a in P_.MESH_AXES if a != "dp")   # a flag each: the axes of one replica's lockstep group


def mesh_of(axes, dp, device, replica=0):
    """The mesh of dp replica `replica` over {axis: size} (RANK_AXES): one device (--device) alone; else its prod(sizes) devices of the
    ordinals 0 .. dp*prod(sizes)-1."""
    r = math.prod(axes.values())
    if r == dp == 1:
        return registry.Mesh.single(device)
    return registry.Mesh(tuple(range(replica * r, (replica + 1) * r)), axes)


def positive(v):
    """An integer flag that must be at least 1."""
    if not v.isdigit() or int(v) < 1:
        raise argparse.ArgumentTypeError(f"{v!r} is not an integer >= 1")
    return int(v)


def positive_float(v):
    """A finite float flag that must be strictly above 0."""
    try:
        x = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not a positive number")
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError(f"{v!r} must be a finite number > 0")
    return x


def parser():
    ap = argparse.ArgumentParser(prog="goethe-engine serve")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--context-length", type=int)
    ap.add_argument("--max-running-requests", type=int)
    ap.add_argument("--max-waiting-requests", type=positive, metavar="N",
                    help="maximum requests waiting beyond running capacity before rejecting with HTTP 429 (default: 4 x running)")
    ap.add_argument("--request-timeout", type=positive_float, metavar="S", default=3600.0,
                    help="per-request wall timeout in seconds before cancelling and returning HTTP 504 (default 3600: no handler waits forever)")
    ap.add_argument("--max-num-batched-tokens", type=positive, help="tokens one engine step runs at most (prefill chunks and decodes; default 2048)")
    ap.add_argument("--long-prefill-token-threshold", type=positive,
                    help="cap one long prompt's prefill chunk per step so decodes and short prompts share the step (default: uncapped)")
    ap.add_argument("--served-model-name")
    ap.add_argument("--api-key", default=os.environ.get("GOETHE_ENGINE_API_KEY"))
    ap.add_argument("--pack", metavar="FILE", help="signed kernel pack (.gcpack, signature in FILE.sig)")
    ap.add_argument("--weights", nargs="+", metavar="PATH", help="target weights, then a drafter's for a speculative pair (a media model: "
                                                                 "its projector, then its text model)")
    ap.add_argument("--instruction", help="media models: the transcription instruction when the pack's bucket declares none (io.instruction)")
    ap.add_argument("--tokenizer", metavar="DIR", help="Hugging Face tokenizer dir (default: the weights' dir)")
    ap.add_argument("--numerics", choices=NK.CHOICES, default=NK.DEFAULT,
                    help="the least a request accepts; the fastest bucket meeting it runs. tolerance (default): KL-bounded, an invariant bucket "
                         "meets it; invariant: independent of the batch (invariant-hp: 16-bit activations); reference: bitwise llama.cpp, one stream")
    ap.add_argument("--act", choices=("auto", "a8", "a16"), default="auto", help="activation precision of deterministic buckets")
    ap.add_argument("--kv", choices=("auto", *P_.KV_AXIS), default="auto", help="KV cache dtype (auto: f16 when the pack has it, else its fp8 or fp4)")
    ap.add_argument("--kv-pool-tokens", type=int, metavar="N", help="KV pool size in tokens instead of all free device memory (a pack's "
                                                                    "paged pool; at least --context-length, which it needs)")
    ap.add_argument("--mode", choices=sorted(registry.MODES), help="run the decoder engine in a mode (rl: rollouts whose logprobs a trainer reproduces; "
                                                                   "needs --numerics invariant or reference, no --dp)")
    ap.add_argument("--rl-weights-dir", metavar="DIR", help="--mode rl: the one directory POST /v1/rl/weights reads files from (unset: none)")
    ap.add_argument("--ref", action="store_true", help="CPU reference model (dev, tests)")
    ap.add_argument("--ref-type", choices=("decoder", "embedding", "encoder-decoder"), default="decoder", help="model type of the --ref model")
    ap.add_argument("--overlay", action="append", metavar="FILE", help="signed overlay of the pack (more arches, formats): repeatable")
    ap.add_argument("--store", metavar="DIR", help="pack 4 blob store directory (default $GOETHE_BLOB_STORE)")
    ap.add_argument("--index", metavar="DIR", help="the signed pack index (index.json, index.sig) whose entry's spec cell chooses a pair or "
                                                   "its target alone where the pack has no pack check record")
    ap.add_argument("--dp", type=positive, default=1, metavar="N", help="data parallel: N replicas of the pack on devices 0 .. N-1 (decoder packs), "
                                                                        "routed by cached prefix then load; --device is ignored")
    for a in RANK_AXES:
        ap.add_argument(f"--{a}", type=positive, default=1, metavar="N", help=f"{a} parallel: each replica's lockstep group spans N times the devices "
                        f"(a decoder pack with rank programs of that mesh, a platform that runs the axis); devices 0 .. dp*group-1, --device is ignored")
    ap.add_argument("--device", type=int, default=-1, help="device ordinal (default: the current device)")
    return ap


def make_server(args):
    eng, tok, ctx = build(args)   # an HFTokenizer compiled its chat template as it loaded (tool_history), not in the first request
    s = Server(eng, tok, args.served_model_name or "goethe-engine", ctx, args.api_key,
               max_waiting_requests=getattr(args, "max_waiting_requests", None),
               request_timeout=getattr(args, "request_timeout", None))
    s.instruction = getattr(args, "instruction", None)
    s.weights_dir = getattr(args, "rl_weights_dir", None) and os.path.realpath(args.rl_weights_dir)
    s.receipt = make_receipt(getattr(eng, "backend", None), args, getattr(eng, "policy", None))
    s.thread.start()
    s.watchdog.start()
    h = type("H", (Handler,), {"srv": s})
    httpd = ThreadingHTTPServer((args.host, args.port), h)
    httpd.daemon_threads = True
    return httpd, s


DRAIN_S = 30   # longest a shutdown waits for requests in flight (goethe's supervisor kills after its own grace)


def main(argv):
    args = parser().parse_args(argv)
    try:
        httpd, s = make_server(args)
    except EngineError as e:   # the pack, the device or a flag refuses: one line, never a traceback
        sys.exit(f"goethe-engine: {'pack ' if isinstance(e, Refused) else ''}REFUSED: {e}")
    print(f"goethe-engine serving {s.name} on http://{args.host}:{httpd.server_address[1]}", file=sys.stderr, flush=True)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=httpd.shutdown, daemon=True).start())   # shutdown waits for this thread
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:   # drain: no new connections, new requests and /health get 503, requests in flight finish (at most DRAIN_S)
        httpd.server_close()
        with s.lock:
            s.dead = s.dead or "shutting down"
        end = time.monotonic() + DRAIN_S
        while s.active and time.monotonic() < end:
            time.sleep(0.05)
        s.stop = True
