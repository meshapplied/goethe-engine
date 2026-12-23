"""The rl mode: an RL rollout engine as a composition of the engine's own primitives, nothing parallel.

Rollout logprobs must equal what a trainer computes for the same tokens, so the mode asks for the numerics that make a token's row
independent of everything beside it (tier invariant or reference), returns the log-probability of every sampled token, scores a given
sequence through the prefill path (max_tokens 0 with prompt_logprobs), and swaps weights between steps with a policy version on every
answer. Off, the engine reads none of it."""
import math
import threading
from dataclasses import replace

from ..core import numerics as NK
from ..core.engine import Mode
from ..core.sampling import SamplingParams
from ..core.errors import DeviceFault, EngineError, InvalidParameter, Refused, UnsupportedParameter

# parameter -> the value that leaves the sampling distribution the model's own softmax, the one whose log the mode returns
OWN = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, logit_bias=(),
           allowed_token_ids=(), min_tokens=0, grammar=None)


def admit(p):
    """The request as the mode runs it: its sampled tokens' log-probabilities always returned, acceptance exact (a rejection-sampled
    round is not the target's own sample, so no trainer reproduces it), and sampled from the model's own distribution: a parameter that
    reshapes it (greedy included) would make the returned logprob not the sampled token's behaviour probability. A score samples nothing."""
    k = p.max_tokens and next((k for k, v in OWN.items() if getattr(p, k) != v), None)
    if k:
        raise UnsupportedParameter(f"rl mode samples from the model's own distribution (temperature 1, nothing else): {k} reshapes it, so the "
                                   "logprob returned would not be the sampled token's", k)
    if p.accept not in (None, "exact"):
        raise UnsupportedParameter("rl mode accepts drafts exactly: a rejection-sampled token is not the target's own sample", "accept")
    return replace(p, logprobs=0 if p.logprobs is None else p.logprobs, accept="exact")


def drive(e, reqs, after=()):
    """reqs [(rid, prompt, params)] to the end on engine e, request i added after after[i] steps (default: at once):
    {rid: (tokens, [log-probability of each], prompt log-probabilities [None, ...] or None, prompt tokens the cache served)}."""
    out, later, steps = {}, {r[0]: a for r, a in zip(reqs, list(after) + [0] * len(reqs))}, 0
    todo = list(reqs)
    while todo or e.has_work():
        for r in [r for r in todo if later[r[0]] <= steps]:
            e.add_request(*r)
            todo.remove(r)
        for o in e.step():
            if o.finish_reason == "error":
                raise RuntimeError(f"request {o.rid}: {o.error}")
            t = out.setdefault(o.rid, [[], [], None, 0])
            t[0] += o.token_ids
            t[1] += [x for x, _ in o.logprobs or []]
            t[2] = [None if x is None else x[0] for x in o.prompt_logprobs] if o.prompt_logprobs else t[2]
            t[3] = o.stats.get("cached_tokens", t[3]) if o.finished else t[3]
        steps += 1
    return {k: tuple(v) for k, v in out.items()}


def _gap(a, b):
    """Largest |difference| between two lists of log-probabilities; infinite when their lengths differ."""
    return float("inf") if len(a) != len(b) else max([abs(x - y) for x, y in zip(a, b)] or [0.0])


def check(e, only=None, requests=4, tokens=6, tol=0.0):
    """Do the log-probabilities of tokens a request sampled equal the ones the prefill path gives the same tokens, whatever else is batched?
    Runs `requests` seeded requests (sharing a prefix of blocks, so a prefix cache is hit) on the idle engine e:
      batch  each alone, then all together with staggered arrivals: the same tokens and logprobs
      phase  prompt + generated tokens scored (max_tokens 0: prefill rows, no cache), alone and all together: its logprob of each
             generated token equals the one decoding returned
    {"ok", "tol", "max_abs": {name: largest |difference| (inf: tokens or lengths differ)}, "cached_tokens"}; ok when every one is <= tol
    (0: bit for bit, what a batch-invariant backend owes). only: a subset of the names."""
    if requests < 2 or tokens < 1 or not 0 <= tol < math.inf:
        raise InvalidParameter("rl check needs requests >= 2 (a neighbour, a cache hit), tokens >= 1 and a finite tol >= 0", "requests")
    V, bs, cfg = e.backend.vocab_size, e.backend.geometry.block_size, e.cfg
    want = lambda k: only is None or k in only
    head = [1 + j * 5 % (V - 1) for j in range(max(2, min(2 * bs + 1, cfg.max_model_len // 4)))]
    prompts = [head + [1 + (i * 13 + j * 7) % (V - 1) for j in range(5)] for i in range(requests)]
    sp = lambda i: SamplingParams(max_tokens=tokens, temperature=1.0, seed=i + 1, ignore_eos=True, logprobs=0)
    m, step_s = dict(e.m), e.step_s
    alone = {i: drive(e, [(("rl", i), prompts[i], sp(i))])[("rl", i)] for i in range(requests)}
    gaps = {}
    if want("batch"):
        got = drive(e, [(("rl", i), prompts[i], sp(i)) for i in range(requests)], after=[i % 3 for i in range(requests)])
        gaps["batch"] = max(_gap(alone[i][1], got[("rl", i)][1]) if alone[i][0] == got[("rl", i)][0] else float("inf") for i in range(requests))
    if want("phase"):
        score = lambda i: (("rl", "score", i), prompts[i] + alone[i][0], SamplingParams(max_tokens=0, prompt_logprobs=0))
        one = [drive(e, [score(i)])[score(i)[0]][2][len(prompts[i]):] for i in range(requests)]
        gaps["phase"] = max(_gap(alone[i][1], one[i]) for i in range(requests))
        got = drive(e, [score(i) for i in range(requests)], after=[i % 3 for i in range(requests)])
        gaps["score_batch"] = max(_gap(one[i], got[score(i)[0]][2][len(prompts[i]):]) for i in range(requests))
    e.m.update(m)   # the check's requests are not the server's traffic
    e.step_s = step_s
    return dict(ok=all(g <= tol for g in gaps.values()), tol=tol, max_abs=gaps, cached_tokens=sum(a[3] for a in alone.values()))


class RL(Mode):
    """The rl mode's hooks (registry.MODES["rl"])."""
    host_params = frozenset({"logprobs"})   # one host function scores both phases: a device's float32 log-softmax is not the prefill scorer's float64

    def __init__(self):
        self.policy = None

    def open(self, e):
        """Refuse a backend below the invariant tier and a model whose logprobs are not finite; keep the prefix cache only where the check hit
        it and changed nothing (a check that hit nothing proved nothing: the cache goes off)."""
        t = NK.tier(e.backend)
        if NK.ORDER.index(t) < NK.ORDER.index("invariant"):
            raise Refused(f"rl mode needs numerics tier invariant or reference: this backend's is {t} (serve --numerics invariant)")
        m, step_s = dict(e.m), e.step_s
        lp = drive(e, [("rl", [1, 2, 3], SamplingParams(max_tokens=0, prompt_logprobs=0))])["rl"][2][1:]
        e.m.update(m)
        e.step_s = step_s
        e.kv.flush()
        if not all(map(math.isfinite, lp)):   # a NaN or inf weight reaches every row it touches: no policy, whatever backend holds it
            raise Refused(f"rl mode: this model's log-probabilities are not finite ({lp}): its weights are no policy")
        self.policy = dict(version=0, sha256=None)   # sha256 None until a weight update: the open's own weights are the pack's
        if not e.cfg.prefix_cache:   # allowed only where a cache hit is proved to change nothing
            return True
        r = check(e, only=("phase",))
        e.kv.flush()
        if not r["ok"]:
            raise Refused(f"rl mode: this backend's prefix cache changes logprobs (max {r['max_abs']['phase']:g}): open with prefix_cache=False")
        return bool(r["cached_tokens"])

    def admit(self, p):
        return admit(p)

    def stats(self):
        return {"policy": self.policy} if self.policy else {}

    def update(self, e, weights):
        if not e.caps.update_weights:
            raise Refused("this backend cannot update its weights in place")
        return Update(weights, self)


class Update:
    """A weight update queued on an engine (Engine.update_weights); the engine calls it once idle, on its own thread."""

    def __init__(self, weights, mode):
        self.weights, self.mode, self.done, self.policy, self.error = weights, mode, threading.Event(), None, None

    def __call__(self, e):
        try:
            sha = e.backend.update_weights(self.weights)   # verifies before it copies: a refusal leaves the old weights
            e.kv.flush()
            self.mode.policy = self.policy = dict(version=self.mode.policy["version"] + 1, sha256=sha)
        except DeviceFault as x:
            self.error = x
            raise   # the handle is poisoned: the engine stops, and the waiter sees the fault
        except EngineError as x:
            self.error = x
        except Exception as x:   # a file that is no tensor mapping, a backend's own bug: refused typed, never an untyped crash in the waiter
            self.error = Refused(f"weights refused: {type(x).__name__}: {x}")
        finally:
            self.done.set()

    def result(self, timeout=None):
        """The new policy, once the engine ran the update; its refusal raised."""
        if not self.done.wait(timeout):
            raise TimeoutError("the weight update has not run: the engine is not stepping or requests are still in flight")
        if self.error:
            raise self.error
        return self.policy


def parser():
    import argparse
    from ..core import numerics as numerics_kw
    ap = argparse.ArgumentParser(prog="goethe-engine rl check")
    ap.add_argument("--ref", action="store_true", help="the CPU reference model")
    ap.add_argument("--pack", metavar="FILE")
    ap.add_argument("--weights", nargs="+", metavar="PATH")
    ap.add_argument("--numerics", choices=numerics_kw.CHOICES, default=numerics_kw.DEFAULT)
    ap.add_argument("--device", type=int, default=-1)
    ap.add_argument("--requests", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--tol", type=float, default=0.0, help="largest |logprob difference| that passes (default 0: bit for bit)")
    return ap


def main(argv):
    """goethe-engine rl check: `check` on the engine these flags open as serve --mode rl opens it. One JSON line; exit 0 ok, 1 a logprob differs or
    the open is refused."""
    import json
    import sys
    from ..serve import cli as SC
    from ..core.errors import EngineError
    a = parser().parse_args(argv)
    sa = SC.parser().parse_args([])
    sa.mode = "rl"
    for k in ("ref", "pack", "weights", "numerics", "device"):
        setattr(sa, k, getattr(a, k))
    try:
        r = check(SC.build(sa)[0], requests=a.requests, tokens=a.tokens, tol=a.tol)
    except (EngineError, RuntimeError, SystemExit) as x:
        print(f"goethe-engine: rl check: {x}", file=sys.stderr)
        return 1
    print(json.dumps(r))
    return 0 if r["ok"] else 1
