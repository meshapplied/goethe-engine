"""The rl mode: an RL rollout engine as a composition of the engine's own primitives, nothing parallel.

Rollout logprobs must equal what a trainer computes for the same tokens, so the mode asks for the numerics that make a token's row
independent of everything beside it (tier invariant or reference), returns the log-probability of every sampled token, scores a given
sequence through the prefill path (max_tokens 0 with prompt_logprobs), and swaps weights between steps with a policy version on every
answer. Off, the engine reads none of it."""
import threading
from dataclasses import replace

from . import numerics_kw as NK
from .errors import DeviceFault, Refused, UnsupportedParameter


def admit(p):
    """The request as the mode runs it: its sampled tokens' log-probabilities always returned, acceptance exact (a rejection-sampled
    round is not the target's own sample, so no trainer reproduces it)."""
    if p.accept not in (None, "exact"):
        raise UnsupportedParameter("rl mode accepts drafts exactly: a rejection-sampled token is not the target's own sample", "accept")
    return replace(p, logprobs=0 if p.logprobs is None else p.logprobs, accept="exact")


def enter(e):
    """Put engine e (idle, built) in rl mode: refuse a backend below the invariant tier, pin what else breaks a row's independence."""
    t = NK.tier(e.backend)
    if NK.ORDER.index(t) < NK.ORDER.index("invariant"):
        raise Refused(f"rl mode needs numerics tier invariant or reference: this backend's is {t} (serve --numerics invariant)")
    e.admit = admit
    e.policy = dict(version=0, sha256=None)   # sha256 None until a weight update: the open's own weights are the pack's
    e._dev_params -= {"logprobs"}   # one host function scores both phases: a device's float32 log-softmax is not the prefill scorer's float64


class Update:
    """A weight update queued on an engine (Engine.update_weights); the engine calls it once idle, on its own thread."""

    def __init__(self, weights):
        self.weights, self.done, self.policy, self.error = weights, threading.Event(), None, None

    def __call__(self, e):
        try:
            sha = e.backend.update_weights(self.weights)   # verifies before it copies: a refusal leaves the old weights
            e.kv.flush()
            e.policy = self.policy = dict(version=e.policy["version"] + 1, sha256=sha)
        except DeviceFault:
            raise   # the handle is poisoned: the engine stops (waiters see it dead)
        except Exception as x:
            self.error = x
        finally:
            self.done.set()

    def result(self, timeout=None):
        """The new policy, once the engine ran the update; its refusal raised."""
        if not self.done.wait(timeout):
            raise TimeoutError("the weight update has not run: the engine is not stepping or requests are still in flight")
        if self.error:
            raise self.error
        return self.policy
