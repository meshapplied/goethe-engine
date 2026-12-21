"""The rl mode: an RL rollout engine as a composition of the engine's own primitives, nothing parallel.

Rollout logprobs must equal what a trainer computes for the same tokens, so the mode asks for the numerics that make a token's row
independent of everything beside it (tier invariant or reference), returns the log-probability of every sampled token, scores a given
sequence through the prefill path (max_tokens 0 with prompt_logprobs), and swaps weights between steps with a policy version on every
answer. Off, the engine reads none of it."""
from dataclasses import replace

from . import numerics_kw as NK
from .errors import Refused, UnsupportedParameter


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
