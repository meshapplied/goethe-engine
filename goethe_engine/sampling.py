from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

M64 = (1 << 64) - 1


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    max_tokens: int = 16
    stop_token_ids: tuple = ()
    stop_sequences: tuple = ()
    ignore_eos: bool = False
    n: int = 1
    grammar: tuple | None = None  # (kind, spec), see the grammar module
    grammar_after: int | None = None  # the token closing a reasoning block the prompt opened: the grammar starts after it
    priority: int = 0
    accept: str | None = None  # speculative acceptance at temperature > 0: exact (seeded sample match) | rejection; None: the backend's default
    # The host sampler's own parameters (processed(), _keep()): a request with any of them needs its logits on the host.
    min_p: float = 0.0  # keep tokens whose probability is at least min_p times the most likely one's
    repetition_penalty: float = 1.0  # on every token of the prompt and the output: a positive logit divided by it, a negative one multiplied
    presence_penalty: float = 0.0  # subtracted once from the logit of every token the output holds
    frequency_penalty: float = 0.0  # subtracted per occurrence in the output
    logit_bias: tuple = ()  # (token id, bias) pairs added to the logits
    logprobs: int | None = None  # per sampled token its log-probability and the top n ones (of the raw logits)
    prompt_logprobs: int | None = None  # per prompt token after the first its log-probability and the top n ones (no prefix cache hit)
    allowed_token_ids: tuple = ()  # the only ids it may sample (empty: every id)
    min_tokens: int = 0  # output tokens before the end token or a stop_token_ids id may be sampled
    min_stop: tuple = ()  # set by the engine (add_request): the ids min_tokens holds back
    checkpoint: int | None = None  # where a snapshot prefix cache keeps the prompt's state instead of before its last token (chat: the last message's start)

    @cached_property
    def host_only(self):
        """The first parameter set to a value only the host sampler honors (it needs the request's logits), else None."""
        return next((k for k, off in HOST_ONLY if getattr(self, k) != off), None)

    @cached_property
    def host_params(self):
        """Every parameter set to a value only the host sampler or a 1.5 device row honors."""
        return frozenset(k for k, off in HOST_ONLY if getattr(self, k) != off)

    @cached_property
    def edits(self):
        """The request changes its rows before sampling (logit_bias or a penalty: processed())."""
        return (bool(self.logit_bias or self.min_stop or self.allowed_token_ids) or self.repetition_penalty != 1
                or bool(self.frequency_penalty or self.presence_penalty))

    def validate(self):
        if not (self.temperature >= 0 and self.temperature < float("inf")):
            raise ValueError("temperature must be finite and >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.max_tokens < (self.prompt_logprobs is None):   # 0 scores the prompt (prompt_logprobs) and generates nothing
            raise ValueError("max_tokens must be >= 1 (0 only with prompt_logprobs: it scores the prompt)")
        if self.n < 1:
            raise ValueError("n must be >= 1")
        if self.n > 1 and self.temperature == 0:
            raise ValueError("n > 1 needs temperature > 0")
        if any(len(s) == 0 for s in self.stop_sequences):
            raise ValueError("empty stop sequence")
        if self.accept not in (None, "exact", "rejection"):
            raise ValueError("accept must be exact or rejection")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if not 0 < self.repetition_penalty < float("inf"):
            raise ValueError("repetition_penalty must be finite and > 0")
        if not (-2 <= self.presence_penalty <= 2 and -2 <= self.frequency_penalty <= 2):
            raise ValueError("presence_penalty and frequency_penalty must be in [-2, 2]")
        if not all(isinstance(t, int) and t >= 0 and -100 <= b <= 100 for t, b in self.logit_bias):
            raise ValueError("logit_bias maps token ids to a bias in [-100, 100]")
        if any(n is not None and not 0 <= n <= 20 for n in (self.logprobs, self.prompt_logprobs)):
            raise ValueError("logprobs and prompt_logprobs must be in [0, 20]")
        if not all(isinstance(t, int) and t >= 0 for t in self.allowed_token_ids):
            raise ValueError("allowed_token_ids are token ids")
        if self.min_tokens < 0:
            raise ValueError("min_tokens must be >= 0")


HOST_ONLY = (("min_p", 0.0), ("repetition_penalty", 1.0), ("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("logit_bias", ()),
             ("logprobs", None), ("prompt_logprobs", None), ("allowed_token_ids", ()), ("min_tokens", 0))   # parameter -> its neutral value


def from_request(r):
    """SamplingParams of a checked generate request (params.check): the schema's names onto the fields."""
    r = dict(r)
    if "structured" in r:
        r["grammar"] = (r["structured"]["kind"], r.pop("structured")["spec"])
    if "stop" in r:
        r["stop_sequences"] = tuple(r.pop("stop"))
    for k in ("stop_token_ids", "allowed_token_ids"):
        if k in r:
            r[k] = tuple(r[k])
    if "logit_bias" in r:
        try:
            r["logit_bias"] = tuple(sorted((int(k), float(v)) for k, v in r["logit_bias"].items()))
        except ValueError:
            from .errors import InvalidParameter
            raise InvalidParameter("logit_bias keys are token ids", "logit_bias")
    return SamplingParams(**r)


@lru_cache(maxsize=256)
def allowed_mask(ids, vocab):
    """The packed LSB-first uint32 bitmask of ids (gc.h GC_W_BITMASK). O(vocab / 32 + len(ids)) once per distinct set."""
    m, a = np.zeros((vocab + 31) // 32, np.uint32), np.asarray(ids, np.int64)
    np.bitwise_or.at(m, a >> 5, np.left_shift(np.uint32(1), (a & 31).astype(np.uint32)))
    return m


def mix(seed, i):
    """splitmix64 of (seed, i): the child seed or the uniform stream of a request."""
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def uniform(seed, idx):
    return (mix(seed, idx) >> 11) / float(1 << 53)


def host(x):
    """A numpy view of logits / masks / probabilities from any backend (numpy, or a torch tensor of the reference backends)."""
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _sorted(x, t):
    """(order, e): the row divided by t (float32) sorted descending (stable), and exp(z - zmax) in float64 in that order (the first is 1)."""
    z = x / np.float32(t)
    order = np.argsort(-z, kind="stable")
    zs = z[order].astype(np.float64)
    return order, np.exp(zs - zs[0])


def _keep(e, p):
    """(probabilities, kept prefix) of a sorted row: top_k, top_p on the probabilities e / e.sum(), min_p on e (each token's probability over
    the most likely one's)."""
    q = e / e.sum()
    return q, (np.arange(len(q)) < (p.top_k or len(q))) & (np.cumsum(q) - q < p.top_p) & (e >= p.min_p)


def _sample_full(x, p, u):
    order, e = _sorted(x, p.temperature)
    q, keep = _keep(e, p)
    c = np.cumsum(q * keep)
    return int(order[max(min(int((c < u * c[-1]).sum()), int(keep.sum()) - 1), 0)])


def _sample_row(x, p, u):
    """Exact top-k/top-p/min-p draw without sorting the full vocabulary when a small head covers the support."""
    n = len(x)
    z = x / np.float32(p.temperature)
    zmax = float(z.max())
    if not np.isfinite(zmax) or n <= 512 or (p.top_k == 0 and p.top_p >= 1.0 and not p.min_p):
        return _sample_full(x, p, u)
    if p.top_k == 1:
        return int(z.argmax())
    k = min(p.top_k, n) if p.top_k else min(256, n)
    idx = np.argpartition(-z, k - 1)[:k]
    thresh = float(z[idx].min())
    cand = np.flatnonzero(z > -np.inf if thresh == -np.inf else z >= thresh)  # ascending ids keep stable ties
    sub = cand[np.argsort(-z[cand], kind="stable")]
    if p.top_k:
        sub = sub[:p.top_k]
    zmax64 = np.float64(zmax)
    e_sub = np.exp(z[sub].astype(np.float64) - zmax64)
    if p.min_p and not p.top_k and float(e_sub[-1]) >= p.min_p and len(sub) < n:
        return _sample_full(x, p, u)   # the min_p support may reach past the head
    if p.top_p >= 1.0:
        m = int((e_sub >= p.min_p).sum())
        c = np.cumsum(e_sub[:m])
        return int(sub[max(min(int((c < u * c[-1]).sum()), m - 1), 0)])
    e_sum = float(e_sub.sum()) if thresh == -np.inf else float(np.exp(z.astype(np.float64) - zmax64).sum())
    q = e_sub / e_sum
    cs = np.cumsum(q)
    if not p.top_k and float(cs[-1]) < p.top_p and len(sub) < n:
        return _sample_full(x, p, u)
    keep = ((cs - q) < p.top_p) & (e_sub >= p.min_p)
    m = max(int(keep.sum()), 1)
    c = np.cumsum(q[:m])
    return int(sub[max(min(int((c < u * c[-1]).sum()), m - 1), 0)])


def processed(x, p, tokens, nprompt):
    """The row a request samples from (a copy, float32 as the logits): logit_bias added, min_tokens' held-back ids and ids outside
    allowed_token_ids out, then the repetition penalty on every token of tokens (prompt and output), then the frequency and presence
    penalties on the output tokens[nprompt:] (the order and arithmetic of vLLM's sampler). O(V + len(tokens)) per row; the counts are rebuilt each token (an incremental table is a noted task)."""
    x = np.array(x, dtype=np.float32)
    for t, b in p.logit_bias:
        x[t] += np.float32(b)
    if len(tokens) - nprompt < p.min_tokens:
        x[list(p.min_stop)] = -np.inf
    if p.allowed_token_ids:
        x[np.isin(np.arange(len(x)), p.allowed_token_ids, invert=True)] = -np.inf
    if p.repetition_penalty != 1:
        seen, r = np.unique(np.asarray(tokens, dtype=np.int64)), np.float32(p.repetition_penalty)
        v = x[seen]
        x[seen] = np.where(v > 0, v / r, v * r)
    if p.frequency_penalty or p.presence_penalty:
        c = np.bincount(np.asarray(tokens[nprompt:], dtype=np.int64), minlength=len(x))[:len(x)].astype(np.float32)
        x -= np.float32(p.frequency_penalty) * c
        x -= np.float32(p.presence_penalty) * (c > 0).astype(np.float32)
    return x


def sample(logits, params, seeds, idxs, masks, hists=None):
    """Token per row, -1 for a row without a finite choice. A row depends only on its logits, params, seed, token index and, for a request
    that edits its rows (processed()), its history hists[r] = (tokens so far, prompt length)."""
    raw = host(logits)
    has_mask = any(m is not None for m in masks)
    x = np.array(raw, dtype=np.float32) if has_mask else np.asarray(raw, dtype=np.float32)
    if not len(x):
        return []
    out = [0] * len(x)
    for r, p in enumerate(params):
        row = x[r]
        m = masks[r]
        if m is not None:
            if np.isnan(float(row.max())):  # NaN in raw logits fails closed even when masked out
                out[r] = -1
                continue
            row[~host(m).astype(bool)] = -np.inf
        if p.edits:
            row = processed(row, p, *hists[r])
        rmax = float(row.max())
        if np.isnan(rmax) or rmax == -np.inf or (rmax == np.inf and not np.isfinite(row).any()):
            out[r] = -1
        elif p.temperature > 0:
            out[r] = _sample_row(row, p, uniform(seeds[r], idxs[r]))
        else:
            out[r] = int(row.argmax())
    return out


def dist(logits, p, mask=None, hist=None):
    """float64 probabilities over the vocabulary that sample() draws a temperature > 0 row from (mask, edits, top-k, top-p, min-p)."""
    x = np.array(host(logits), dtype=np.float32)
    if mask is not None:
        x[~host(mask).astype(bool)] = -np.inf
    if p.edits:
        x = processed(x, p, *hist)
    order, e = _sorted(x, p.temperature)
    q, keep = _keep(e, p)
    q = q * keep
    out = np.zeros_like(q)
    out[order] = q / q.sum()
    return out


def logprobs(row, t, n):
    """(log-probability of token t, the n most likely (token, log-probability) pairs, descending) of a raw logits row, log-softmax in
    float64. O(V)."""
    x = host(row).astype(np.float64)
    lse = x.max() + np.log(np.exp(x - x.max()).sum())
    if not n:
        return float(x[t] - lse), []
    lp = x - lse
    top = np.argpartition(-lp, n - 1)[:n] if 0 < n < len(lp) else np.arange(len(lp) if n else 0)
    top = top[np.lexsort((top, -lp[top]))]
    return float(lp[t]), [(int(i), float(lp[i])) for i in top]


def draw(q, u):
    """Inverse CDF of probabilities q (vocabulary order) at u in [0, 1)."""
    q = host(q)
    c, nz = np.cumsum(q), np.nonzero(q > 0)[0]
    if not len(nz):   # a row without a finite choice (NaN logits, an empty mask)
        raise ValueError("no valid token: no probability above 0")
    return int(min(int((c < u * c[-1]).sum()), int(nz[-1])))
