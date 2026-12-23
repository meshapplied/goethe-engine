"""Speculative decoding: one abstraction, every algorithm a policy that builds its proposal (SPEC.md).

proposal  Tree: the anchor (node 0, the last committed token, not yet run) and drafted tokens, parent of node i < i
verify    one target pass over [anchor] + drafts, node i at position base + depth(i) attending to the cached prefix and
          its ancestors (Work.parents; a chain is the linear case)
accept    per path from the anchor (engine.py): exact (the target's seeded sample equals a child; greedy: the argmax)
          or rejection (mss: SpecInfer multi-step speculative sampling; Leviathan et al. / Chen et al. for one child)
commit    the accepted path's rows to positions base .. base + len - 1, recurrent state after its last node (Backend.commit)

Policies: device rounds (ar:K, DFlash walk) live in the backend, which no pack runtime verifies a tree for. An Engine also takes a host
drafter (Drafter below; registry.DRAFTERS names them, drafters.py has the n-gram and tree ones). check() / compatible() decide what a
backend's capabilities run."""
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from .backend import AsyncStep, Caps, LogprobsOut, Snapshots, UpdateWeights, Verify, WarmBuckets
from .sampling import draw, host, mix, uniform

POLICIES = {"ar": ("K",), "walk": ("gate", "succ", "pred", "feats"),   # device round kinds a pack's spec policy names, and their fields
            "mtp": ("K", "feats", "tap", "own", "w_in", "w_own")}

SALT_ACC, SALT_RES = 1 << 40, 1 << 41  # uniform streams: acceptance coins, residual


@dataclass(slots=True)
class Tree:
    tokens: list  # drafted tokens: node i + 1
    parents: list  # node of each one's parent: 0 is the anchor, j is tokens[j - 1]
    q: list | None = None  # per drafted token the distribution it was drawn from (float64 [V]); None: deterministic

    @staticmethod
    def chain(tokens, q=None):
        return Tree(list(tokens), list(range(len(tokens))), q)

    def __len__(self):
        return len(self.tokens)

    def cut(self, n):
        return Tree(self.tokens[:n], self.parents[:n], self.q[:n] if self.q else None)

    def fit(self, n, depth):
        """The first n nodes no deeper than depth, parents kept before children."""
        d, idx, toks, par, qs = [0], {0: 0}, [], [], []
        for i, (t, p) in enumerate(zip(self.tokens, self.parents)):
            d.append(d[p] + 1)
            if len(toks) < n and p in idx and d[-1] <= depth:
                idx[i + 1] = len(toks) + 1
                toks.append(t)
                par.append(idx[p])
                qs.append(self.q[i] if self.q else None)
        return Tree(toks, par, qs if self.q else None)

    @property
    def is_chain(self):
        return not self.parents or self.parents == list(range(len(self.parents)))

    def kids(self):
        """Children of every node (node 0 the anchor) in draft order."""
        out = [[] for _ in range(len(self.tokens) + 1)]
        for i, p in enumerate(self.parents):
            out[p].append(i + 1)
        return out

    def ok(self, vocab):
        return (len(self.parents) == len(self.tokens) and all(0 <= p <= i for i, p in enumerate(self.parents))
                and all(0 <= t < vocab for t in self.tokens) and (self.q is None or len(self.q) == len(self.tokens)))


class Drafter(Protocol):
    """A host drafter (Engine(drafter=)): needs is what it asks of the backend (check: tree, taps, round); feed and release are optional."""
    needs: dict

    def propose(self, seqs: list, k: int) -> list:
        """One proposal per sequence: a Tree, or a list of tokens (a chain), of at most k drafted tokens after seqs[i].tokens."""

    def feed(self, seq, pos: int, rows) -> None:
        """Optional: the target's tap rows (needs taps) of the sequence's committed rows from pos."""

    def release(self, sid: int) -> None:
        """Optional: the sequence left the batch."""


def as_tree(x):
    return x if isinstance(x, Tree) else Tree.chain(x)


def depths(parents, n):
    """Depth of each of n work tokens; parents[i] < i is the parent's index, -1 the cached prefix; None: a chain."""
    if parents is None:
        return list(range(n))
    d = []
    for p in parents:
        d.append(0 if p < 0 else d[p] + 1)
    return d


def path(parents, i):
    """Work token indices from the root to i (inclusive)."""
    out = [i]
    while parents is not None and parents[out[-1]] >= 0:
        out.append(parents[out[-1]])
    return out[::-1] if parents is not None else list(range(i + 1))


def mss(p, kids, seed, i):
    """Multi-step speculative sampling at one node (SpecInfer Algorithm 2 VerifyStochastic): p the target distribution,
    kids [(token, q or None: one-hot)] in draft order. Returns (token, index of the accepted kid or None)."""
    p = np.asarray(host(p), dtype=np.float64)
    for r, (x, q) in enumerate(kids):
        qx = 1.0 if q is None else float(q[x])
        if qx > 0 and uniform(mix(seed, SALT_ACC + r), i) * qx < float(p[x]):
            return x, r
        res = np.array(p, dtype=np.float64)
        if q is None:
            res[x] = 0
        else:
            res = np.maximum(p - host(q).astype(np.float64), 0)
        if res.sum() > 0:
            p = res / res.sum()
    return draw(p, uniform(mix(seed, SALT_RES), i)), None


# --- capabilities ---------------------------------------------------------------------------------------------------

def caps_of(backend):
    """The backend's Caps (backend.Caps; none set: the defaults), a device round's verify width filled in. The one place the engine reads
    an optional backend name; TypeError when the caps are no Caps or promise a Protocol (AsyncStep, Snapshots, Verify, WarmBuckets,
    UpdateWeights, LogprobsOut) it lacks."""
    c = getattr(backend, "caps", None)
    c = Caps() if c is None else c
    if not isinstance(c, Caps):
        raise TypeError(f"backend caps: a goethe_engine.backend.Caps, not {type(c).__name__}")
    if c.spec_width:
        c = replace(c, round=c.round or "walk", verify=c.spec_width, logits=False)
    for on, proto, name in ((c.async_step, AsyncStep, "async_step"), (c.bounded and c.state_pages, Snapshots, "bounded with state_pages"),
                            (c.commit, Verify, "commit"), (c.graph_buckets, WarmBuckets, "graph_buckets"),
                            (c.update_weights, UpdateWeights, "update_weights"), ("logprobs" in c.device_params, LogprobsOut, "device_params logprobs")):
        if on and not isinstance(backend, proto):
            raise TypeError(f"backend caps {name}: the backend does not implement {proto.__name__}")
    return c


def _taps_ok(have, need):
    if need[:1] == ("layers",):
        n = len([t for t in have if t.startswith("l_out-")])
        return None if n >= need[1] else f"needs {need[1]} layer taps (l_out-*), backend exports {sorted(have) or 'none'}"
    miss = [t for t in need if t not in have]
    return f"needs target taps {miss}, backend exports {sorted(have) or 'none'}" if miss else None


def check(caps, needs, spec_k=0):
    """None if a policy with needs runs on a backend with caps, else the reason it cannot."""
    if needs.get("round"):
        return None if caps.round == needs["round"] else f"needs a device round ({needs['round']}), backend has " \
                                                             f"{caps.round or 'none'}"
    if caps.round:
        return f"backend drafts and verifies on the device (round {caps.round}): a host drafter would never run"
    if caps.recurrent == "step":
        return "backend's recurrent state advances every step and cannot roll back a rejected draft"
    if needs.get("tree") and not caps.tree:
        return "needs tree verify (ancestor mask), backend verifies chains only"
    if needs.get("tree") and caps.recurrent == "chain":
        return "needs tree verify, backend's recurrent state commits along a chain only"
    if caps.verify is not None and spec_k + 1 > caps.verify:
        return f"spec_k {spec_k} + anchor exceeds the backend's verify width {caps.verify}"
    return _taps_ok(caps.taps, tuple(needs.get("taps", ())))


def compatible(caps):
    """{round kind: None if this backend runs it, else the reason} for every device round a pack's spec policy names (POLICIES); a
    host drafter states its own needs (check)."""
    out = {}
    for k in POLICIES:
        r = check(caps, dict(round=k))
        if r is None and caps.drafters is not None and k not in caps.drafters:
            r = f"pack carries no {k} drafter (has {sorted(caps.drafters) or 'none'})"
        out[k] = r
    return out


def rounds_off(cell, n):
    """The active batch sizes 1..n at which a pair's decodes run without rounds: where pack check's spec cell {b, on_tok_s, off_tok_s}
    measured more tokens/s without them, each size by the smallest measured b at or above it (the widest beyond them all). Both paths
    are proved to sample what the target alone samples, so the choice changes speed only. No cell: rounds at every size. ValueError on a
    malformed cell. O(n log len(b))."""
    if not cell:
        return frozenset()
    b, on, off = cell["b"], cell["on_tok_s"], cell["off_tok_s"]
    if not (0 < len(b) == len(on) == len(off) and b == sorted(set(b)) and all(type(x) is int and x > 0 for x in b)
            and all(type(x) in (int, float) and x >= 0 for x in on + off)):
        raise ValueError(f"spec cell {cell!r}: b ascending positive sizes, on_tok_s and off_tok_s one number each")
    at = lambda k: min(bisect_left(b, k), len(b) - 1)
    return frozenset(k for k in range(1, n + 1) if off[at(k)] > on[at(k)])


def cell_rate(cell, n):
    """Tokens/s pack check measured at n sequences, the better of rounds on and off (the pair runs the faster); 0 without a cell. A malformed
    cell raises like rounds_off."""
    if not cell:
        return 0
    rounds_off(cell, n)
    b = cell["b"]
    i = min(bisect_left(b, n), len(b) - 1)
    return max(cell["on_tok_s"][i], cell["off_tok_s"][i])
