"""The reference host drafters, the core's entries of registry.DRAFTERS (a plugin adds its own through the goethe_engine.drafters entry
point group). No served path builds one (a pack's rounds run on the device, its runtime verifies chains); Engine(drafter=) takes any
spec.Drafter. NgramDrafter (prompt lookup) and TreeDrafter over any next-token model: chain (ar:K, MTP), static rank paths (Medusa,
EAGLE-1), dynamic expand + rerank (EAGLE-2 / 3), sampled children (SpecInfer)."""
from ..core.sampling import draw, mix, uniform
from ..core.spec import Tree

SALT_DRAFT = 1 << 42  # uniform stream of a drafter

class NgramDrafter:
    """Prompt lookup: the tokens that followed the latest earlier occurrence of the longest matching suffix."""

    needs = dict(tree=False, taps=())

    def __init__(self, max_n=3):
        self.max_n = max_n

    def propose(self, seqs, k):
        return [self._one(s.tokens, k) for s in seqs]

    def _one(self, t, k):
        for n in range(min(self.max_n, len(t) - 1), 0, -1):
            suf = t[-n:]
            for i in range(len(t) - n - 1, -1, -1):
                if t[i:i + n] == suf:
                    return t[i + n:i + n + k]
        return []


class TreeDrafter:
    """A token tree over a next-token model m: m.dist(seq, path) -> float64 log-probabilities of the token after
    seq.tokens + path (path: drafted tokens after the anchor seq.tokens[-1]); m.taps the target features it reads,
    m.feed(seq, pos, rows) / m.release(sid) optional. Shapes: chain; static rank paths (Medusa medusa_choices.py,
    EAGLE-1); dynamic (EAGLE-2 eagle/model/cnets.py topK_genrate: expand the topk best of each level by cumulative
    log-probability, rerank every candidate, keep the k best). temperature > 0: children are drawn from the model at
    that temperature and carry q (SpecInfer; rejection acceptance)."""

    def __init__(self, m, shape="chain", topk=4, depth=6, choices=None, temperature=0.0):
        assert shape in ("chain", "static", "dynamic") and (shape != "static" or choices)
        self.m, self.shape, self.topk, self.depth, self.t = m, shape, topk, depth, temperature
        self.choices = sorted({tuple(c) for c in choices or ()}, key=lambda c: (len(c), c))
        self.needs = dict(tree=shape != "chain", taps=tuple(getattr(m, "taps", ())))

    def propose(self, seqs, k):
        return [self.grow(s, k) if k > 0 else Tree([], []) for s in seqs]

    def feed(self, seq, pos, rows):
        if hasattr(self.m, "feed"):
            self.m.feed(seq, pos, rows)

    def release(self, sid):
        if hasattr(self.m, "release"):
            self.m.release(sid)

    def _pick(self, s, lp, n, at):
        """n children of a node whose next token sits at absolute index at: (token, q, log-prob) each."""
        import torch   # host drafters are torch models (ref.DraftLM, EagleHead, MedusaHeads)
        if self.t == 0:
            top = torch.sort(lp, descending=True, stable=True).indices[:n].tolist()
            return [(x, None, float(lp[x])) for x in top]
        q = torch.softmax(lp.double() / self.t, 0)
        xs = [draw(q, uniform(mix(s.seed, SALT_DRAFT + r), at)) for r in range(n)]
        return [(x, q, float(q[x].log())) for x in xs]

    def grow(self, s, k):
        m, at = self.m, len(s.tokens)
        if self.shape == "chain":
            toks, qs = [], []
            for d in range(k):
                x, q, _ = self._pick(s, m.dist(s, toks), 1, at + d)[0]
                toks.append(x)
                qs.append(q)
            return Tree.chain(toks, qs if self.t else None)
        if self.shape == "static":
            node, toks, par, lps = {(): 0}, [], [], {}
            for c in self.choices:
                if len(toks) == k or c[:-1] not in node:
                    continue
                p = node[c[:-1]]
                if p not in lps:
                    import torch
                    lps[p] = torch.sort(m.dist(s, self._path(toks, par, p)), descending=True, stable=True).indices
                toks.append(int(lps[p][c[-1]]))
                par.append(p)
                node[c] = len(toks)
            return Tree(toks, par)
        cand = []  # (score, token, parent candidate index or -1, q)
        beam = [-1]
        for d in range(self.depth):
            new = []
            for b in beam:
                pt = self._cpath(cand, b)
                for x, q, lp in self._pick(s, m.dist(s, pt), self.topk, at + len(pt)):
                    new.append((lp + (cand[b][0] if b >= 0 else 0.0), x, b, q))
            base = len(cand)
            cand += new
            beam = sorted(range(base, len(cand)), key=lambda i: (-cand[i][0], i))[:self.topk]
        keep, sel = {}, []
        for i in sorted(range(len(cand)), key=lambda i: (-cand[i][0], i)):
            if len(sel) == k:
                break
            if cand[i][2] < 0 or cand[i][2] in keep:
                keep[i] = None
                sel.append(i)
        sel.sort()
        idx = {i: j + 1 for j, i in enumerate(sel)}
        return Tree([cand[i][1] for i in sel], [idx.get(cand[i][2], 0) for i in sel],
                    [cand[i][3] for i in sel] if self.t else None)

    @staticmethod
    def _path(toks, par, n):
        out = []
        while n:
            out.append(toks[n - 1])
            n = par[n - 1]
        return out[::-1]

    @staticmethod
    def _cpath(cand, b):
        out = []
        while b >= 0:
            out.append(cand[b][1])
            b = cand[b][2]
        return out[::-1]
