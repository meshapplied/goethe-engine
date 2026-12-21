"""Metal platform spike: the reference decoder (ref.RefModel, no recurrent layers) executed with mlx.core behind the Backend
protocol. Same ops as ref.py (rms, interleaved rope, GQA attention over a paged f16 KV pool, SwiGLU, tied-free head), but a
work item's tokens run as one matrix pass with a tree mask instead of one token at a time, so rows match ref.py to float32
tolerance, not bitwise (mlx matmul is not batch-invariant). Not served: pack weights, fp8 KV, taps, recurrent layers,
device-side greedy/sampling (it always returns float32 logits on the host)."""
import math

import mlx.core as mx
import numpy as np

from .backend import KVGeometry
from .spec import depths, path


def rms(x):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def rope(x, p, inv):
    """x [n, heads, dh], p [n] positions: rotate interleaved pairs (ref.RefModel._rope)."""
    a = p[:, None].astype(mx.float32) * inv
    c, s = mx.cos(a)[:, None], mx.sin(a)[:, None]
    x1, x2 = x[..., ::2], x[..., 1::2]
    return mx.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).reshape(x.shape)


def attend(q, K, V, mask):
    """q [n, kv_heads, group, dh], K / V [T, kv_heads, dh], mask [n, T] bool -> [n, kv_heads * group * dh]."""
    sc = mx.einsum("nkgd,tkd->nkgt", q, K) / math.sqrt(q.shape[-1])
    p = mx.softmax(mx.where(mask[:, None, None, :], sc, -mx.inf), axis=-1)
    return mx.einsum("nkgt,tkd->nkgd", p, V).reshape(q.shape[0], -1)


class MlxBackend:
    def __init__(self, model, num_blocks=64, block_size=4, max_seqs=64, device=None):
        """device: mx.cpu (exact float32, the reference tier) or mx.gpu (Metal; its float32 matmul is reduced precision, see TOL in
        tests/test_mlx_exec.py); default mx.default_device()."""
        self.dev = device or mx.default_device()
        if model.rec:
            raise NotImplementedError("metal: recurrent layers are not implemented in the mlx executor")
        self.m, self.vocab_size, self.max_seqs, self.taps = model, model.V, max_seqs, ()
        self.geometry = KVGeometry(block_size, num_blocks, model.L, model.KVH, model.dh, "f16")
        t = lambda x: mx.array(x.detach().cpu().numpy())
        self.emb, self.head, self.inv = t(model.emb), t(model.head), t(model.inv)
        self.w = [{k: t(v) for k, v in l.items()} for l in model.layers]
        self.kc = mx.zeros((model.L, num_blocks * block_size, model.KVH, model.dh), mx.float16)
        self.vc = mx.zeros_like(self.kc)
        self.caps = dict(tree=True, taps={}, recurrent=None)
        self.blk = {}

    def _slots(self, blocks):
        bs = self.geometry.block_size
        return (np.asarray(blocks, np.int32)[:, None] * bs + np.arange(bs, dtype=np.int32)).ravel()

    def step(self, work):
        with mx.stream(self.dev):
            return self._step(work)

    def _step(self, work):
        m, out = self.m, []
        for w in work:
            if w.feats:
                raise NotImplementedError("metal: tap features are not implemented in the mlx executor")
            n, sl = len(w.tokens), self._slots(w.blocks)
            pos = np.asarray(w.pos + np.asarray(depths(w.parents, n)), np.int32)
            vis = np.zeros((n, w.pos + n), bool)
            vis[:, :w.pos] = True
            for j in range(n):
                vis[j, w.pos + np.asarray(path(w.parents, j))] = True
            new, rows, vis, pos = mx.array(sl[w.pos:w.pos + n]), mx.array(sl[:w.pos + n]), mx.array(vis), mx.array(pos)
            x = self.emb[mx.array(np.asarray(w.tokens, np.int32))]
            for l, lw in enumerate(self.w):
                h = rms(x)
                q = rope((h @ lw["q"].T).reshape(n, m.H, m.dh), pos, self.inv)
                k = rope((h @ lw["k"].T).reshape(n, m.KVH, m.dh), pos, self.inv)
                self.kc[l, new] = k.astype(mx.float16)
                self.vc[l, new] = (h @ lw["v"].T).reshape(n, m.KVH, m.dh).astype(mx.float16)
                o = attend(q.reshape(n, m.KVH, -1, m.dh), self.kc[l, rows].astype(mx.float32),
                           self.vc[l, rows].astype(mx.float32), vis)
                x = x + o @ lw["o"].T
                h = rms(x)
                g = h @ lw["g"].T
                x = x + ((g * mx.sigmoid(g)) * (h @ lw["u"].T)) @ lw["dn"].T
            if w.want:
                out.append(rms(x[n - w.want:]) @ self.head.T)
            self.blk[w.sid] = w.blocks
            mx.eval(self.kc, self.vc)
        mx.eval(out)
        return np.concatenate([np.array(o) for o in out]) if out else np.empty((0, self.vocab_size), np.float32)

    def commit(self, sid, base, pth):
        with mx.stream(self.dev):
            self._commit(sid, base, pth)

    def _commit(self, sid, base, pth):
        sl = self._slots(self.blk[sid])
        src, dst = mx.array(sl[base + np.asarray(pth)]), mx.array(sl[base:base + len(pth)])
        self.kc[:, dst], self.vc[:, dst] = self.kc[:, src], self.vc[:, src]
        mx.eval(self.kc, self.vc)

    def copy_blocks(self, pairs):
        with mx.stream(self.dev):
            self._copy(pairs)

    def _copy(self, pairs):
        bs = self.geometry.block_size
        for s, d in pairs:
            self.kc[:, d * bs:(d + 1) * bs] = self.kc[:, s * bs:(s + 1) * bs]
            self.vc[:, d * bs:(d + 1) * bs] = self.vc[:, s * bs:(s + 1) * bs]
        mx.eval(self.kc, self.vc)

    def release(self, sid):
        self.blk.pop(sid, None)


def device(ordinal=None):
    """The Platform device record (no pack arch is served yet, so arch_ok always refuses)."""
    return dict(platform="metal", name=mx.device_info().get("device_name", "metal") if hasattr(mx, "device_info") else "metal",
                arch_ok=lambda dev, req, m: "metal serves reference models only, no pack bucket targets it")


def available():
    return mx.metal.is_available()
