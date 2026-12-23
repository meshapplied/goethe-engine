"""A fake speculative pair that serves exactly what rt.cu serves (rtrules.refuse): rounds of 1 .. width tokens on greedy device picks, plain
rows on device picks (masked by a bitmask) or on host logits. Its logits are conftest.FakeBackend's, so every output has a closed form."""
from dataclasses import replace

import torch

from conftest import FakeBackend, V
from goethe_engine.core.backend import Caps
from rtrules import refuse


class PairFake(FakeBackend):

    @property
    def bucket(self):   # a pack that declares structured (io.params), as brazer's builder will for a pair
        from goethe_engine.core.params import schema
        return {"io": {"params": schema("generate")["default_declared"] + ["structured"]}}

    def __init__(self, blocks=64, bs=4, vocab=V, width=3, lanes=4, bitmask=True):
        super().__init__(blocks, bs, vocab)
        self.spec_width, self.max_seqs, self.n, self.rounds, self.host_steps = width, lanes, 0, 0, 0
        self.caps = Caps(spec_width=width, host_rows=True, device_bitmask=bitmask, max_len=1000, prefill_invariant=True)

    def _pick(self, lg, mask):
        if mask is not None:
            lg = torch.where(torch.tensor([bool(int(mask[i >> 5]) >> (i & 31) & 1) for i in range(len(lg))]), lg, torch.tensor(float("-inf")))
        return int(lg.argmax())

    def step(self, work):
        host = any(w.want and not (w.greedy or w.sample) for w in work)
        refuse(work, host)
        if host:
            self.host_steps += 1
            return super().step(work)
        out = []
        for w in work:
            lg = super().step([w])
            if not w.want:
                out.append([])
            elif not w.spec:
                out.append([self._pick(x, w.bitmask) for x in lg])
            else:
                self.n, toks = self.n + 1, [self._pick(lg[0], None)]
                self.rounds += 1
                for i in range(self.n % self.spec_width):
                    toks.append(self._pick(super().step([replace(w, tokens=[toks[-1]], pos=w.pos + 1 + i, spec=False)])[0], None))
                out.append(toks)
        return out
