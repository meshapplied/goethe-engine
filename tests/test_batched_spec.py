"""Batched speculative decoding: Engine/Scheduler multi-seq spec rounds, GcBackend pair selection/fit/flat packing, and pack check."""
import json
import os
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from goethe_engine.pack import build as B
from goethe_engine import check as CK
from goethe_engine.pack import cli as PC, fit as PF, manifest as PM, select as PS, verify as PV
from goethe_engine import Config, Engine, KVGeometry, SamplingParams
from goethe_engine.core.backend import Caps, Work
from goethe_engine.backends.gc.backend import GcBackend
from goethe_engine.backends.gc.abi import W_SPEC
from rtrules import refuse
from toypack import DRAFT, TARGET, gguf


class FakeBatchedSpecBackend:
    """Deterministic toy batched-spec backend emitting 1..spec_width tokens per stream from (sid, pos, seed)."""

    def __init__(self, *, max_seqs=4, spec_width=4, num_blocks=64, block_size=4, vocab=64, corrupt_batch=False, corrupt_greedy=0):
        self.vocab_size, self.max_seqs = vocab, max_seqs
        self.spec_width = spec_width
        self.geometry = KVGeometry(block_size, num_blocks, "f16")
        self.caps = Caps(spec_width=spec_width, max_len=256, device_sample=True, round="walk")
        self.corrupt_batch, self.corrupt_greedy = corrupt_batch, corrupt_greedy   # corrupt_greedy: greedy rounds of a step of at least this many
        self.step_sizes = []
        self.seen_block_caps = []

    def _tok(self, pos, seed, temp):
        v = ((pos * 17 + (seed if temp > 0 else 0) * 29 + 5) % (self.vocab_size - 2)) + 1
        return int(v)

    def step(self, work):
        refuse(work)
        self.step_sizes.append(len(work))
        out = []
        bs = self.geometry.block_size
        for w in work:
            cap = len(w.blocks) * bs
            if not w.spec and w.want and w.bitmask is not None:   # a masked plain row: its first allowed token only
                out.append([next(i for i in range(self.vocab_size) if int(w.bitmask[i >> 5]) >> (i & 31) & 1)])
            elif w.spec:
                self.seen_block_caps.append((w.pos, cap))
                assert cap >= w.pos + self.spec_width, f"KV blocks too small: {cap} < {w.pos + self.spec_width}"
                # Emit deterministic variable accepted count in 1..spec_width per stream
                k = 1 + ((w.pos + int(w.sid)) % self.spec_width)
                toks = [self._tok(w.pos + j, w.seed, w.temperature) for j in range(k)]
                if (self.corrupt_batch and len(work) > 1) or (w.temperature == 0 and len(work) >= self.corrupt_greedy > 0):
                    toks[0] = (toks[0] % (self.vocab_size - 2)) + 1
                out.append(toks)
            elif w.want:
                out.append([self._tok(w.pos + len(w.tokens) - 1, w.seed, w.temperature)])
            else:
                out.append([])
        return out

    def release(self, sid):
        pass


def test_engine_defaults_and_batched_spec_parity():
    be = FakeBatchedSpecBackend(max_seqs=4, spec_width=4)
    eng = Engine(be, cfg=Config(max_model_len=256), eos_ids=set())
    assert eng.cfg.max_num_seqs == 4
    prompts = [[1, 2, 3 + i, 4 + i] for i in range(4)]
    for i, p in enumerate(prompts):
        eng.add_request(i, p, SamplingParams(max_tokens=16, temperature=1.0, seed=10 + i))
    got = {}
    while eng.has_work():
        for o in eng.step():
            got.setdefault(o.rid, []).extend(o.token_ids)
    assert max(be.step_sizes) == 4
    assert be.seen_block_caps, "spec rounds ran and verified spec_width block reservation"
    for i, p in enumerate(prompts):
        ref_be = FakeBatchedSpecBackend(max_seqs=1, spec_width=0)
        ref_eng = Engine(ref_be, cfg=Config(max_model_len=256), eos_ids=set())
        ref = ref_eng.generate([(p, SamplingParams(max_tokens=16, temperature=1.0, seed=10 + i))])[0][0]
        assert got[i] == ref


def test_a_gated_grammar_next_to_a_plain_request_on_a_device_spec_pair():
    """A request whose grammar starts after a closing token runs its rounds as a plain greedy request until a round samples that
    token; the round's tokens after it (sampled without the grammar) are dropped and the grammar holds from the next round, which the
    device samples under the bitmask. The plain request beside it is served as alone."""
    import numpy as np

    class Only:
        def __init__(self, t):
            self.t = t

        def bitmask(self):
            w = np.zeros(2, np.uint32)
            w[self.t >> 5] = np.uint32(1 << (self.t & 31))
            return w

        def accept(self, t):
            return t == self.t

        def done(self):
            return False

    def run(reqs, grammar=None):
        be = FakeBatchedSpecBackend(max_seqs=2, spec_width=4)
        be.caps = replace(be.caps, device_bitmask=True)
        eng = Engine(be, cfg=Config(max_model_len=256), eos_ids=set(), grammar=grammar)
        for rid, (p, sp) in enumerate(reqs):
            eng.add_request(rid, p, sp)
        got, rounds = {}, []
        while eng.has_work():
            for o in eng.step():
                got.setdefault(o.rid, []).extend(o.token_ids)
                rounds.append((o.rid, list(o.token_ids)))
            assert not any(s.finished == "error" for ss in eng.live.values() for s in ss)
        return got, rounds

    p0, p1 = [1, 2, 3, 4], [5, 6, 7]
    free, rounds = run([(p0, SamplingParams(max_tokens=12, temperature=0.0))])
    gate = next(r[0] for rid, r in rounds if len(r) > 1 and r[0] not in free[0][:free[0].index(r[0])])
    k, want = free[0].index(gate) + 1, 3
    g = type("G", (), {"compile": lambda self, kind, spec: type("C", (), {"new_matcher": lambda _: Only(want)})()})()
    got, _ = run([(p0, SamplingParams(max_tokens=12, temperature=0.0, grammar=("x", ""), grammar_after=gate)),
                  (p1, SamplingParams(max_tokens=12, temperature=0.0))], g)
    assert got[0] == free[0][:k] + [want] * (12 - k), (gate, got[0], free[0])
    assert got[1] == run([(p1, SamplingParams(max_tokens=12, temperature=0.0))])[0][0]


def test_scheduler_reserves_spec_width_and_falls_back_when_tight():
    # Pool of 3 blocks (12 rows): prompt len 8 uses 2 blocks; spec_width=4 fits (8+4<=12),
    # then at pos=11, 11+4=15 > 12 falls back cleanly to non-spec decode instead of overrunning blocks.
    be = FakeBatchedSpecBackend(max_seqs=1, spec_width=4, num_blocks=3, block_size=4)
    eng = Engine(be, cfg=Config(max_model_len=16, prefix_cache=False), eos_ids=set())
    out = eng.generate([([1, 2, 3, 4, 5, 6, 7, 8], SamplingParams(max_tokens=4, temperature=0.0))])[0][0]
    assert len(out) == 4


def test_pair_selection_fit_and_flat_pack_for_batched_spec(tmp_path, key, mocklib):
    d = str(tmp_path / "spec")
    os.makedirs(d, exist_ok=True)
    shutil.copy(mocklib, os.path.join(d, "libgck.so"))
    gguf(os.path.join(d, "w.gguf"), TARGET)
    gguf(os.path.join(d, "d.gguf"), DRAFT)
    open(os.path.join(d, "plan.json"), "w").write("{}")
    caps = dict(verify_widths=[4], verify=["linear"], tree_mask=False, taps=[], recurrent_commit=[],
                accept=["exact"], drafter_roles=["walk"])
    axes = dict(prefill_invariant=True, determinism="batch_invariant", act="a8", kv="f16", spec_caps=caps, io=None, variant_of=None, klass=None, variants=[])
    res_t1 = dict(wset="q4", weights=1024, fixed=0, scratch=0, slot=64, slots=1, block=16, block_rows=4)
    res_t4 = dict(wset="q4", weights=1024, fixed=0, scratch=0, slot=64, slots=4, block=16, block_rows=4)
    res_d = dict(wset="d", weights=512, fixed=0, scratch=0, slot=32, slots=1, block=0, block_rows=0)
    spec = dict(
        abi="3.2.0", model=dict(name="org/toy", type="decoder"), runtime=dict(kind="gc-c", version=1), contracts=["K1"],
        skus=[dict(sku="mock", arch="sm_120a", cc="12.0", lib="libgck.so", requires=dict(sms=170, smem_block=1, name="toy"))],
        variants=[dict(id="q4", quant="q4_k_m", source=dict(hf_repo="org/toy-GGUF", revision="0" * 40), files=["w.gguf"], keys=["general.architecture"]),
                  dict(id="d", quant="q8_0", source=dict(hf_repo="org/toy-GGUF", revision="0" * 40), files=["d.gguf"], keys=["general.architecture"])],
        plans=dict(p="plan.json"),
        buckets=[
            dict(axes, suffix="4v.256", role="target", variant="q4", contract="K1", ncol=4, batch=False, maxctx=256, plan="p", resident=res_t1),
            dict(axes, suffix="4b4v.256", role="target", variant="q4", contract="K1", ncol=4, batch=True, maxctx=256, plan="p", resident=res_t4),
            dict(axes, suffix="1.256", role="drafter", variant="d", contract="K1", ncol=1, batch=False, maxctx=256, plan="p", resident=res_d),
        ],
        spec=[
            dict(name="batched", target="K1.4b4v.256", drafter="K1.1.256", policy=dict(kind="walk", gate="0.5", succ="4", pred="0", feats="")),
            dict(name="single", target="K1.4v.256", drafter="K1.1.256", policy=dict(kind="walk", gate="0.5", succ="4", pred="0", feats="")),
        ],
    )
    sp = os.path.join(d, "spec.json")
    json.dump(spec, open(sp, "w"))
    out = str(tmp_path / "toy.gcpack")
    m = json.loads(B.build(sp, out, key.priv, cuda="12.8"))
    assert {x["id"]: x for x in PS.plan(m)}["q4"]["lanes"] == 4

    w_path, d_path = os.path.join(d, "w.gguf"), os.path.join(d, "d.gguf")
    be1 = GcBackend(out, w_path, drafter_weights=d_path, sku="mock", trusted=(key.kid,), B=1)
    assert be1.spec and be1.bucket["id"] == "target.mock.K1.4v.256"
    be1.close()
    bn = GcBackend(out, w_path, drafter_weights=d_path, sku="mock", trusted=(key.kid,), B=1, spec="batched")   # a named entry, as pack check opens it
    assert (bn.spec_name, bn.bucket["id"]) == ("batched", "target.mock.K1.4b4v.256")
    bn.close()
    with pytest.raises(PM.PackError, match="no pair nope opens"):
        GcBackend(out, w_path, drafter_weights=d_path, sku="mock", trusted=(key.kid,), B=1, spec="nope")

    be4 = GcBackend(out, w_path, drafter_weights=d_path, sku="mock", trusted=(key.kid,), B=4)
    assert be4.spec and be4.bucket["id"] == "target.mock.K1.4b4v.256"
    # Verify _pack_flat packs multi-seq W_SPEC cleanly with spec_width rows per item
    be4.flat_batch = True
    be4.layout.spec_width = 4
    slot = be4._slots[0]
    works = [Work(i + 1, [5 + i], 4, [i], 1, greedy=True, spec=True) for i in range(3)]
    rows, nf = be4._pack_flat(slot, works, dev_tok=True, pad_cols=0)
    assert rows == 12 and nf == 0 and all((slot.f_flags[i] & W_SPEC) != 0 for i in range(3))
    be4.close()


def test_pack_check_verifies_batched_spec_pass_and_fail(monkeypatch):
    def make_fake_model(corrupt_batch, seqs=4, corrupt_greedy=0, **typed):
        b1 = dict(id="target.mock.K1.4v.256", role="target", contract="K1", sku="mock", ncol=4, batch=False, maxctx=256,
                  prefill_invariant=True, determinism="batch_invariant", act="a8", kv="f16", requires=dict(arch="sm_120a"), spec_caps=dict(state_restore=False))
        b4 = dict(id="target.mock.K1.4b4v.256", role="target", contract="K1", sku="mock", ncol=4, batch=True, maxctx=256,
                  prefill_invariant=True, determinism="batch_invariant", act="a8", kv="f16", requires=dict(arch="sm_120a"), spec_caps=dict(state_restore=False))
        b4.update(typed)
        bd = dict(id="drafter.mock.K1.1.256", role="drafter", contract="K1", sku="mock", ncol=1, batch=False, maxctx=256,
                  prefill_invariant=True, determinism="batch_invariant", act="a8", kv="f16", requires=dict(arch="sm_120a"), spec_caps=dict())
        manifest = dict(
            buckets=[b1, b4, bd],
            runtime=dict(kind="gc-c", version=1),
            spec=[
                dict(name="single", target=b1["id"], drafter=bd["id"], policy=dict(kind="walk")),
                dict(name="batched", target=b4["id"], drafter=bd["id"], policy=dict(kind="walk")),
            ],
        )

        class FakeModel:
            def __init__(self, pack, weights, *, drafter=None, B=1, numerics="invariant", bucket=None, **kw):
                if numerics == "tolerance":
                    raise PM.PackError("no tolerance")
                is_spec = drafter is not None
                b = b4 if is_spec and bucket == b4["id"] else b1   # the loader picks the single pair; pack check opens the other by its target
                be = FakeBatchedSpecBackend(max_seqs=seqs if b is b4 else 1,
                                            spec_width=4 if is_spec else 0,
                                            corrupt_batch=corrupt_batch and b is b4, corrupt_greedy=corrupt_greedy if is_spec else 0)
                be.spec = is_spec
                be.bucket = b
                be.m = manifest
                self.backend = be
                self.runner = Engine(be, cfg=Config(max_model_len=256, prefix_cache=False), eos_ids=set())

            def sampling(self, **kw):
                return SamplingParams(**kw)

            def generate(self, prompts, max_tokens=64, **kw):
                sp = self.sampling(max_tokens=max_tokens, **kw)
                return [self.runner.generate([(p, sp)])[0][0] for p in prompts]

            def with_config(self, config):   # pack check reuses one open across runner configs
                return self

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        return FakeModel

    import goethe_engine.api as api_mod
    monkeypatch.setattr(api_mod, "Model", make_fake_model(corrupt_batch=False))
    res_ok = CK.check("toy.gcpack", "w", "d", n=8, cells=True)
    assert res_ok["failures"] == []
    assert set(res_ok["pairs"]) == {"target.mock.K1.4v.256", "target.mock.K1.4b4v.256"}
    assert [(k, x["lanes"]) for k, x in res_ok["decode"].items()] == [("target.mock.K1.4b4v.256", 4)], "a batched pair's decode cell"

    monkeypatch.setattr(api_mod, "Model", make_fake_model(corrupt_batch=True))
    res_bad = CK.check("toy.gcpack", "w", "d", n=8)
    assert any("batched sample differs" in f for f in res_bad["failures"])

    # typed lanes (minor 4): the check reads the field, never ncol or batch
    monkeypatch.setattr(api_mod, "Model", make_fake_model(corrupt_batch=False, batch=False, lanes=4))
    res_typed = CK.check("toy.gcpack", "w", "d", n=8)
    assert res_typed["failures"] == [] and "target.mock.K1.4b4v.256" in res_typed["pairs"], res_typed
    monkeypatch.setattr(api_mod, "Model", make_fake_model(corrupt_batch=False, seqs=2))
    res_seqs = CK.check("toy.gcpack", "w", "d", n=8)
    assert any("lanes is 4, the runtime serves max_seqs=2" in f for f in res_seqs["failures"]), res_seqs
    # greedy rounds are checked too (sampled seeds alone once passed a greedy-only failure): one sequence, and a batch
    for at, want in ((1, "target.mock.K1.4v.256: greedy (T=0) output differs"), (2, "target.mock.K1.4b4v.256: batched greedy (T=0) differs")):
        monkeypatch.setattr(api_mod, "Model", make_fake_model(corrupt_batch=False, corrupt_greedy=at))
        r = CK.check("toy.gcpack", "w", "d", n=8)
        assert any(want in f for f in r["failures"]) and not any("seeded sample differs" in f or "batched sample" in f for f in r["failures"]), r


def test_pack_check_proves_every_spec_entry_of_a_target(monkeypatch):
    # two entries on one target (one per draft count): the loader opens the first, pack check opens the second by its name and refuses it
    t = dict(id="target.mock.K1.4v.256", role="target", contract="K1", sku="mock", ncol=4, batch=False, maxctx=256,
             prefill_invariant=True, determinism="batch_invariant", act="a8", kv="f16", requires=dict(arch="sm_120a"), spec_caps=dict(state_restore=False))
    d = dict(t, id="drafter.mock.K1.1.256", role="drafter", ncol=1, spec_caps=dict())
    m = dict(buckets=[t, d], runtime=dict(kind="gc-c", version=1),
             spec=[dict(name=n, target=t["id"], drafter=d["id"], policy=dict(kind="ar", K=k)) for n, k in (("ar:3", "3"), ("ar:5", "5"))])
    opened = []

    class FakeModel:
        def __init__(self, pack, weights, *, drafter=None, B=1, numerics="invariant", spec=None, **kw):
            if numerics == "tolerance":
                raise PM.PackError("no tolerance")
            name = (spec or "ar:3") if drafter else None
            opened.append(name)
            be = FakeBatchedSpecBackend(max_seqs=1, spec_width=4 if drafter else 0, corrupt_greedy=1 if name == "ar:5" else 0)
            be.spec, be.spec_name, be.bucket, be.m = drafter is not None, name, t, m
            self.backend, self.runner = be, Engine(be, cfg=Config(max_model_len=256, prefix_cache=False), eos_ids=set())

        def sampling(self, **kw):
            return SamplingParams(**kw)

        def generate(self, prompts, max_tokens=64, **kw):
            return [self.runner.generate([(p, self.sampling(max_tokens=max_tokens, **kw))])[0][0] for p in prompts]

        def with_config(self, config):
            return self

        def __exit__(self, *a):
            pass

    import goethe_engine.api as api_mod
    monkeypatch.setattr(api_mod, "Model", FakeModel)
    r = CK.check("toy.gcpack", "w", "d", n=8)
    assert "ar:5" in opened and r["pairs"] == [t["id"]], (opened, r)
    assert any(f.startswith(f"{t['id']} (ar:5): greedy (T=0) output differs") for f in r["failures"]), r
    assert not any("(ar:3)" in f for f in r["failures"]), r


def test_pack_fit_batched_spec_counts_target_slots_and_combined_kv():
    t = dict(id="target.8", role="target", maxctx=256, resident=dict(
        wset="t", weights=1000, fixed=100, scratch=50, slot=200, slots=8, block=64, block_rows=16))
    d = dict(id="drafter.1", role="drafter", maxctx=256, resident=dict(
        wset="d", weights=300, fixed=20, scratch=10, slot=40, slots=1, block=16, block_rows=16))
    # base = (1000+300) + (100+50+20+10) + (200+40)*(8+2) = 1300 + 180 + 2400 = 3880
    # full pool = 8 * (256//16) = 128 blocks * (64+16) = 10240 -> total = 14120
    pb, res = PF.fit([t, d], cache_bytes=480, free=20000, margin=0, what="pair")
    assert pb is None
    assert res == 3880 + 128 * 80
    # tighter budget fits 20 blocks (1600 bytes) -> returns pool_blocks=20
    pb2, res2 = PF.fit([t, d], cache_bytes=480, free=3880 + 20 * 80, margin=0, what="pair")
    assert pb2 == 20
    assert res2 == 3880 + 20 * 80
    # below one full context (16 blocks = 1280 bytes) refuses loudly
    with pytest.raises(PM.PackError):
        PF.fit([t, d], cache_bytes=480, free=3880 + 15 * 80, margin=0, what="pair")


def test_default_accept_rejection_contract_fail_closed(tmp_path, key, mocklib):
    """spec_caps.default_accept='rejection' is allowed only on determinism=tolerance with 'rejection' in spec_caps.accept."""
    from toypack import toy_pack
    def mut_with(det, acc, dacc):
        def fn(m):
            t = next(b for b in m["buckets"] if b["role"] == "target")
            t["determinism"] = det
            t["spec_caps"] = dict(t["spec_caps"], accept=acc, default_accept=dacc)
        return fn

    # Fail closed on batch_invariant
    pack_inv, _, _ = toy_pack(str(tmp_path / "inv"), key, mocklib, spec=True,
                              mutate=mut_with("batch_invariant", ["exact", "rejection"], "rejection"))
    with pytest.raises(PM.PackError, match="tolerance"):
        PV.verify(pack_inv, trusted=(key.kid,))

    # Fail closed when 'rejection' is not in spec_caps.accept
    pack_noacc, _, _ = toy_pack(str(tmp_path / "noacc"), key, mocklib, spec=True,
                                mutate=mut_with("tolerance", ["exact"], "rejection"))
    with pytest.raises(PM.PackError, match="spec_caps.accept"):
        PV.verify(pack_noacc, trusted=(key.kid,))

    # Fail closed on unknown default_accept value
    pack_bad, _, _ = toy_pack(str(tmp_path / "bad"), key, mocklib, spec=True,
                              mutate=mut_with("tolerance", ["exact", "rejection"], "bogus"))
    with pytest.raises(PM.PackError, match="default_accept"):
        PV.verify(pack_bad, trusted=(key.kid,))

    # Allowed on tolerance with 'rejection' in spec_caps.accept
    pack_ok, _, _ = toy_pack(str(tmp_path / "ok"), key, mocklib, spec=True,
                             mutate=mut_with("tolerance", ["exact", "rejection"], "rejection"))
    m = PV.verify(pack_ok, trusted=(key.kid,))
    t = next(b for b in m["buckets"] if b["role"] == "target")
    assert t["spec_caps"]["default_accept"] == "rejection"


def test_pack_check_tolerance_rejection_verifies_greedy_and_sampling(monkeypatch):
    """pack check on a tolerance pair with default_accept='rejection' enforces T=0 exactness + T=1 live in-vocab sampling."""
    t_rej = dict(id="target.mock.K1_fast.4v.256", role="target", sku="mock", ncol=4, maxctx=256,
                 determinism="tolerance", act="a8", kv="f16", requires=dict(arch="sm_99"),
                 spec_caps=dict(verify_widths=[4], accept=["exact", "rejection"], default_accept="rejection"))
    d_rej = dict(id="drafter.mock.1.256", role="drafter", sku="mock", ncol=1, maxctx=256,
                 determinism="tolerance", act="a8", kv="f16", requires=dict(arch="sm_99"))

    def make_fake(bad_greedy=False, ignore_sampling=False):
        class FakeBackend:
            def __init__(self, spec):
                self.spec = spec
                self.bucket = t_rej
                self.m = dict(runtime=dict(kind="gc-c", version="1.3"), buckets=[t_rej, d_rej],
                              spec=[dict(target=t_rej["id"], drafter=d_rej["id"], policy=dict(kind="mtp", K="3"))])
                self.caps = Caps(state_restore=False, max_len=256)
                self.vocab_size = 64
                self.max_seqs = 1

        class FakeModel:
            def __init__(self, pack, weights, drafter=None, B=1, numerics="invariant", **kw):
                if numerics == "invariant":
                    raise PM.PackError("no invariant")
                self.spec = drafter is not None
                self.backend = FakeBackend(self.spec)

            def generate(self, prompts, n, temperature=0.0, seed=None):
                p = prompts[0]
                if temperature == 0.0:
                    off = 1 if (self.spec and bad_greedy) else 0
                    return [[(p[0] + j + off) % 60 for j in range(n)]]
                if self.spec and ignore_sampling:
                    return [[(p[0] + j) % 60 for j in range(n)]]
                # Rejection spec differs from target-alone at T=1.0 seed by seed, yet keeps its distribution, stays in vocab and varies by seed
                shift = 18 if self.spec else 0   # another transcript, the same distribution
                return [[(p[0] + (seed or 0) * 3 + j + shift) % 60 for j in range(n)]]

            def sampling(self, **kw):
                return kw

            @property
            def runner(self):   # each request answered at once by generate
                mo, queue = self, []
                class Runner:
                    add_request = staticmethod(lambda rid, p, kw: queue.append((rid, p, kw)))
                    has_work = staticmethod(lambda: bool(queue))
                    def step(self):
                        out = [SimpleNamespace(rid=rid, finish_reason="length", token_ids=mo.generate([p], kw["max_tokens"], kw["temperature"], kw["seed"])[0])
                               for rid, p, kw in queue]
                        queue.clear()
                        return out
                return Runner()

            def with_config(self, config):   # pack check reuses one open across runner configs
                return self

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        return FakeModel

    import goethe_engine.api as api_mod
    monkeypatch.setattr(api_mod, "Model", make_fake())
    ok = CK.check("toy.gcpack", "w", "d", n=16)
    assert ok["failures"] == [] and ok["pairs"] == [t_rej["id"]]

    monkeypatch.setattr(api_mod, "Model", make_fake(bad_greedy=True))
    bad_g = CK.check("toy.gcpack", "w", "d", n=16)
    assert any("greedy (T=0) output differs" in f for f in bad_g["failures"])

    monkeypatch.setattr(api_mod, "Model", make_fake(ignore_sampling=True))
    bad_s = CK.check("toy.gcpack", "w", "d", n=16)
    assert any("ignores sampling" in f for f in bad_s["failures"])



def test_default_accept_rejection_reaches_the_runtime_policy(tmp_path, key, mocklib, monkeypatch):
    """A tolerance pair that declares default_accept 'rejection' opens with accept=rejection in its policy; an exact pair without."""
    from goethe_engine.backends.gc import abi as GA
    from toypack import toy_pack
    seen = []
    class Spy(GA.OpenParams):
        def __init__(self, *a):
            seen.append(a[9])
            super().__init__(*a)
    monkeypatch.setattr(GA, "OpenParams", Spy)
    def rej(m):
        for b in m["buckets"]:
            b["determinism"] = "tolerance"
        t = next(b for b in m["buckets"] if b["role"] == "target")
        t["spec_caps"] = dict(t["spec_caps"], accept=["exact", "rejection"], default_accept="rejection")
    for sub, mut, numerics in (("rej", rej, "tolerance"), ("exact", None, "invariant")):
        pack, w, dw = toy_pack(str(tmp_path / sub), key, mocklib, spec=True, mutate=mut)
        GcBackend(pack, w, drafter_weights=dw, sku="mock", trusted=(key.kid,), numerics=numerics).close()
    assert seen == [b"ar:3,accept=rejection", b"ar:3"]


@pytest.mark.parametrize("mode", [None, "sample"])
def test_a_pair_handle_runs_its_first_rounds_at_open_and_shows_nothing(tmp_path, key, mocklib, monkeypatch, mode):
    """A pair handle prefills, runs a greedy round and, where its runtime samples on the device, a sampled one at open, then releases
    them: the step count is zero and a request answers as on a handle that skipped them."""
    from goethe_engine.api import Model
    from toypack import toy_pack
    if mode:
        monkeypatch.setenv("GCK_MOCK_SPEC", mode)
    seen, step = [], GcBackend.step
    monkeypatch.setattr(GcBackend, "step", lambda self, work, pad_cols=0: seen.append([(w.spec, w.sample) for w in work]) or step(self, work, pad_cols))
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True)
    outs = []
    for warm in (True, False):
        if not warm:
            monkeypatch.setattr(GcBackend, "_warm_round", lambda self: None)
        seen.clear()
        with Model(pack, w, drafter=dw, sku="mock", trusted=(key.kid,)) as mo:
            assert mo.backend.spec and mo.backend.stats["steps"] == 0
            opened = list(seen)
            outs.append(mo.generate([list(range(1, 9))], 16, **(dict(temperature=1.0, seed=3) if mode else {}))[0])
        assert opened == ([[(False, False)], [(True, False)]] + [[(True, True)]] * bool(mode) if warm else []), opened
    assert outs[0] == outs[1] and len(outs[0]) == 16


def rejection_pack(tmp_path, key, mocklib):
    """A tolerance pair that declares accept [exact, rejection], default rejection, beside a 2-lane batch target."""
    from toypack import toy_pack
    def rej(m):
        for b in m["buckets"]:
            b["determinism"] = "tolerance"
        t = m["buckets"][0]
        t["spec_caps"] = dict(t["spec_caps"], accept=["exact", "rejection"], default_accept="rejection")
        m["buckets"].append(dict(t, id="target.mock.K1.2.256", ncol=2, batch=True, io=None))
    return toy_pack(str(tmp_path), key, mocklib, spec=True, mutate=rej)


def request(mo, prompt, kw, accept=None):
    """The tokens of one request on the handle's engine, its acceptance rule set (None: the handle's default)."""
    from dataclasses import replace
    sp = mo.sampling(**kw)
    mo.runner.add_request("r", prompt, sp if accept is None else replace(sp, accept=accept))
    out = []
    while mo.runner.has_work():
        for o in mo.runner.step():
            out += o.token_ids
    return out


@pytest.mark.parametrize("per_item", [True, False])
def test_a_request_picks_its_acceptance_where_the_runtime_reads_it_per_item(tmp_path, key, mocklib, monkeypatch, per_item):
    """On a gc ABI 1.4 runtime a pair serves every rule its pack declares, per request: unset takes default_accept (GC_W_REJECT set),
    exact clears the flag and samples what the target alone samples. A 1.3 runtime keeps the open policy's rule: exact is refused and
    the flag is never sent."""
    from goethe_engine.backends.gc import abi as GA
    from goethe_engine.api import Model
    from goethe_engine.core.errors import UnsupportedParameter
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    if not per_item:   # a runtime before 1.4 rejection samples by its open policy alone
        monkeypatch.setenv("GCK_MOCK_ACCEPT_POLICY", "1")
        bind = GA.bind
        def bind13(path):
            L = bind(path)
            L.gc_abi_version = lambda: 1 << 16 | 3
            return L
        monkeypatch.setattr(GA, "bind", bind13)
    flags, item_flags = [], GcBackend._item_flags
    monkeypatch.setattr(GcBackend, "_item_flags", lambda self, w, dev_tok: flags.append(item_flags(self, w, dev_tok)) or flags[-1])
    p, w, dw = rejection_pack(tmp_path, key, mocklib)
    prompt, kw = list(range(1, 9)), dict(max_tokens=16, temperature=1.0, seed=5)
    with Model(p, w, numerics="tolerance", sku="mock", trusted=(key.kid,)) as mo:
        ref = mo.generate([prompt], **kw)[0]
    with Model(p, w, drafter=dw, numerics="tolerance", sku="mock", trusted=(key.kid,)) as mo:
        assert mo.backend.accepts == (("rejection", "exact") if per_item else ("rejection",))
        flags.clear()
        assert request(mo, prompt, kw) != ref and any(f & GA.W_REJECT for f in flags) == per_item
        if per_item:
            flags.clear()
            assert request(mo, prompt, kw, "exact") == ref and not any(f & GA.W_REJECT for f in flags)
        else:
            with pytest.raises(UnsupportedParameter, match="accept 'exact' refused: this pair's device rounds accept rejection"):
                request(mo, prompt, kw, "exact")


@pytest.mark.parametrize("mode,policy,fails", [("reject", False, None), ("reject_p", False, "chi-square"),
                                               ("reject", True, "a seeded sample differs from its target alone's")])
def test_pack_check_refuses_a_rejection_sampler_that_changes_the_distribution(tmp_path, key, mocklib, monkeypatch, mode, policy, fails):
    """A rejection pair's sampled tokens follow its target alone's distribution (chi-square); a residual drawn from p instead of
    max(0, p - q) passes greedy and liveness but fails the test. A pair that also declares exact serves it per request on the same
    handle (gc ABI 1.4): a runtime that keeps its open policy's rejection for an exact request fails the seeded check."""
    monkeypatch.setenv("GCK_MOCK_SPEC", mode)
    if policy:
        monkeypatch.setenv("GCK_MOCK_ACCEPT_POLICY", "1")
    p, w, dw = rejection_pack(tmp_path, key, mocklib)
    r = CK.check(p, w, dw, trusted=(key.kid,), sku="mock")
    assert r["pairs"] == ["target.mock.K1.4v.256"] and r["chi2"]["target.mock.K1.4v.256"]["n"] == CK.DRAWS, r
    assert (not r["failures"]) if fails is None else any(fails in f for f in r["failures"]), r


def test_chi2_matches_known_quantiles_and_merges_rare_paths():
    for x, k in ((6.635, 1), (9.210, 2), (11.345, 3), (23.209, 10), (135.807, 100)):
        assert abs(CK.chi2_sf(x, k) - 0.01) < 2e-4, (x, k)
    same = [(i % 7, i % 3) for i in range(3000)]
    assert CK.chi2_two_sample(same, same) == 1.0
    assert CK.chi2_two_sample(same, [(i % 6, i % 3) for i in range(3000)]) < 1e-6
    assert CK.chi2_two_sample([(1, i) for i in range(500)], [(1, i + 500) for i in range(500)]) == 1.0, "rare paths merge to their first token"


CELL = dict(b=[1, 2, 4], on_tok_s=[300.0, 500.0, 600.0], off_tok_s=[200.0, 400.0, 700.0])   # rounds slower only at 4 sequences


@pytest.mark.parametrize("cell,n,off", [
    (None, 4, set()),                                                     # no measurement: rounds at every batch size
    (CELL, 4, {3, 4}),                                                    # 3 takes the cell of 4, the smallest measured size above it
    (CELL, 8, {3, 4, 5, 6, 7, 8}),                                        # beyond the widest measured size: the widest's choice
    (dict(CELL, off_tok_s=[100.0, 100.0, 100.0]), 4, set()),
    (dict(b=[1], on_tok_s=[1.0], off_tok_s=[2.0]), 3, {1, 2, 3}),
    (dict(CELL, b=[2, 1, 4]), 4, ValueError),
    (dict(CELL, b=[1, 2]), 4, ValueError),
    (dict(CELL, on_tok_s=[1.0, "x", 2.0]), 4, ValueError),
    (dict(CELL, b=[0, 2, 4]), 4, ValueError),
])
def test_rounds_off_follows_the_measured_spec_cell(cell, n, off):
    from goethe_engine.core.spec import rounds_off
    if off is ValueError:
        with pytest.raises(ValueError, match="spec cell"):
            rounds_off(cell, n)
    else:
        assert rounds_off(cell, n) == off


def lane_pair(tmp_path, key, mocklib, monkeypatch, sub="p", n=4, entries=1):
    """A toy pair of n lanes on the mock (sampling on the device) beside its target alone's 2-column ladder (to n columns); entries: its
    spec entries, all of one target."""
    from toypack import toy_pack
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    monkeypatch.setenv("GCK_MOCK_SPEC_LANES", str(n))
    def lanes(m):
        m["buckets"] += [dict(m["buckets"][0], id=f"target.mock.K1.{k}.256", ncol=k, batch=True, io=None) for k in sorted({2, n})]
        m["buckets"][0].update(lanes=n)
        m["spec"] += [dict(m["spec"][0], name=f"e{i}") for i in range(1, entries)]
    return toy_pack(str(tmp_path / sub), key, mocklib, spec=True, mutate=lanes)


def record(pack, arch_rec):
    """PACK.check.json of this manifest holding arch_rec for sm_120a."""
    with open(pack, "rb") as f:
        raw = PV.read_container_v(f, os.path.getsize(pack))[3]
    import hashlib
    json.dump(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), arches={"sm_120a": arch_rec}), open(pack + ".check.json", "w"))


PAIR = "target.mock.K1.4v.256"
MID = dict(b=[1, 2, 4], on_tok_s=[300.0, 400.0, 600.0], off_tok_s=[200.0, 500.0, 500.0])   # rounds slower only at 2 sequences
ONE = dict(b=[1, 2, 4], on_tok_s=[300.0, 400.0, 500.0], off_tok_s=[200.0, 500.0, 700.0])   # rounds faster only at 1 sequence


@pytest.mark.parametrize("rec,off,note", [
    (None, set(), None),
    (dict(failures=[], spec={PAIR: MID}), {2}, "speculative rounds off at [2] active sequences"),   # at 4 lanes the pair wins: it opens
    (dict(failures=[], spec={PAIR: ONE}), {2, 3, 4}, "speculative rounds off at [2, 3, 4]"),   # it wins at 1 alone: one handle, rounds at 1
    (dict(failures=["x"], spec={PAIR: CELL}), set(), None),                          # a failed record steers nothing
    (dict(failures=[], spec={"target.mock.K1.8v.256": CELL}), set(), None),         # another pair's cell
    (dict(failures=[], spec={PAIR: dict(CELL, b=[4, 2, 1])}), set(), "is ignored"),
    (dict(failures=[], spec=[1]), set(), "is ignored"),
])
def test_a_pair_decodes_without_rounds_where_its_spec_cell_measured_them_slower(tmp_path, key, mocklib, monkeypatch, capfd, rec, off, note):
    """Through the C ABI (the mock libgck): a 4-lane pair reads pack check's spec cell of its target on this arch from a record without
    failures; the scheduler then runs no round in a step whose active batch size the cell measured faster without them. The outputs equal
    those with rounds at every size, without them at every size and of the target alone (greedy and seeded)."""
    from goethe_engine.api import Model
    from goethe_engine.core.scheduler import Scheduler
    pack, w, dw = lane_pair(tmp_path, key, mocklib, monkeypatch)
    if rec is not None:
        record(pack, rec)
    seen, schedule = [], Scheduler.schedule
    def spy(self):
        n = len(self.running)
        items, copies = schedule(self)
        seen.append((n, {it.spec for it in items if it.n == 1}))
        return items, copies
    monkeypatch.setattr(Scheduler, "schedule", spy)
    ps, limits = [[1 + (i * 7 + j) % 40 for j in range(6 + i)] for i in range(4)], (6, 16, 28, 44)
    def run(mo, kw):
        r, out = mo.runner, {}
        for i, (p, k) in enumerate(zip(ps, limits)):
            r.add_request(i, p, mo.sampling(max_tokens=k, **kw))
        while r.has_work():
            for o in r.step():
                out.setdefault(o.rid, []).extend(o.token_ids)
        return [out[i] for i in range(4)]
    with Model(pack, w, B=1, sku="mock", trusted=(key.kid,)) as mo:
        alone = {kw: [mo.generate([p], k, **dict(kw))[0] for p, k in zip(ps, limits)] for kw in ((), (("temperature", 1.0), ("seed", 5)))}
    with Model(pack, w, drafter=dw, B=4, sku="mock", trusted=(key.kid,)) as mo:
        assert mo.backend.spec_off == off
        err = capfd.readouterr().err
        assert (note in err) if note else "spec cell" not in err and "rounds off" not in err, err
        for kw, ref in alone.items():
            for cfg in (None, dict(spec_off=frozenset()), dict(spec_off=frozenset(range(1, 5)))):
                seen.clear()
                assert run(mo.with_config(cfg), dict(kw)) == ref, (kw, cfg)
                want = off if cfg is None else cfg["spec_off"]
                assert all(spec == ({False} if n in want else {True}) for n, spec in seen if spec), seen
                assert {n for n, spec in seen if spec} == {1, 2, 3, 4}, seen   # every size the staggered limits pass through


@pytest.mark.parametrize("cells", [True, False])
@pytest.mark.parametrize("env,fails", [({}, None), ({"GCK_MOCK_PLAIN_BAD": "1"}, f"{PAIR}: a decode without speculative rounds differs")])
def test_pack_check_records_a_pairs_spec_cell_and_proves_its_decode_without_rounds(tmp_path, key, mocklib, monkeypatch, env, fails, cells, capfd):
    """pack check with --cells times a pair's decode with its rounds and without them at each batch size (1, 2, 4 of 4 lanes) on the
    same handle, and with or without cells proves the decode without rounds samples what the target alone samples (greedy and each
    seed). The mock's round costs 5 ms and a decode without one nothing, so the cell measures rounds slower at every size and a pair
    opened beside the record runs none; a decode without rounds that differs fails the check, and its record steers nothing, as does
    a record without cells."""
    from goethe_engine.pack import sign
    from goethe_engine.api import Model
    monkeypatch.setenv("GCK_MOCK_DECODE_US", "5000")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w, dw = lane_pair(tmp_path, key, mocklib, monkeypatch)
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock"] + ["--cells"] * cells)
    r = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert done.value.code == int(bool(fails)) and ((not r["failures"]) if fails is None else any(fails in f for f in r["failures"])), r
    if not cells:
        assert r["cells"] is False and "spec" not in r and "decode" not in r, r
        with Model(pack, w, drafter=dw, B=4, sku="mock", trusted=(key.kid,)) as mo:
            assert (mo.backend.spec, mo.backend.spec_off) == (True, set())
        return
    c = r["spec"][PAIR]
    assert c["b"] == [1, 2, 4] and all(off > on for on, off in zip(c["on_tok_s"], c["off_tok_s"])), c
    d = r["decode"][PAIR]   # the pair's decode cell: its rounds at 4 against 1, from the same measurement
    assert (d["lanes"], d["one_tok_s"], d["batch_tok_s"]) == (4, c["on_tok_s"][0], c["on_tok_s"][-1]) and d["gain"] == pytest.approx(d["batch_tok_s"] / d["one_tok_s"], abs=0.01), d
    assert [(x["temperature"], x["ctx"] > 8) for x in d["by"]] == [(0.7, False), (1.0, False), (0.0, True)], d   # its rounds' other classes
    with Model(pack, w, drafter=dw, B=4, sku="mock", trusted=(key.kid,)) as mo:   # rounds slower at 4: its target alone opens instead
        assert (mo.backend.spec, mo.backend.spec_off) == ((True, set()) if fails else (False, set()))
    if not fails:   # --cells again beside that passing record: only the cells run (a decode without rounds the proofs would now catch
        offs, init = [], Engine.__init__   # passes unseen), every runner but the cell's own off one runs rounds, and the record keeps its proofs
        def spy(self, be, cfg=None, **kw):
            init(self, be, cfg, **kw)
            if getattr(be, "spec_width", 0):
                offs.append(self.cfg.spec_off)
        monkeypatch.setattr(Engine, "__init__", spy)
        monkeypatch.setenv("GCK_MOCK_PLAIN_BAD", "1")
        with pytest.raises(SystemExit) as again:
            PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cells"])
        r2 = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
        assert again.value.code == 0 and offs.count(frozenset({1, 2, 3, 4})) == 1 and set(offs) == {frozenset(), frozenset({1, 2, 3, 4})}, offs
        assert {k: r2[k] for k in ("pairs", "targets", "proved", "failures")} == {k: r[k] for k in ("pairs", "targets", "proved", "failures")}, r2
        assert r2["spec"][PAIR]["b"] == [1, 2, 4] and set(r2["ttft"]) == set(r["ttft"]), r2   # the pair's and the target alone's cells, measured again
        assert "goethe-engine: pack check stage spec cell " + PAIR in capfd.readouterr().err   # each stage's wall on stderr


def test_pack_check_cells_keep_each_finished_cell_and_run_the_buckets_asked(tmp_path, key, mocklib, monkeypatch, capfd):
    """--cells beside a passing record writes the record after each handle's cells, so a check stopped after the pair's keeps its spec
    cell; --cell-buckets runs only those target buckets' cells (no pair cell: its target is not asked) and keeps the cells the record
    has; without --cells it is refused; a target's second spec entry opens no handle for cells its first ran."""
    from goethe_engine.pack import sign
    monkeypatch.setenv("GCK_MOCK_DECODE_US", "5000")
    pack, w, dw = lane_pair(tmp_path, key, mocklib, monkeypatch, entries=2)
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    with pytest.raises(SystemExit):
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock"])
    with pytest.raises(SystemExit) as no:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cell-buckets", PAIR])
    assert "--cell-buckets" in str(no.value.code), no.value.code
    put = PV._atomic
    def stop(path, parts):   # the job's cap, reached once the pair's cells are written
        put(path, parts)
        if "spec" in json.load(open(path))["arches"]["sm_120a"]:
            raise KeyboardInterrupt
    monkeypatch.setattr(PV, "_atomic", stop)
    with pytest.raises(KeyboardInterrupt):
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cells"])
    r = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert r["cells"] is True and PAIR in r["spec"] and "ttft" not in r and not r["failures"], r
    monkeypatch.setattr(PV, "_atomic", put)
    capfd.readouterr()
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cells", "--cell-buckets", "target.mock.K1.4.256"])
    r2 = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert done.value.code == 0 and r2["spec"] == r["spec"] and set(r2["ttft"]) == {"target.mock.K1.4.256"}, r2
    assert "stage spec cell" not in capfd.readouterr().err
    with pytest.raises(SystemExit):
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cells"])
    e = capfd.readouterr().err   # the pair once, then its target alone's two widths
    assert "opened the pack 3 times" in e and e.count("stage spec cell") == 1, e


def test_pack_check_cells_refuse_a_failing_record_and_a_pair_without_its_drafter(tmp_path, key, mocklib, monkeypatch):
    """--cells beside this engine's failing record of the pack is refused (a failing pack gets no cells), and a pair pack checked with
    the target's weights alone is refused unless that folder holds the files the pack's drafter names (drafter_in)."""
    from goethe_engine.pack import sign
    pack, w, dw = lane_pair(tmp_path, key, mocklib, monkeypatch)
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    monkeypatch.setenv("GCK_MOCK_PLAIN_BAD", "1")
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock"])
    assert done.value.code == 1
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cells"])
    assert "REFUSED" in str(done.value.code) and "a failing pack gets no cells" in str(done.value.code), done.value.code
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", w, "--sku", "mock"])
    assert "REFUSED" in str(done.value.code) and "--weights TARGET DRAFTER" in str(done.value.code), done.value.code
    with open(pack, "rb") as f:
        m = json.loads(PV.read_container_v(f, os.path.getsize(pack))[3])
    assert (PS.drafter_in(m, os.path.dirname(w)), PS.drafter_in(m, w), PS.drafter_in(m, str(tmp_path))) == ([dw], None, None)


WIDE = dict(b=[1, 2, 4, 8], on_tok_s=[300.0, 500.0, 600.0, 640.0], off_tok_s=[150.0, 290.0, 560.0, 670.0])   # the pair wins to 4, not at 8
SLOW = dict(WIDE, on_tok_s=[100.0] * 4)                                                  # the pair slower at every size


def signed_index(d, key, pack, cell, expires="2099-01-01T00:00:00Z"):
    """Directory d with index.json and index.sig: one entry of this pack's manifest on sm_120a carrying cell as its pair's spec cell."""
    import hashlib
    from goethe_engine.pack import sign
    with open(pack, "rb") as f:
        raw = PV.read_container_v(f, os.path.getsize(pack))[3]
    e = dict(model=dict(format="gguf", structure=[dict(variant="q4", sha256="a" * 64, keys=[])]), arch="sm_120a", abi_major=3,
             runtime=dict(kind="gc-c", version=1), tier="base", file="toy.gcpack", manifest_sha256=hashlib.sha256(raw).hexdigest(),
             sig=dict(schema=sign.SCHEMA), size=1, min_engine="0.0.0", spec={PAIR: cell})
    ix = json.dumps(dict(schema="gc-pack-index", version=3, serial=1, issued="2019-01-01T00:00:00Z", expires=expires, entries=[e])).encode()
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "index.json"), "wb").write(ix)
    open(os.path.join(d, "index.sig"), "wb").write(key.sign(ix))
    return d


@pytest.mark.parametrize("rec,ix,seqs,kw,alone,note", [
    (None, None, 8, {}, False, None),                                             # no cell: the pair, rounds at every size (as before)
    (SLOW, None, 8, {}, True, "measured it faster without rounds at every count up to 8 sequences; its target alone"),
    (SLOW, None, None, {}, True, "up to 8 sequences"),                            # no pin: the pair's lanes
    (WIDE, None, 8, {}, False, "speculative rounds off at [5, 6, 7, 8]"),         # it wins up to 4: the pair, its rounds per step
    (WIDE, None, 4, {}, False, "speculative rounds off at [5, 6, 7, 8]"),         # at 4 the pair wins; per step its rounds stop above 4
    (WIDE, None, 8, {"cells": False}, False, None),                               # pack check's own handles read no cell
    (None, SLOW, 8, {}, True, "up to 8 sequences"),                               # no record: the signed index entry's cell
    (None, "expired", 8, {}, False, "is ignored: index expired"),
    (None, "unsigned", 8, {}, False, "is ignored"),
    (dict(WIDE, off_tok_s=[1.0] * 4), SLOW, 8, {}, False, None),                  # a record's cell before the index's
])
def test_a_pair_opens_its_target_alone_where_its_spec_cell_measured_the_pair_slower(tmp_path, key, mocklib, monkeypatch, capfd, rec, ix, seqs, kw, alone, note):
    """Through the C ABI (the mock libgck): an 8-lane pair beside its target alone's 2- and 8-column ladder. At open the engine reads
    the pair's spec cell (a passing pack check record beside the pack, else the signed index entry of its manifest and arch) and opens
    the target alone instead where the cell measured the pair slower at every size up to the concurrency served (the caller's max_num_seqs pin, else the
    pair's lanes). Either way the outputs equal the target alone's, greedy and seeded."""
    from goethe_engine.api import Model
    pack, w, dw = lane_pair(tmp_path, key, mocklib, monkeypatch, n=8)
    if rec is not None:
        record(pack, dict(failures=[], spec={PAIR: rec}))
    d = None if ix is None else signed_index(str(tmp_path / "ix"), key, pack, SLOW, **({"expires": "2020-01-01T00:00:00Z"} if ix == "expired" else {}))
    if ix == "unsigned":
        os.remove(os.path.join(d, "index.sig"))
    ps = [[1 + (i * 7 + j) % 40 for j in range(6 + i)] for i in range(8)]
    with Model(pack, w, B=1, sku="mock", trusted=(key.kid,)) as mo:
        ref = {t: mo.generate(ps, 12, **dict(t)) for t in ((), (("temperature", 1.0), ("seed", 5)))}
    capfd.readouterr()
    with Model(pack, w, drafter=dw, B=1, sku="mock", trusted=(key.kid,), index=d, config=dict(max_num_seqs=seqs), **kw) as mo:
        err = capfd.readouterr().err
        assert (mo.backend.spec, mo.backend.bucket["id"]) == ((False, "target.mock.K1.8.256") if alone else (True, PAIR)), err
        assert (note in err) if note else "spec cell" not in err and "faster" not in err, err
        for t, want in ref.items():
            assert mo.generate(ps, 12, **dict(t)) == want, t


def test_a_target_alone_chosen_at_open_narrows_its_ladder_when_the_widest_cannot_launch(tmp_path, key, mocklib, monkeypatch, capfd):
    """The pair left out by its spec cell stays out when the target alone's 8-column ladder cannot get its launch memory: the next
    narrower ladder opens (once), never the pair again."""
    from goethe_engine.api import Model
    pack, w, dw = lane_pair(tmp_path, key, mocklib, monkeypatch, n=8)
    record(pack, dict(failures=[], spec={PAIR: SLOW}))
    monkeypatch.setenv("GCK_MOCK_LAUNCH_MAX", "4")
    with Model(pack, w, drafter=dw, B=1, sku="mock", trusted=(key.kid,), config=dict(max_num_seqs=8)) as mo:
        assert (mo.backend.spec, mo.backend.bucket["id"]) == (False, "target.mock.K1.2.256")
    assert capfd.readouterr().err.count("its target alone serves them") == 1


@pytest.mark.parametrize("per_item", [True, False])
def test_an_explicit_open_policy_accept_is_the_handles_default(tmp_path, key, mocklib, monkeypatch, per_item):
    """The pack declares default_accept rejection but the caller opens with policy accept=exact. A pre-1.4 runtime runs the policy's
    rule whatever the engine asks, so the handle must advertise it (else it says rejection while exact runs, and refuses exact);
    a 1.4 runtime reads GC_W_REJECT per item, so an unset request must follow the policy too."""
    from goethe_engine.backends.gc import abi as GA
    from goethe_engine.api import Model
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    if not per_item:
        monkeypatch.setenv("GCK_MOCK_ACCEPT_POLICY", "1")
        bind = GA.bind
        def bind13(path):
            L = bind(path)
            L.gc_abi_version = lambda: 1 << 16 | 3
            return L
        monkeypatch.setattr(GA, "bind", bind13)
    flags, item_flags = [], GcBackend._item_flags
    monkeypatch.setattr(GcBackend, "_item_flags", lambda self, w, dev_tok: flags.append(item_flags(self, w, dev_tok)) or flags[-1])
    p, w, dw = rejection_pack(tmp_path, key, mocklib)
    prompt, kw = list(range(1, 9)), dict(max_tokens=16, temperature=1.0, seed=5)
    with Model(p, w, numerics="tolerance", sku="mock", trusted=(key.kid,)) as mo:
        ref = mo.generate([prompt], **kw)[0]
    with Model(p, w, drafter=dw, numerics="tolerance", sku="mock", trusted=(key.kid,), policy="ar:3,accept=exact") as mo:
        assert mo.backend.accepts == (("exact", "rejection") if per_item else ("exact",))
        flags.clear()
        assert request(mo, prompt, kw) == ref and not any(f & GA.W_REJECT for f in flags)
