"""Conformance of a gc-c pack runtime behind GcBackend and the Engine. Backend-agnostic properties (batch invariance,
chunking, prefix cache, small pool and preemption, seeded sampling, tree verify + commit, error codes) run against
the mock libgck by default. Against real packs (on a GPU box):
  GC_CONF_PACK=<signed pack dir> GC_CONF_WEIGHTS=<file>[:<file>...] [GC_CONF_SKU=<sku>] [GC_CONF_CONTRACT=K1]
  [GC_CONF_KEYID=<key id>]  python -m pytest tests/test_gc_conformance.py
(GC_CONF_KEYID trusts that key for this run; without it the pinned allow-list applies). Mock-only checks compare
against the closed-form oracle of conftest.py."""
import os
import random
from dataclasses import replace

import numpy as np
import pytest

from conftest import fake_greedy
from goethe_engine import Config, Engine, SamplingParams
from goethe_engine.core.backend import Work
from goethe_engine.backends.gc.backend import GcBackend
from goethe_engine.pack import verify as PV
from toypack import toy_pack

REAL = os.environ.get("GC_CONF_PACK")


@pytest.fixture(scope="module")
def make(tmp_path_factory, key, mocklib, request):
    """A backend per distinct (B, ctx, pool_blocks), shared by the module's tests: a real pack is opened once per shape, not once per
    test (each open costs device seconds). Tests leave it as they found it (every sequence released, every toggle restored)."""
    made = {}

    def factory(**kw):
        k = tuple(kw.get(x) for x in ("B", "ctx", "pool_blocks"))
        if k not in made:
            if REAL:
                made[k] = GcBackend(REAL, os.environ["GC_CONF_WEIGHTS"].split(":"), sku=os.environ.get("GC_CONF_SKU"),
                                    contract=os.environ.get("GC_CONF_CONTRACT"),
                                    trusted=(os.environ["GC_CONF_KEYID"],) if "GC_CONF_KEYID" in os.environ else None, **kw)
            else:
                pack, w, _ = toy_pack(str(tmp_path_factory.mktemp("conf")), key, mocklib)
                made[k] = GcBackend(pack, w, sku="mock", trusted=(key.kid,), **kw)
        return made[k]
    yield factory
    tr = request.config.pluginmanager.get_plugin("terminalreporter")   # absent in an xdist worker
    if tr:
        tr.write_line(f"conformance: {len(made)} opens of the pack, one per (B, ctx, pool_blocks): {sorted(made, key=str)}")
    for b in made.values():
        b.close()


def prompts(be, n=6, seed=3):
    rng, hi = random.Random(seed), max(8, min(be.vocab_size - 1, 900))
    base = [rng.randrange(1, hi) for _ in range(40)]
    return [base[:rng.choice([1, 5, 9, 17, 33, 40])] + [rng.randrange(1, hi) for _ in range(rng.randint(1, 6))]
            for _ in range(n)]


def gen(be, ps, k=12, params=None, **cfg):
    eng = Engine(be, Config(max_model_len=min(be.max_len, 200), **cfg))
    out = eng.generate([(p, params or SamplingParams(max_tokens=k)) for p in ps])
    eng.check()
    return [o[0] for o in out]


def batch_only(be):
    """A single stream pack (linear KV, one slot) has no batch to invariance-test: these properties are about paged multi sequence buckets."""
    if not be.paged or be.max_seqs < 2:
        pytest.skip("single stream pack: no multi sequence batch")


def test_abi_and_layout(make):
    be = make()
    assert be.L.gc_abi_version() >> 16 == 1
    lo = be.layout
    assert lo.vocab > 1 and lo.max_seqs >= 1 and lo.num_blocks >= 1 and lo.block_size >= 1 and lo.max_ctx >= lo.block_size
    assert be.geometry.dtype in ("f16", "fp8")


def test_a_shape_opens_once(make):
    """One open per (B, ctx, pool_blocks) for the module's tests, not one per test."""
    assert make() is make()


def test_batch_invariance_and_chunking(make):
    be = make()
    batch_only(be)
    ps = prompts(be)
    alone = [gen(be, [p], 12, max_num_seqs=1, prefix_cache=False)[0] for p in ps]
    for cfg in (dict(max_num_seqs=8), dict(max_num_seqs=8, max_num_batched_tokens=7, prefix_cache=False),
                dict(max_num_seqs=3, max_num_batched_tokens=64)):
        assert gen(be, ps, **cfg) == alone, cfg


def test_prefix_cache_and_copy_blocks(make):
    be = make()
    batch_only(be)
    base = prompts(be, 1)[0] * 3
    ps = [base[:30] + [5, 6], base[:30] + [7], base[:30] + [5, 6], base[:19]]
    assert gen(be, ps, max_num_seqs=4) == gen(be, ps, max_num_seqs=4, prefix_cache=False)
    # a page pack (window ring, recurrent state) caches whole-page snapshots: the repeat of a finished prompt hits
    eng = Engine(be, Config(max_model_len=min(be.max_len, 200), max_num_seqs=4))
    cold = eng.generate([(ps[0], SamplingParams(max_tokens=12))])
    warm = eng.generate([(ps[0], SamplingParams(max_tokens=12)), (ps[0] + cold[0][0], SamplingParams(max_tokens=12))])
    assert warm[0] == cold[0]
    assert (eng.metrics()["prefix_hit_tokens"] > 0) == getattr(be, "prefix_cache", True)   # a bounded paged pack shares no blocks
    eng.check()


def test_a_shared_prefix_is_reused_by_a_full_batch(make):
    """B = min(8, lanes) requests share a prefix of several blocks: the first prefills it, the other B - 1 are admitted together on
    their cache hit (a hit of the whole shared prefix each) and all B decode in one step, each as it alone without the cache."""
    be = make()
    batch_only(be)
    if not getattr(be, "prefix_cache", True):
        pytest.skip("a bounded paged pack shares no blocks")
    B, bs = min(8, be.max_seqs), be.geometry.block_size
    shared = (prompts(be, 1)[0] * 64)[:max(40, 2 * bs + 8)]
    ps = [shared + [1 + i, 2 + i] for i in range(B)]
    alone = [gen(be, [p], 12, max_num_seqs=1, prefix_cache=False)[0] for p in ps]
    eng = Engine(be, Config(max_model_len=min(be.max_len, 200), max_num_seqs=B))
    sizes, begin = [], be.step_begin if eng._async else be.step
    hook = lambda work: (sizes.append(len(work)), begin(work))[1]
    setattr(be, "step_begin" if eng._async else "step", hook)   # an instance attribute, deleted below
    try:
        for i, p in enumerate(ps):
            eng.add_request(i, p, SamplingParams(max_tokens=12))
        out, stats = {}, {}
        while eng.has_work():
            for o in eng.step():
                out.setdefault(o.rid, []).extend(o.token_ids)
                stats.update({o.rid: o.stats} if o.finished else {})
    finally:
        delattr(be, "step_begin" if eng._async else "step")
    eng.check()
    assert [out[i] for i in range(B)] == alone
    assert sorted(stats[i]["cached_tokens"] for i in range(B)) == [0] + [len(shared) // bs * bs] * (B - 1), stats
    assert sizes[:2] == [1, B] and B in sizes[2:], sizes


def test_small_pool_preempts_and_matches(make):
    big = make()
    batch_only(big)
    ps = prompts(big, 6)
    need = [-(-(len(p) + 20) // big.layout.block_size) for p in ps]
    assert sum(need) > max(need) + 1
    be = make(pool_blocks=max(need) + 1)  # the longest request fits, all six together do not
    cfg = dict(max_model_len=be.max_len, prefix_cache=False)
    ref = [o[0] for o in Engine(big, Config(max_num_seqs=1, **cfg)).generate([(p, SamplingParams(max_tokens=20)) for p in ps])]
    eng = Engine(be, Config(max_num_seqs=6, **cfg))
    got = eng.generate([(p, SamplingParams(max_tokens=20)) for p in ps])
    # a page pack's page is a sequence's whole reservation: a short pool queues the rest and never preempts
    assert [o[0] for o in got] == ref and (eng.metrics()["preemptions"] > 0 or not be.paged)


def test_forced_preemption_recomputes_to_the_same_tokens(make):
    be = make()
    ps = prompts(be, 5)
    ref = gen(be, ps, 14, max_num_seqs=1, prefix_cache=False)
    for cache in (False, True):
        eng = Engine(be, Config(max_model_len=min(be.max_len, 200), max_num_seqs=5, prefix_cache=cache))
        for i, p in enumerate(ps):
            eng.add_request(i, p, SamplingParams(max_tokens=14))
        out, k = {}, 0
        while eng.has_work():
            for o in eng.step():
                out.setdefault(o.rid, []).extend(o.token_ids)
            eng.check()
            k += 1
            if k % 3 == 0 and eng.sched.running:
                v = eng.sched.running[-1]
                eng.sched._preempt(v)
                be.release(v.sid)
        assert [out[i] for i in range(len(ps))] == ref and eng.metrics()["preemptions"] > 2


def test_seeded_sampling_logits_path_is_batch_independent(make):
    be = make()
    batch_only(be)
    ps = prompts(be)
    sp = SamplingParams(temperature=0.8, top_k=20, seed=11, max_tokens=10)
    alone = [gen(be, [p], params=sp, max_num_seqs=1, prefix_cache=False)[0] for p in ps]
    assert gen(be, ps, params=sp, max_num_seqs=8) == alone


def test_tree_verify_equals_chain_and_commit(make):
    be = make()
    if not be.caps.tree:
        pytest.skip("pack does not advertise tree verify")
    hi = max(8, min(be.vocab_size - 1, 900))
    pre, a, b, c = [3, 9, 4, 1], 7 % hi, 11 % hi, 13 % hi
    blocks = list(range(0, 8))

    def step(sid, pos, toks, par, want):
        w = Work(sid, toks, pos, blocks, want, parents=par)
        return be.step([w])

    step(1, 0, pre, None, 0)
    tree = step(1, 4, [a, b, c], [-1, 0, 0], 3)              # b and c are siblings under a
    step(2, 0, pre, None, 0)
    chain = step(2, 4, [a, c], None, 2)                      # a then c
    assert (tree[2] == chain[1]).all() and (tree[0] == chain[0]).all()
    be.commit(1, 4, [0, 2])                                  # keep a, c as rows 4, 5
    after_tree = step(1, 6, [a], None, 1)
    after_chain = step(2, 6, [a], None, 1)
    be.release(1)
    be.release(2)
    assert (after_tree == after_chain).all()


def test_errors_are_codes_not_crashes(make):
    be = make()
    with pytest.raises(RuntimeError, match="gc call failed"):
        be.step([Work(1, [1, 2], 0, [10_000], 1)])
    be.release(1)
    be.release(999)   # unknown sid is not an error


@pytest.mark.skipif(bool(REAL), reason="oracle is the mock's")
def test_mock_matches_closed_form_oracle(make):
    be = make()
    ps = [[1, 2, 3, 4, 5], [9], [4, 4, 4, 4, 4, 4, 4]]
    assert gen(be, ps, 9, max_num_seqs=4) == [fake_greedy(p, 9) for p in ps]


@pytest.mark.skipif(bool(REAL), reason="mock spec pack")
def test_mock_spec_round_matches_oracle(tmp_path, key, mocklib):
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True)
    be = GcBackend(pack, w, drafter_weights=dw, sku="mock", trusted=(key.kid,))
    assert be.spec and be.spec_width == 4 and not be.paged
    eng = Engine(be, Config(max_num_seqs=1, prefix_cache=False, max_model_len=100))
    got = eng.generate([([1, 2, 3], SamplingParams(max_tokens=11))])
    assert got[0][0] == fake_greedy([1, 2, 3], 11)
    be.close()


@pytest.mark.skipif(bool(REAL), reason="mock library")
def test_abi_1_0_struct_sizes_still_load(make, tmp_path, key, mocklib):
    import ctypes as C
    from goethe_engine.backends.gc import abi as GA
    be = make()
    assert be.L.gc_abi_version() == (1 << 16 | 9) and be.state_pages == 0

    class Open10(C.Structure):
        _fields_ = GA.OpenParams._fields_[:-3]

    class Layout10(C.Structure):
        _fields_ = GA.Layout._fields_[:17]
    pack, w, _ = toy_pack(str(tmp_path / "old"), key, mocklib)
    stage = PV.stage(pack, trusted=(key.kid,))
    ws, bk = GA.arr(C.c_char_p, [w.encode()]), GA.arr(C.c_char_p, [b"target.mock.K1.2.256"])
    p = Open10(C.sizeof(Open10), GA.OPEN_NO_CHECK, os.fsencode(stage.dir), ws, 1, -1, bk, 1, 0, None, None)
    h = C.c_void_p()
    assert be.L.gc_open(C.cast(C.byref(p), C.POINTER(GA.OpenParams)), C.byref(h)) == 0
    lo = Layout10(size=C.sizeof(Layout10))
    assert be.L.gc_layout_get(h, C.cast(C.byref(lo), C.POINTER(GA.Layout))) == 0 and lo.num_blocks > 0
    be.L.gc_close(h)
    stage.close()


@pytest.mark.skipif(bool(REAL), reason="mock ABI 1.2 compatibility")
def test_abi_1_2_backward_compatibility(tmp_path, key, mocklib, mocklib12):
    d12, d13 = tmp_path / "p12", tmp_path / "p13"
    d12.mkdir()
    d13.mkdir()
    p12, w12, _ = toy_pack(str(d12), key, mocklib12)
    p13, w13, _ = toy_pack(str(d13), key, mocklib)
    be12 = GcBackend(p12, w12, sku="mock", trusted=(key.kid,))
    be13 = GcBackend(p13, w13, sku="mock", trusted=(key.kid,))
    try:
        assert be12.L.gc_abi_version() == (1 << 16 | 2)
        assert not be12.device_sample and not be12.device_bitmask and not be12.async_step and not be12.flat_batch
        assert be12.graph_buckets == ()
        assert be13.device_sample and be13.device_bitmask and be13.async_step and be13.flat_batch
        assert be13.graph_buckets == (1, 2, 4, 8)
        ps = prompts(be12, 6)
        assert gen(be12, ps, 12, max_num_seqs=6) == gen(be13, ps, 12, max_num_seqs=6)
        sp = SamplingParams(temperature=0.8, top_p=0.875, top_k=15, seed=42, max_tokens=12)
        assert gen(be12, ps, params=sp, max_num_seqs=6) == gen(be13, ps, params=sp, max_num_seqs=6)
    finally:
        be12.close()
        be13.close()


@pytest.mark.skipif(bool(REAL), reason="mock ABI 1.3 device sampling parity")
def test_device_sample_matches_cpu_bit_for_bit(tmp_path, key, mocklib, mocklib12, monkeypatch):
    d12, d13 = tmp_path / "s12", tmp_path / "s13"
    d12.mkdir()
    d13.mkdir()
    p12, w12, _ = toy_pack(str(d12), key, mocklib12)
    p13, w13, _ = toy_pack(str(d13), key, mocklib)
    be12 = GcBackend(p12, w12, sku="mock", trusted=(key.kid,))
    be13 = GcBackend(p13, w13, sku="mock", trusted=(key.kid,))
    try:
        ps = prompts(be13, 6)
        for sp in (
            SamplingParams(temperature=0.5, top_p=1.0, top_k=0, seed=1, max_tokens=14),
            SamplingParams(temperature=0.75, top_p=0.875, top_k=0, seed=7, max_tokens=14),
            SamplingParams(temperature=1.25, top_p=1.0, top_k=10, seed=19, max_tokens=14),
            SamplingParams(temperature=0.9, top_p=0.5, top_k=1, seed=99, max_tokens=10),
            SamplingParams(temperature=1.0, top_p=0.95, top_k=20, seed=1234567, max_tokens=14),
        ):
            assert gen(be13, ps, params=sp, max_num_seqs=6) == gen(be12, ps, params=sp, max_num_seqs=6), sp
        # NaN fails closed (-1 -> error)
        monkeypatch.setenv("GCK_MOCK_FORCE_NAN", "1")
        eng = Engine(be13, Config(max_num_seqs=2, max_model_len=100))
        eng.add_request("nan", [1, 2, 3], SamplingParams(temperature=0.7, seed=3, max_tokens=4))
        outs = eng.step()
        assert len(outs) == 1 and outs[0].finish_reason == "error"
        eng.check()
    finally:
        be12.close()
        be13.close()


def test_device_edits_match_the_host_sampler(make, monkeypatch):
    """gc.h 1.5: min_p, the penalties, logit bias, allowed ids (the bitmask) and logprobs applied on the device give the host sampler's
    tokens and logprobs (float32), greedy and seeded, in one batch; a device that edits off the host's contract changes them."""
    be = make()
    if not be.device_params:
        pytest.skip("the runtime applies no sampling parameter on the device")
    cases = [SamplingParams(logit_bias=((5, 3.0),), repetition_penalty=1.3, logprobs=3),
             SamplingParams(temperature=1.0, seed=7, min_p=0.2, presence_penalty=0.5, frequency_penalty=0.3, logprobs=2),
             SamplingParams(temperature=0.8, seed=3, top_k=10, allowed_token_ids=(3, 5, 7, 9, 11), logit_bias=((7, -2.0),)),
             SamplingParams(temperature=1.2, seed=11, top_p=0.9, min_p=0.05, repetition_penalty=0.8, logit_bias=((2, 1.5), (9, -1.0))),
             SamplingParams(frequency_penalty=-0.4, logprobs=0)]
    ps = prompts(be, 2 * len(cases))

    def run(dev):
        saved = be.device_params, be.device_bitmask
        be.device_params, be.device_bitmask = (saved if dev else (frozenset(), False))
        try:
            eng, got = Engine(be, Config(max_num_seqs=len(ps), max_model_len=min(be.max_len, 200))), {}
            for i, p in enumerate(ps):
                eng.add_request(i, p, replace(cases[i % len(cases)], max_tokens=12))
            while eng.has_work():
                for o in eng.step():
                    t, lp = got.setdefault(o.rid, ([], []))
                    t += o.token_ids
                    lp += o.logprobs or []
            eng.check()
            return got
        finally:
            be.device_params, be.device_bitmask = saved
    host, dev = run(False), run(True)
    for i in host:
        (ht, hl), (dt, dl) = host[i], dev[i]
        assert dt == ht and [[t for t, _ in x[1]] for x in dl] == [[t for t, _ in x[1]] for x in hl], (i, cases[i % len(cases)])
        assert all(abs(a - b) < 1e-5 for x, y in zip(dl, hl) for a, b in zip([x[0]] + [v for _, v in x[1]], [y[0]] + [v for _, v in y[1]]))
    monkeypatch.setenv("GCK_MOCK_EDIT_SKEW", "1")
    assert run(True) != dev and run(False) == host


IMG = 7   # the image placeholder id: a supplied row replaces its embedding, so any id serves


def image_req(be, seed, gh=2, gw=2):
    """3 text tokens, an image of gh x gw rows (seeded float16 rows), 2 text tokens: (tokens, media) with t, h, w rope positions (the text
    after the image continues past its largest position) and the decode rope delta that follows from them."""
    n, q, d = gh * gw, 3 + max(gh, gw), be.layout.rows_dim * (1 + be.layout.deepstack)
    rows = np.random.default_rng(seed).uniform(-1, 1, (n, d)).astype(np.float16)
    pos = np.array([[0, 1, 2] + [3] * n + [q, q + 1], [0, 1, 2] + [3 + i for i in range(gh) for _ in range(gw)] + [q, q + 1],
                    [0, 1, 2] + [3 + j for _ in range(gh) for j in range(gw)] + [q, q + 1]], np.int32)
    return [3, 9, 4] + [IMG] * n + [5, 6], (list(range(3, 3 + n)), rows, pos, q + 2 - (5 + n))


def run_media(be, reqs, k=4, split=None):
    """Requests {sid: (tokens, media or None)} stepped together on the backend: a prefill (in two chunks at `split` when given), then k
    greedy decodes at each one's rope delta; {sid: (the prefill's last logits row, the decoded tokens)}. Releases every sid."""
    bs = be.layout.block_size
    nb = -(-(max(len(t) for t, _ in reqs.values()) + k) // bs)
    blocks = {sid: list(range(i * nb, (i + 1) * nb)) for i, sid in enumerate(reqs)}

    def cut(t, md, a, b):   # tokens a:b and their media, row indices from a (a chunk without image rows supplies none)
        if md is None:
            return t[a:b], None
        at, rows, pos, delta = md
        keep = [i for i, x in enumerate(at or ()) if a <= x < (b or len(t))]
        return t[a:b], (*(([at[i] - a for i in keep], rows[keep]) if keep else (None, None)), None if pos is None else pos[:, a:b], delta)
    parts = [(0, split), (split, None)] if split else [(0, None)]
    for a, b in parts:
        lg = be.step([Work(sid, ct, a, blocks[sid], int(b is None), media=cm) for sid, (t, md) in reqs.items() for ct, cm in [cut(t, md, a, b)]])
    out = {sid: (lg[i], [int(np.argmax(lg[i]))]) for i, sid in enumerate(reqs)}
    for j in range(k - 1):
        lg = be.step([Work(sid, [out[sid][1][-1]], len(t) + j, blocks[sid], 1, media=md and (None, None, None, md[3]))
                      for sid, (t, md) in reqs.items()])
        for i, sid in enumerate(reqs):
            out[sid][1].append(int(np.argmax(lg[i])))
    for sid in reqs:
        be.release(sid)
    return out


def media_only(be):
    if not be.media_image or be.layout.pos_dims != 3:
        pytest.skip("the runtime takes no image rows with t, h, w positions (gc.h 1.6)")


def test_image_rows_and_positions_change_tokens(make):
    """gc.h 1.6: supplied rows replace the placeholder's embedding and explicit positions its rope; other rows, the token embedding,
    default positions or another decode delta each change what follows, and a text request after them reads none of it."""
    be = make()
    media_only(be)
    text = gen(be, prompts(be, 1), max_num_seqs=1)
    t, md = image_req(be, 1)
    base = run_media(be, {1: (t, md)})[1]
    for other in [None, (md[0], image_req(be, 2)[1][1], md[2], md[3]), (md[0], md[1], None, md[3]), (*md[:3], md[3] + 1)]:
        got = run_media(be, {1: (t, other)})[1]
        assert not np.array_equal(got[0], base[0]) or got[1] != base[1], other
    assert gen(be, prompts(be, 1), max_num_seqs=1) == text


def test_an_image_batch_equals_each_request_alone(make):
    """A step of image and text requests gives each what it gets alone, and an image prefill split inside the image what it gets whole."""
    be = make()
    media_only(be)
    batch_only(be)
    reqs = {1: image_req(be, 1), 2: ([3, 9, 4, 5, 6, 8], None), 3: image_req(be, 3, 2, 4)}
    together = run_media(be, reqs)
    for sid, r in reqs.items():
        alone = run_media(be, {sid: r})[sid]
        assert np.array_equal(alone[0], together[sid][0]) and alone[1] == together[sid][1], sid
    for at in (4, 5):
        split = run_media(be, {1: reqs[1]}, split=at)[1]
        assert np.array_equal(split[0], together[1][0]) and split[1] == together[1][1], at


@pytest.mark.skipif(bool(REAL), reason="the mock's patch size; a pack's comes from its encode bucket's io.in")
def test_encode_media_is_per_item_and_refuses_a_bad_grid(make):
    """gc_encode_media: items encoded together give the rows each gives alone (t * h * w / merge^2 each); a grid off the merge is refused."""
    be = make()
    media_only(be)
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((16, 6)), rng.standard_normal((32, 6))
    ra, rb, both = be.encode_media([[1, 4, 4]], a), be.encode_media([[2, 2, 8]], b), be.encode_media([[1, 4, 4], [2, 2, 8]], np.vstack([a, b]))
    assert ra.shape == (4, be.layout.rows_dim * (1 + be.layout.deepstack)) and len(rb) == 8
    assert np.array_equal(both, np.vstack([ra, rb])) and not np.array_equal(ra, be.encode_media([[1, 4, 4]], a + 1)[:4])
    with pytest.raises(RuntimeError, match="multiples of merge"):
        be.encode_media([[1, 3, 4]], a[:12])


@pytest.mark.skipif(bool(REAL), reason="a 1.5 caller against the mock")
def test_a_1_5_caller_is_read_as_1_5(tmp_path, key, mocklib, monkeypatch):
    """A caller whose gc_work is 1.5's size gets 1.5 behaviour from a 1.6 runtime: the 1.6 fields past its size are never read (a rope
    delta there changes nothing), while a 1.6 caller's delta does."""
    from goethe_engine.backends.gc import abi as GA
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    req = {1: ([3, 9, 4, 5, 6, 8], (None, None, None, 0))}
    moved = {1: (req[1][0], (None, None, None, 5))}
    for size, same in ((GA._WORK_SZ, False), (GA.Work.n_rows.offset, True)):
        monkeypatch.setattr(GA, "_WORK_SZ", size)
        be = GcBackend(pack, w, sku="mock", trusted=(key.kid,))
        try:
            a, b = run_media(be, moved)[1], run_media(be, req)[1]
        finally:
            be.close()
        assert (np.array_equal(a[0], b[0]) and a[1] == b[1]) == same, size


@pytest.mark.skipif(bool(REAL), reason="mock ABI 1.3 device bitmask parity")
def test_device_bitmask_grammar_matches_cpu_mask(tmp_path, key, mocklib, mocklib12):
    import numpy as np
    import torch

    class BitmaskMatcher:
        def __init__(self, allowed, vocab):
            self.allowed, self.vocab, self.step_n = allowed, vocab, 0

        def _set(self):
            return self.allowed[self.step_n % len(self.allowed)]

        def mask(self):
            m = torch.zeros(self.vocab, dtype=torch.bool)
            for t in self._set():
                m[t] = True
            return m

        def bitmask(self):
            words = np.zeros((self.vocab + 31) // 32, dtype=np.uint32)
            for t in self._set():
                words[t >> 5] |= np.uint32(1 << (t & 31))
            return words

        def accept(self, tok):
            ok = tok in self._set()
            self.step_n += 1
            return ok

        def done(self):
            return False

    class BitmaskCompiler:
        def __init__(self, vocab):
            self.vocab = vocab

        def compile(self, kind, spec):
            return type("C", (), {"new_matcher": lambda _: BitmaskMatcher(spec, self.vocab)})()

    d12, d13 = tmp_path / "b12", tmp_path / "b13"
    d12.mkdir()
    d13.mkdir()
    p12, w12, _ = toy_pack(str(d12), key, mocklib12)
    p13, w13, _ = toy_pack(str(d13), key, mocklib)
    be12 = GcBackend(p12, w12, sku="mock", trusted=(key.kid,))
    be13 = GcBackend(p13, w13, sku="mock", trusted=(key.kid,))
    try:
        spec = ((2, 5, 11, 31, 32, 52), (0, 1, 7, 33, 51), (10, 20, 30, 40, 50))
        ps = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
        for sp in (
            SamplingParams(temperature=0.0, max_tokens=10, grammar=("custom", spec)),
            SamplingParams(temperature=0.8, top_p=0.9, top_k=4, seed=13, max_tokens=10, grammar=("custom", spec)),
        ):
            e12 = Engine(be12, Config(max_num_seqs=4, max_model_len=100), grammar=BitmaskCompiler(be12.vocab_size))
            e13 = Engine(be13, Config(max_num_seqs=4, max_model_len=100), grammar=BitmaskCompiler(be13.vocab_size))
            assert e13.generate([(p, sp) for p in ps]) == e12.generate([(p, sp) for p in ps])
            e12.check()
            e13.check()
        # Empty allowed set fails closed (-1 -> error)
        e13 = Engine(be13, Config(max_num_seqs=2, max_model_len=100), grammar=BitmaskCompiler(be13.vocab_size))
        e13.add_request("empty", [1, 2], SamplingParams(temperature=0.0, max_tokens=3, grammar=("custom", ((),))))
        outs = e13.step()
        assert len(outs) == 1 and outs[0].finish_reason == "error"
        e13.check()
    finally:
        be12.close()
        be13.close()


@pytest.mark.skipif(bool(REAL), reason="mock ABI 1.3 async overlap")
def test_async_overlap_matches_sync_and_catches_broken_prev_token(make, monkeypatch):
    be = make()
    assert be.async_step
    ps = prompts(be, 6)
    # 1. Greedy & sampled parity: async vs sync
    for sp in (SamplingParams(max_tokens=14), SamplingParams(temperature=0.7, top_p=0.9, seed=17, max_tokens=14)):
        be.async_step = False
        sync_out = gen(be, ps, params=sp, max_num_seqs=6)
        be.async_step = True
        async_out = gen(be, ps, params=sp, max_num_seqs=6)
        assert async_out == sync_out
    # 2. Early EOS mid-batch (one sequence stops early while others continue)
    first_toks = gen(be, ps[:3], 10, max_num_seqs=3)
    eos = (first_toks[0][2],)
    be.async_step = False
    e_sync = Engine(be, Config(max_num_seqs=3, max_model_len=100), eos_ids=eos)
    ref_eos = e_sync.generate([(p, SamplingParams(max_tokens=10)) for p in ps[:3]])
    be.async_step = True
    e_async = Engine(be, Config(max_num_seqs=3, max_model_len=100), eos_ids=eos)
    got_eos = e_async.generate([(p, SamplingParams(max_tokens=10)) for p in ps[:3]])
    e_async.check()
    assert got_eos == ref_eos
    # 3. Mid-flight abort: 0 extra tokens emitted after abort, clean KV check
    eng = Engine(be, Config(max_num_seqs=2, max_model_len=100, prefix_cache=False))
    eng.add_request("a", ps[0], SamplingParams(max_tokens=12))
    eng.add_request("b", ps[1], SamplingParams(max_tokens=12))
    o0 = eng.step()
    assert eng._inflight is not None and len(o0) == 2
    eng.abort("a")
    o1 = eng.step()
    by_rid = {o.rid: o for o in o1}
    assert by_rid["a"].finish_reason == "abort" and by_rid["a"].token_ids == []
    while eng.has_work():
        eng.step()
        eng.check()
    # 4. Break GC_W_PREV_TOKEN and confirm the test catches it
    be.async_step = False
    ref_solo = gen(be, [ps[0]], 10, max_num_seqs=1)
    be.async_step = True
    monkeypatch.setenv("GCK_MOCK_BREAK_PREV_TOKEN", "1")
    broken = gen(be, [ps[0]], 10, max_num_seqs=1)
    assert broken != ref_solo


@pytest.mark.skipif(bool(REAL), reason="mock ABI 1.3 flat CSR and graph buckets")
def test_flat_csr_and_graph_buckets_batch_invariance(make):
    be = make()
    assert be.flat_batch and be.graph_buckets == (1, 2, 4, 8)
    ps = prompts(be, 5)
    be.flat_batch = False
    ref = gen(be, ps, 12, max_num_seqs=5, max_num_batched_tokens=11)
    be.flat_batch = True
    got = gen(be, ps, 12, max_num_seqs=5, max_num_batched_tokens=11)
    assert got == ref
    # Tree verify under flat CSR vs gc_work**
    blocks = list(range(8))
    be.step([Work(10, [3, 9, 4, 1], 0, blocks, 0)])
    t_flat = be.step([Work(10, [7, 11, 13], 4, blocks, 3, parents=[-1, 0, 0])]).copy()
    be.release(10)
    be.flat_batch = False
    be.step([Work(11, [3, 9, 4, 1], 0, blocks, 0)])
    t_work = be.step([Work(11, [7, 11, 13], 4, blocks, 3, parents=[-1, 0, 0])]).copy()
    be.release(11)
    be.flat_batch = True
    assert (t_flat == t_work).all()
    # Warm graph buckets via Engine.warm() and check pad_cols invariance + bounds error
    eng = Engine(be, Config(max_num_seqs=4, max_model_len=100))
    eng.warm()
    eng.check()
    r1 = be.step([Work(20, [1, 2, 3], 0, [0], 1, greedy=True)], pad_cols=1)
    be.release(20)
    r8 = be.step([Work(21, [1, 2, 3], 0, [0], 1, greedy=True)], pad_cols=8)
    be.release(21)
    assert r1 == r8
    with pytest.raises(RuntimeError, match="gc call failed"):
        be.step([Work(22, [1], 0, [0], 1, greedy=True)], pad_cols=99999)


def test_unsatisfiable_numerics_request_names_the_missing_capability(tmp_path, key, mocklib):
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    with pytest.raises(Exception, match="kv=fp8.*the pack has"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,), kv="fp8")
    with pytest.raises(Exception, match="numerics=reference"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,), numerics="reference", B=8)


@pytest.mark.skipif(bool(REAL), reason="the mock's flag")
def test_bounded_state_pack_shares_no_prefix_by_block(make, tmp_path, key, mocklib, monkeypatch):
    be = make()
    assert not be.bounded and be.prefix_cache
    monkeypatch.setenv("GCK_MOCK_BOUNDED", "1")
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)   # a handle of its own: the flag is read at open
    b = GcBackend(pack, w, sku="mock", trusted=(key.kid,))
    try:
        assert b.paged and b.bounded and b.state_pages == 0 and not b.prefix_cache   # the mock opens no snapshot slots
        assert b.L.gc_state_save(b.h, 1, 0) == 0 and b.L.gc_state_restore(b.h, 0, 1) == 0
        monkeypatch.delenv("GCK_MOCK_BOUNDED")
        assert be.L.gc_state_save(b.h, 1, 0) != 0   # without the flag a library refuses
    finally:
        b.close()


@pytest.mark.skipif(bool(REAL), reason="mock ABI 1.3 robustness: NaN fail-closed, state_restore+spec, preempt drain")
def test_robustness_nan_state_restore_and_preempt_async_drain(make, monkeypatch):
    be = make()
    # 1. NaN verify fails closed (error finish, clean KV accounting)
    monkeypatch.setenv("GCK_MOCK_FORCE_NAN", "1")
    eng = Engine(be, Config(max_num_seqs=2, max_model_len=100))
    eng.add_request("nan_greedy", [1, 2, 3], SamplingParams(temperature=0.0, max_tokens=4))
    outs = eng.step()
    assert len(outs) == 1 and outs[0].finish_reason == "error"
    eng.check()
    monkeypatch.delenv("GCK_MOCK_FORCE_NAN")

    # 2. Preempt/release while async step is in flight drains cleanly without leaking KV blocks or slots
    eng_p = Engine(be, Config(max_num_seqs=2, max_model_len=100, prefix_cache=False))
    eng_p.add_request("r1", [1, 2, 3], SamplingParams(max_tokens=8))
    eng_p.add_request("r2", [4, 5, 6], SamplingParams(max_tokens=8))
    eng_p.step()
    assert eng_p._inflight is not None
    # Simulate external drop/preempt of r2 while r1+r2 are in flight
    s2 = eng_p.live["r2"][0]
    eng_p.sched.running.remove(s2)
    eng_p.kv.release(s2)
    eng_p.backend.release(s2.sid)
    eng_p.live.pop("r2", None)
    while eng_p.has_work():
        eng_p.step()
        eng_p.check()

    # 3. state_save / state_restore followed by single-work fast path step succeeds cleanly
    if be.state_pages > 0:
        be.step([Work(501, [1, 2, 3], 0, [0], 1, greedy=True)])
        be.save_state(501, 0)
        be.restore_state(0, 502)
        out_r = be.step([Work(502, [4], 3, [0], 1, greedy=True)])
        assert len(out_r) == 1 and len(out_r[0]) == 1 and out_r[0][0] >= 0
        be.release(501)
        be.release(502)


@pytest.mark.skipif(bool(REAL), reason="mock unified multi-variant + multi-numerics branching")
def test_unified_pack_numerics_branching_ar_and_spec(tmp_path, key, mocklib):
    import copy
    import os
    from goethe_engine.pack import select as PS, verify as PV

    def add_tiers(m):
        m["contracts"] = ["K1", "K1_fast"]
        base_v = m["buckets"][0]
        draft_b = m["buckets"][1]
        base_v["act"] = "a16"
        base_v["step_us"] = 5240.0
        # AR buckets for K1 (batch_invariant, a16) and K1_fast (tolerance, a8)
        b_k1_1 = copy.deepcopy(base_v)
        b_k1_1.update(id="target.mock.K1.1.256", ncol=1, batch=False, io=None, step_us=5240.0)
        b_k1_2 = copy.deepcopy(base_v)
        b_k1_2.update(id="target.mock.K1.2.256", ncol=2, batch=True, io=None, step_us=6280.0)
        b_fast_1 = copy.deepcopy(b_k1_1)
        b_fast_1.update(id="target.mock.K1_fast.1.256", contract="K1_fast", determinism="tolerance", act="a8", step_us=4080.0)
        b_fast_2 = copy.deepcopy(b_k1_2)
        b_fast_2.update(id="target.mock.K1_fast.2.256", contract="K1_fast", determinism="tolerance", act="a8", step_us=5000.0)
        b_fast_v = copy.deepcopy(base_v)
        b_fast_v.update(id="target.mock.K1_fast.4v.256", contract="K1_fast", determinism="tolerance", act="a8", step_us=7870.0)
        m["buckets"].extend([b_k1_1, b_k1_2, b_fast_1, b_fast_2, b_fast_v])
        m["spec"].append(dict(name="fast_ar", target=b_fast_v["id"], drafter=draft_b["id"], policy=dict(kind="ar", K="3")))

    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True, alt=True, mutate=add_tiers)
    aw = os.path.join(str(tmp_path), "alt.gguf")
    # a pair's pick follows pack check's measured cells, else the manifest order (here K1 first: a greedy request drafts on it at tolerance)
    for num, want_c, want_sp in (("invariant", "K1", "K1"), ("tolerance", "K1_fast", "K1")):
        be_ar = GcBackend(pack, w, B=1, sku="mock", numerics=num, trusted=(key.kid,))
        be_sp = GcBackend(pack, w, B=1, sku="mock", numerics=num, drafter_weights=dw, trusted=(key.kid,))
        try:
            assert be_ar.bucket["contract"] == want_c, f"AR {num}: {be_ar.bucket['contract']} != {want_c}"
            assert be_sp.spec and be_sp.bucket["contract"] == want_sp, f"Spec {num}: {be_sp.bucket['contract']} != {want_sp}"
        finally:
            be_ar.close()
            be_sp.close()
    be_alt = GcBackend(pack, aw, B=2, sku="mock", trusted=(key.kid,))
    try:
        assert be_alt.bucket["variant"] == "alt"
    finally:
        be_alt.close()
    # Direct spec_pairs unit check: invariant filters out tolerance; tolerance accepts both, in manifest order
    st = PV.stage(pack, trusted=(key.kid,))
    try:
        m_v = PS.for_variant(st.manifest, "q4", "d")
        inv_pairs = PS.spec_pairs(m_v, sku="mock", want=PS.wanted("invariant", single=True))
        tol_pairs = PS.spec_pairs(m_v, sku="mock", want=PS.wanted("tolerance", single=True))
        assert [t["contract"] for t, *_ in inv_pairs] == ["K1"]
        assert [t["contract"] for t, *_ in tol_pairs] == ["K1", "K1_fast"]
    finally:
        st.close()
