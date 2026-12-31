import pytest

from conftest import FakeBackend, FakeTokens, alone, make, run, toks
from goethe_engine import Config, Engine, SamplingParams as P


def prompt(n, base=1):
    return [(base + i) % 50 + 1 for i in range(n)]


def test_token_budget_and_chunked_prefill_mixed_with_decode():
    eng, be = make(blocks=64, bs=4, max_num_batched_tokens=8)
    eng.add_request("a", prompt(5), P(max_tokens=6))
    outs = eng.step()
    eng.add_request("b", prompt(20, 7), P(max_tokens=3))
    outs += run(eng)
    assert all(sum(len(w.tokens) for w in st) <= 8 for st in be.steps)
    assert any(len({w.sid for w in st}) == 2 and any(len(w.tokens) > 1 for w in st) for st in be.steps)
    assert toks(outs)[("b", 0)] == alone(prompt(20, 7), P(max_tokens=3))[("r", 0)]
    assert toks(outs)[("a", 0)] == alone(prompt(5), P(max_tokens=6))[("r", 0)]


def test_waiting_prompts_prefill_together_in_one_step():
    """B waiting prompts that fit the lanes and the token budget prefill as one step of B items (every first token after
    one step), each sequence's tokens and KV rows as it alone."""
    ps = [prompt(5 + 3 * i, 7 * i) for i in range(8)]
    eng, be = make(blocks=64, bs=4, prefix_cache=False)
    for i, p in enumerate(ps):
        eng.add_request(i, p, P(max_tokens=4))
    first = eng.step()
    assert [len(w.tokens) for w in be.steps[0]] == [len(p) for p in ps] and sorted(o.rid for o in first if o.token_ids) == list(range(8))
    bs, outs = be.geometry.block_size, toks(first + run(eng))
    rows = lambda b, sid, n: [b.kv[b.blk[sid][j // bs] * bs + j % bs] for j in range(n)]
    for i, p in enumerate(ps):
        ref = FakeBackend(64, 4)
        assert outs[(i, 0)] == alone(p, P(max_tokens=4), backend=ref)[("r", 0)]
        assert rows(be, i + 1, len(p)) == rows(ref, 1, len(p))


def test_prompt_chunk_wants_logits_only_at_the_end():
    eng, be = make(max_num_batched_tokens=4)
    eng.add_request("a", prompt(10), P(max_tokens=2))
    run(eng)
    ws = [w for st in be.steps for w in st]
    assert [w.want for w in ws] == [0, 0, 1, 1] and [len(w.tokens) for w in ws] == [4, 4, 2, 1]


def test_single_row_prefill_and_decode_want_tokens_only_at_the_anchor():
    p = prompt(3)
    stop = alone(p, P(max_tokens=2))[("r", 0)][-1]
    be = FakeTokens()
    eng = Engine(be, Config(max_num_batched_tokens=1), eos_ids=(stop,))
    eng.add_request("a", p, P(max_tokens=3, seed=7))
    out = run(eng)
    ws = [w for st in be.steps for w in st]
    assert [(w.pos, w.want, w.seed, w.step_idx) for w in ws] == [(0, 0, 7, 0), (1, 0, 7, 0), (2, 1, 7, 0), (3, 1, 7, 1)]
    assert out[-1].finish_reason == "stop" and out[-1].token_ids == [stop]


def test_prefix_cache_hit_at_block_boundary_and_stats():
    eng, _ = make(blocks=64, bs=4)
    eng.add_request("a", prompt(9), P(max_tokens=2))
    run(eng)
    eng.add_request("b", prompt(8) + [52], P(max_tokens=2))
    o = {x.rid: x for x in run(eng) if x.finished}
    assert o["b"].stats["cached_tokens"] == 8 and o["b"].stats["computed_prefill_tokens"] == 1
    eng.add_request("c", prompt(8), P(max_tokens=2))  # exactly 2 blocks: the last one is recomputed
    o = {x.rid: x for x in run(eng) if x.finished}
    assert o["c"].stats["cached_tokens"] == 4


def test_stop_rules_finish_inside_the_step():
    t = alone(prompt(6), P(max_tokens=8))[("r", 0)]
    eng, _ = make(blocks=64, bs=4)
    eng.eos = {t[2]}
    eng.add_request("a", prompt(6), P(max_tokens=8))
    eng.add_request("b", prompt(6), P(max_tokens=8, stop_sequences=((t[1], t[2]),)))
    eng.add_request("c", prompt(6), P(max_tokens=8, stop_token_ids=(t[0],)))
    eng.add_request("d", prompt(6), P(max_tokens=8, ignore_eos=True))
    eng.add_request("e", prompt(6), P(max_tokens=8, ignore_eos=True, min_tokens=4, stop_sequences=((t[0], t[1]),)))   # not before 4 tokens
    out = {x.rid: x for x in run(eng) if x.finished}
    assert out["a"].finish_reason == "stop" and out["a"].stats["completion_tokens"] == 3
    assert out["b"].stats["completion_tokens"] == 3 and out["c"].stats["completion_tokens"] == 1
    assert out["d"].finish_reason == "length" and out["d"].stats["completion_tokens"] == 8
    assert out["e"].stats["completion_tokens"] >= 4


def test_preemption_resume_gives_identical_tokens_and_no_leak():
    reqs = [(prompt(11, i), P(max_tokens=10)) for i in range(6)]
    eng, be = make(blocks=12, bs=2, max_num_batched_tokens=16)
    for i, (p, sp) in enumerate(reqs):
        eng.add_request(i, p, sp)
    outs = run(eng)
    assert eng.metrics()["preemptions"] > 0
    got = toks(outs)
    for i, (p, sp) in enumerate(reqs):
        assert got[(i, 0)] == alone(p, sp)[("r", 0)], i
    assert len(eng.kv.pool.free) + eng.metrics()["kv_tree_blocks"] == 12
    assert any(o.stats["preemptions"] for o in outs if o.finished)
    assert len(be.released) == 6 + eng.metrics()["preemptions"]


def test_preemption_victim_is_lowest_priority_youngest():
    eng, _ = make(blocks=10, bs=2, max_num_batched_tokens=64)
    eng.add_request("old", prompt(8), P(max_tokens=12))
    eng.add_request("young", prompt(8, 9), P(max_tokens=12))
    eng.add_request("vip", prompt(8, 20), P(max_tokens=12, priority=-1))
    first = None
    for _ in range(200):
        if not eng.has_work():
            break
        for o in eng.step():
            if o.finished and first is None:
                first = o.rid
        eng.check()
    assert first == "vip"


def test_new_priority_applies_after_admission_and_before_block_pressure():
    eng, be = make(blocks=5, bs=2, prefix_cache=False)
    eng.add_request("old", prompt(3), P(max_tokens=4))
    eng.step()
    eng.add_request("vip", prompt(3, 10), P(max_tokens=4, priority=-1))
    assert [o.rid for o in eng.step()] == ["old", "vip"]
    assert [o.rid for o in eng.step()] == ["vip", "old"]
    assert [o.rid for o in eng.step()] == ["vip"]
    assert be.released == [1]
    eng.check()
    assert [o.rid for o in run(eng) if o.finished] == ["vip", "old"]


def test_forks_join_by_priority_on_the_next_step():
    eng, be = make()
    eng.add_request("forks", prompt(3), P(temperature=1.0, seed=3, max_tokens=2, n=2, priority=-1))
    eng.add_request("other", prompt(3, 10), P(max_tokens=2))
    eng.step()
    assert [w.sid for w in be.steps[0]] == [1, 2]
    assert [(o.rid, o.index) for o in eng.step()] == [("forks", 0), ("forks", 1), ("other", 0)]
    eng.check()


@pytest.mark.parametrize("plen", [3, 20])   # the prompt in one step; in three chunks
def test_pending_forks_hold_their_seats(plen):
    """An n>1 request takes n seats from its admission, not from its forks: nothing admitted while its prompt prefills passes max_num_seqs."""
    eng, be = make(blocks=64, bs=4, max_num_seqs=4, max_num_batched_tokens=8)
    p = P(temperature=1.0, seed=3, max_tokens=4, n=4)
    eng.add_request("forks", prompt(plen), p)
    for i in range(3):
        eng.add_request(i, prompt(2, 10 + i), P(max_tokens=4))
    outs = []
    while eng.has_work():
        outs += eng.step()
        assert len(eng.sched.running) <= 4
        eng.check()
    got, ref = toks(outs), alone(prompt(plen), p)
    assert [got[("forks", i)] for i in range(4)] == [ref[("r", i)] for i in range(4)]
    assert all(got[(i, 0)] == alone(prompt(2, 10 + i), P(max_tokens=4))[("r", 0)] for i in range(3))


def test_a_preempted_fork_takes_one_seat_back():
    eng, be = make(blocks=64, bs=4, max_num_seqs=3)
    eng.add_request("a", prompt(6), P(temperature=1.0, seed=3, max_tokens=6, n=3))
    eng.step()
    assert len(eng.sched.running) == 3
    eng.sched._preempt(eng.sched.running[-1])
    eng.step()
    assert len(eng.sched.running) == 3 and not eng.sched.waiting
    run(eng)
    eng.check()


def test_abort_mid_prefill_waiting_and_unknown_frees_everything():
    eng, be = make(blocks=32, bs=4, max_num_batched_tokens=4)
    eng.add_request("a", prompt(30), P(max_tokens=4))
    eng.add_request("w", prompt(30, 3), P(max_tokens=4))
    eng.step()
    assert eng.sched.running
    eng.abort("a")
    eng.abort("w")
    eng.abort("nope")
    outs = eng.step()
    assert {o.rid for o in outs} == {"a", "w"} and all(o.finish_reason == "abort" for o in outs)
    assert not eng.has_work() and len(be.released) >= 1
    eng.check()
    eng.abort("a")
    eng.step()
    assert len(eng.kv.pool.free) + eng.metrics()["kv_tree_blocks"] == 32


def test_lpm_prefers_cached_prompts_and_defers_in_batch_twins():
    shared = prompt(40)
    eng, be = make(blocks=64, bs=4, max_num_seqs=1, max_num_batched_tokens=8)
    eng.add_request("seed", shared + [51], P(max_tokens=2))
    run(eng)
    eng.add_request("cold", prompt(40, 30), P(max_tokens=2))
    eng.add_request("warm", shared + [52], P(max_tokens=2))
    eng.step()
    assert [w.sid for w in be.steps[-1]] == [3]  # warm arrived second but matches 40 cached tokens
    eng2, be2 = make(blocks=64, bs=4, max_num_seqs=4, max_num_batched_tokens=256)
    eng2.add_request("t1", shared + [1], P(max_tokens=2))
    eng2.add_request("t2", shared + [2], P(max_tokens=2))
    eng2.step()
    assert {w.sid for w in be2.steps[-1]} == {1}  # the twin waits one step and then hits the cache
    outs = run(eng2)
    assert [o.stats["cached_tokens"] for o in outs if o.finished and o.rid == "t2"] == [40]


def test_validation_and_backend_failure():
    eng, be = make(blocks=8, bs=4)
    for bad in ([], [99], list(range(1, 10))):
        with pytest.raises(ValueError):
            eng.add_request("x", bad, P(max_tokens=100))
    eng.add_request("a", prompt(4), P(max_tokens=2))
    with pytest.raises(ValueError):
        eng.add_request("a", prompt(4))
    be.fail = True
    outs = eng.step()
    assert outs[0].finish_reason == "error" and "boom" in outs[0].error
    be.fail = False
    eng.add_request("b", prompt(4), P(max_tokens=2))
    assert toks(run(eng))[("b", 0)] == alone(prompt(4), P(max_tokens=2))[("r", 0)]
    eng.check()


def test_fp8_is_opt_in():
    with pytest.raises(ValueError):
        Engine(FakeBackend(), Config(kv_dtype="fp8"))


def test_parallel_sampling_forks_with_cow():
    eng, be = make(blocks=64, bs=4, max_num_seqs=8)
    p = P(temperature=1.0, seed=3, max_tokens=6, n=3)
    eng.add_request("a", prompt(6), p)
    got = toks(run(eng))
    assert len({tuple(v) for v in got.values()}) > 1 and set(got) == {("a", 0), ("a", 1), ("a", 2)}
    ref = alone(prompt(6), p)
    assert got == {("a", i): ref[("r", i)] for i in range(3)}
    assert len(eng.kv.pool.free) + eng.metrics()["kv_tree_blocks"] == 64


def test_prompt_logprobs_score_every_prompt_token_and_allowed_ids_bound_the_sample():
    """prompt_logprobs: each prompt token after the first scored as that prefix alone would sample it (raw logits), whatever the chunking,
    never served from the prefix cache; allowed_token_ids: every sampled token is one of them."""
    p = prompt(9)

    def scored(budget, cache=True):
        eng, _ = make(blocks=64, bs=4, max_num_batched_tokens=budget, prefix_cache=cache)
        eng.add_request("w", p, P(max_tokens=1))   # caches the prompt's blocks
        run(eng)
        eng.add_request("a", p, P(max_tokens=2, prompt_logprobs=2))
        return next(o.prompt_logprobs for o in run(eng) if o.prompt_logprobs)
    want = [None]
    for k in range(1, len(p)):
        eng, _ = make(blocks=64, bs=4)
        eng.add_request("r", p[:k], P(max_tokens=1, logprobs=2, logit_bias=((p[k], 100.0),)))
        want.append(next(o.logprobs[0] for o in run(eng) if o.logprobs))
    assert all(scored(b) == want for b in (2048, 3, 1)) and scored(2048, False) == want
    from goethe_engine import scheduler
    eng, be = make(blocks=64, bs=4)
    widest, step = [], be.step
    be.step = lambda work, *a, **k: (widest.append(max(len(w.tokens) for w in work)), step(work, *a, **k))[1]
    old, scheduler.PLP_BYTES = scheduler.PLP_BYTES, 4 * be.vocab_size * 3   # 3 rows of host logits per step at most
    try:
        eng.add_request("a", p, P(max_tokens=2, prompt_logprobs=2))
        assert next(o.prompt_logprobs for o in run(eng) if o.prompt_logprobs) == want and max(widest) == 3, widest
    finally:
        scheduler.PLP_BYTES = old
    eng, _ = make(blocks=64, bs=4)
    for i in range(8):
        eng.add_request(i, prompt(5, i), P(max_tokens=6, temperature=1.0, seed=i, allowed_token_ids=(3, 17, 30)))
    assert {t for o in run(eng) for t in o.token_ids} <= {3, 17, 30}


def test_a_gated_grammar_starts_after_its_closing_token():
    """grammar_after: tokens up to and including the closing one are sampled free, the grammar constrains every one after it; without
    the gate it constrains from the first."""
    import numpy as np
    from conftest import V

    class Only5:
        def mask(self):
            return np.arange(V) == 5

        def accept(self, t):
            return t == 5

        def done(self):
            return False

    grammar = type("G", (), {"compile": lambda self, kind, spec: type("C", (), {"new_matcher": lambda _: Only5()})()})()
    free = alone(prompt(6), P(max_tokens=6))[("r", 0)]
    gate = next(t for t in free[1:] if t != 5)
    k = free.index(gate) + 1
    for after, want in ((gate, free[:k] + [5] * (6 - k)), (None, [5] * 6)):
        eng, _ = make(blocks=64, bs=4)
        eng.grammar = grammar
        eng.add_request("a", prompt(6), P(max_tokens=6, grammar=("x", ""), grammar_after=after))
        assert toks(run(eng))[("a", 0)] == want, after


def test_max_num_seqs_defaults_to_the_backends_lanes():
    """Unset, max_num_seqs is what the backend serves (no engine cap): 100 lanes run 100 requests in one step."""
    be = FakeBackend(num_blocks=256)
    be.max_seqs = 100
    e = Engine(be, Config())
    for i in range(100):
        e.add_request(i, [1 + i % 7, 2], P(max_tokens=2))
    e.step()
    assert e.cfg.max_num_seqs == 100 and len(be.steps[0]) == 100


def test_long_prefill_token_threshold_shares_step_with_short_prompts():
    """long_prefill_token_threshold caps a long prompt's prefill chunk on both admission and running steps so short prompts
    behind it or arriving mid-prefill finish prefill immediately; None keeps uncapped chunking up to max_num_batched_tokens."""
    long_p, short1, short2 = prompt(64, 1), prompt(4, 20), prompt(4, 30)
    eng, be = make(blocks=64, bs=4, max_num_batched_tokens=32, long_prefill_token_threshold=8, prefix_cache=False)
    eng.add_request("long", long_p, P(max_tokens=3))
    eng.add_request("s1", short1, P(max_tokens=3))
    step1 = eng.step()
    assert [len(w.tokens) for w in be.steps[0]] == [8, 4] and any(o.rid == "s1" and o.token_ids for o in step1)
    eng.add_request("s2", short2, P(max_tokens=3))
    step2 = eng.step()
    assert [len(w.tokens) for w in be.steps[1]] == [8, 1, 4] and any(o.rid == "s2" and o.token_ids for o in step2)
    outs = toks(step1 + step2 + run(eng))
    assert outs[("long", 0)] == alone(long_p, P(max_tokens=3))[("r", 0)]
    assert outs[("s1", 0)] == alone(short1, P(max_tokens=3))[("r", 0)]
    assert outs[("s2", 0)] == alone(short2, P(max_tokens=3))[("r", 0)]
    # None default: the long prompt takes the full budget on step 1 and leaves no room for s1
    eng0, be0 = make(blocks=64, bs=4, max_num_batched_tokens=32, prefix_cache=False)
    eng0.add_request("long", long_p, P(max_tokens=2))
    eng0.add_request("s1", short1, P(max_tokens=2))
    assert not eng0.step() and [len(w.tokens) for w in be0.steps[0]] == [32]


@pytest.mark.parametrize("bad", (0, -1, 33, True, False, 1.5, "8"))
def test_long_prefill_token_threshold_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        Config(max_num_batched_tokens=32, long_prefill_token_threshold=bad)
    cfg = Config(max_num_batched_tokens=32)
    cfg.long_prefill_token_threshold = bad
    with pytest.raises(ValueError):
        Engine(FakeBackend(), cfg)


def test_concurrent_adds_and_forks_get_unique_sids():
    """serve's handler threads call add_request while the loop thread forks n>1 children: every sequence gets its own sid (one state slot)."""
    import sys
    import threading
    from goethe_engine import scheduler
    eng, _ = make(blocks=4096, bs=4, max_num_seqs=64)
    seen, init = [], scheduler.Sequence.__init__

    def record(self, sid, *a):
        seen.append(sid)
        init(self, sid, *a)

    adding, old = True, sys.getswitchinterval()

    def loop():
        while adding or eng.has_work():
            eng.step()

    scheduler.Sequence.__init__, _ = record, sys.setswitchinterval(1e-6)
    try:
        lt = threading.Thread(target=loop)
        ts = [threading.Thread(target=lambda i=i: [eng.add_request(f"{i}-{j}", prompt(4), P(max_tokens=2, n=2, temperature=1))
                                                   for j in range(300)]) for i in range(8)]
        for t in [lt, *ts]:
            t.start()
        for t in ts:
            t.join()
        adding = False
        lt.join()
    finally:
        scheduler.Sequence.__init__ = init
        sys.setswitchinterval(old)
    assert len(seen) == 4800 and len(set(seen)) == len(seen) and not eng.live
