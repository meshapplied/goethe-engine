"""A page pack (window ring, recurrent state: no paged KV) serves many sequences: pages are allocated like KV blocks, a
preempted sequence recomputes, the prefix cache is whole-page snapshots keyed by the exact tokens they followed."""
from dataclasses import replace

import pytest

from conftest import FakeBounded, FakePages, fake_greedy, run, toks
from goethe_engine import Config, Engine, SamplingParams as P


def prompt(n, base=1):
    return [(base + 3 * i) % 50 + 1 for i in range(n)]


def go(be, reqs, **cfg):
    e = Engine(be, Config(max_model_len=60, **cfg))
    for i, (p, sp) in enumerate(reqs):
        e.add_request(i, p, sp)
    out = run(e)
    return e, toks(out), {o.rid: o.stats for o in out if o.finished}


def test_many_sequences_equal_alone_and_chunk_edges_do_not_matter():
    ps = [prompt(n, b) for n, b in ((1, 1), (5, 2), (17, 3), (30, 4), (9, 5), (2, 6))]
    reqs = [(p, P(max_tokens=11)) for p in ps]
    for cfg in (dict(max_num_seqs=4), dict(max_num_seqs=4, max_num_batched_tokens=7), dict(max_num_seqs=2, prefix_cache=False)):
        _, got, _ = go(FakePages(), reqs, **cfg)
        for i, p in enumerate(ps):
            assert got[(i, 0)] == fake_greedy(p, 11), cfg


def test_short_pool_queues_and_a_forced_preemption_recomputes():
    ps = [prompt(n, b) for n, b in ((12, 1), (20, 2), (7, 3), (15, 4), (25, 5))]
    reqs = [(p, P(max_tokens=14)) for p in ps]
    # a page holds a sequence's whole reservation: a pool shorter than the batch queues the rest, it never preempts
    e, got, _ = go(FakePages(seqs=5, pages=2), reqs, max_num_seqs=5, prefix_cache=False)
    assert e.metrics()["preemptions"] == 0 and all(got[(i, 0)] == fake_greedy(p, 14) for i, p in enumerate(ps))
    for cache in (False, True):
        be = FakePages(seqs=5, pages=3)
        e = Engine(be, Config(max_model_len=60, max_num_seqs=5, prefix_cache=cache))
        for i, (p, sp) in enumerate(reqs):
            e.add_request(i, p, sp)
        out = []
        for k in range(1000):
            if not e.has_work():
                break
            out += e.step()
            e.check()
            if k % 4 == 3 and e.sched.running:
                v = e.sched.running[-1]
                e.sched._preempt(v)
                be.release(v.sid)
        got = toks(out)
        assert e.metrics()["preemptions"] > 2 and all(got[(i, 0)] == fake_greedy(p, 14) for i, p in enumerate(ps))


def test_snapshot_hit_is_exact_and_saves_the_prefix():
    base = prompt(26)
    e = Engine(FakePages(seqs=2, spare=3), Config(max_model_len=60, max_num_seqs=2))
    e.add_request("cold", base, P(max_tokens=6))
    run(e)
    for rid, p, want in (("same", base, 25), ("ext", base + [9, 8, 7], 25), ("fork", base[:10] + [1, 1, 1], 0)):
        e.add_request(rid, p, P(max_tokens=6))
        out = run(e)
        assert [o for o in out if o.finished][0].stats["cached_tokens"] == want, rid
        assert toks(out)[(rid, 0)] == fake_greedy(p, 6)


def test_snapshot_runs_equal_cold_runs_token_for_token():
    base = prompt(26)
    reqs = [(base + [i + 1] * (i % 3), P(max_tokens=9)) for i in range(7)] + [(base, P(max_tokens=9))] * 2
    _, warm, st = go(FakePages(seqs=3, spare=2), reqs, max_num_seqs=3, max_num_batched_tokens=9)
    assert sum(s["cached_tokens"] for s in st.values()) > 0
    for i, (p, _) in enumerate(reqs):
        assert warm[(i, 0)] == fake_greedy(p, 9)


def test_next_turn_resumes_from_the_end_of_the_last_turn():
    be = FakePages(seqs=2, spare=2, max_len=120)
    e = Engine(be, Config(max_model_len=100, max_num_seqs=2))
    p1 = prompt(20)
    e.add_request("a", p1, P(max_tokens=8))
    a = toks(run(e))[("a", 0)]
    p2 = p1 + a + [4, 5]
    e.add_request("b", p2, P(max_tokens=8))
    out = run(e)
    st = [o for o in out if o.finished][0].stats
    assert st["cached_tokens"] == len(p1) + len(a) - 1 and toks(out)[("b", 0)] == fake_greedy(p2, 8)


@pytest.mark.parametrize("bounded", [False, True])
def test_a_batch_of_next_turns_each_resumes_from_its_own_snapshot(bounded):
    """B conversations end their first turns in snapshots; their next turns arrive together and run as one batch, each resuming from
    its own snapshot (a hit at its position) and continuing as it alone without the cache: a page pack, and a bounded paged pack."""
    from conftest import FakeBounded
    B = 3
    new = lambda: FakeBounded(96, 4, seqs=B, spare=4 * B) if bounded else FakePages(seqs=B, spare=4 * B, max_len=120)   # 2 snapshots a turn
    be = new()
    e = Engine(be, Config(max_model_len=100, max_num_seqs=B))
    t1 = [prompt(17 + i, i + 1) for i in range(B)]
    for i, p in enumerate(t1):
        e.add_request(("t1", i), p, P(max_tokens=6))
    out1 = toks(run(e))
    for i in range(B):   # other requests reuse the freed pages, so a turn resumes only through its snapshot
        e.add_request(("other", i), prompt(9, 20 + i), P(max_tokens=6))
    run(e)
    t2 = [p + out1[(("t1", i), 0)] + [4, 5] for i, p in enumerate(t1)]
    sizes, step = [], be.step
    be.step = lambda w: (sizes.append(len(w)), step(w))[1]
    for i, p in enumerate(t2):
        e.add_request(i, p, P(max_tokens=6))
    out = run(e)
    st = {o.rid: o.stats for o in out if o.finished}
    assert [toks(out)[(i, 0)] for i in range(B)] == [go(new(), [(p, P(max_tokens=6))], prefix_cache=False)[1][(0, 0)] for p in t2]
    assert [st[i]["cached_tokens"] for i in range(B)] == [len(p) + 6 - 1 for p in t1] and B in sizes, (st, sizes)


def test_forks_get_their_own_page_on_first_write():
    _, got, _ = go(FakePages(seqs=4), [(prompt(9), P(n=3, temperature=0.9, seed=4, max_tokens=7))], max_num_seqs=4)
    assert len({tuple(v) for v in got.values()}) > 1 and len(got) == 3


def test_snapshot_pages_are_evicted_least_recently_used_and_never_leak():
    be = FakePages(seqs=2, spare=1)
    reqs = [(prompt(14, b), P(max_tokens=5)) for b in range(1, 9)]
    e, got, _ = go(be, reqs, max_num_seqs=2)
    assert len(e.kv.snaps.keys) == 1 and all(got[(i, 0)] == fake_greedy(p, 5) for i, (p, _) in enumerate(reqs))


def test_no_snapshot_pages_means_no_prefix_cache_not_one_stream():
    with pytest.raises(ValueError, match="no prefix cache"):
        Engine(FakePages(spare=0), Config(max_model_len=60, max_num_seqs=4, prefix_cache=True))
    assert not Engine(FakePages(spare=0), Config(max_model_len=60)).cfg.prefix_cache
    reqs = [(prompt(8, b), P(max_tokens=5)) for b in range(1, 6)]
    _, got, _ = go(FakePages(spare=0), reqs, max_num_seqs=4, prefix_cache=False)
    assert all(got[(i, 0)] == fake_greedy(p, 5) for i, (p, _) in enumerate(reqs))


def test_paged_bounded_pack_runs_many_sequences_without_block_sharing():
    from conftest import FakeTokens

    class Bounded(FakeTokens):
        prefix_cache = False   # a GC_L_BOUNDED library: ring or recurrent state in the slot, no block sharing

    be = Bounded(40, 4, seqs=4) if "seqs" in Bounded.__init__.__code__.co_varnames else Bounded(40, 4)
    e = Engine(be, Config(max_model_len=60))
    assert not e.cfg.prefix_cache
    p = prompt(12)
    for i in range(3):
        e.add_request(i, p, P(max_tokens=6))
    out = run(e)
    st = [o.stats for o in out if o.finished]
    assert len(st) == 3 and all(s["cached_tokens"] == 0 for s in st)


def test_bounded_prefix_cache_restores_state_and_shares_blocks():
    def gen(be, reqs, **cfg):
        e = Engine(be, Config(max_model_len=60, **cfg))
        outs = []
        for i, (p, sp) in enumerate(reqs):
            e.add_request(i, p, sp)
            outs += run(e)
        return e, toks(outs), {o.rid: o.stats for o in outs if o.finished}

    base = prompt(21)
    reqs = [(base, P(max_tokens=6)), (base + [9, 8], P(max_tokens=6)), (base, P(max_tokens=6))]
    be = FakeBounded(blocks := 48, 4, seqs=3, spare=3)
    e, got, st = gen(be, reqs)
    cold = {}
    for i, (p, sp) in enumerate(reqs):
        _, g, _ = gen(FakeBounded(blocks, 4, seqs=3, spare=3), [(p, sp)], prefix_cache=False)
        cold[i] = g[(0, 0)]
    assert [got[(i, 0)] for i in range(3)] == [cold[i] for i in range(3)]
    assert st[1]["cached_tokens"] == 20 and st[2]["cached_tokens"] == 20      # a hit at the snapshot's position only
    assert any(l[0] == "restore" for l in be.log) and any(l[0] == "save" for l in be.log)
    e.kv.check([])


def test_bounded_cache_evicts_snapshots_and_never_leaks_blocks():
    be = FakeBounded(40, 4, seqs=2, spare=1)
    e = Engine(be, Config(max_model_len=60, max_num_seqs=2))
    for b in range(1, 9):
        e.add_request(b, prompt(14, b), P(max_tokens=4))
        run(e)
    assert len(e.kv.snaps.keys) == 1
    e.kv.check([])
    free = len(e.kv.pool.free)
    while e.kv.snaps.keys:
        e.kv.snaps.evict_one()
    assert len(e.kv.pool.free) == 40 and free < 40


def test_bounded_pool_pressure_preempts_by_recompute_and_equals_alone():
    reqs = [(prompt(n, b), P(max_tokens=9)) for n, b in ((13, 1), (9, 2), (17, 3), (13, 1), (11, 4))]
    be = FakeBounded(14, 4, seqs=4, spare=2)
    e = Engine(be, Config(max_model_len=40, max_num_seqs=4))
    for i, (p, sp) in enumerate(reqs):
        e.add_request(i, p, sp)
    got = toks(run(e))
    assert e.sched.preemptions > 0
    for i, (p, sp) in enumerate(reqs):
        assert got[(i, 0)] == fake_greedy_b(p, 9), i
    e.kv.check([])


def fake_greedy_b(tokens, k):
    from conftest import fold, row
    h, out, toks_ = 7, [], list(tokens)
    for p, t in enumerate(toks_):
        h = fold(h, t, p)
    for _ in range(k):
        t = int(row(fold(h, toks_[0], 0)).argmax())
        out.append(t)
        h = fold(h, t, len(toks_))
        toks_.append(t)
    return out


@pytest.mark.parametrize("kind", ["pages", "bounded"])
def test_async_chaining_with_snapshots(kind):
    class AsyncSnap(FakePages if kind == "pages" else FakeBounded):
        async_step = True

        def __init__(self):
            if kind == "pages":
                super().__init__(seqs=2, spare=3, max_len=120)
            else:
                super().__init__(num_blocks=48, bs=4, seqs=2, spare=3)
            self.q, self.last, self.chained = [], {}, 0

        @property
        def inflight_sids(self):
            return {sid for _, s in self.q for sid in s}

        def _run_one(self, work):
            res = []
            for w in work:
                if w.prev_token:
                    w = replace(w, tokens=[self.last[w.sid]])
                    self.chained += 1
                logits = super().step([w])
                if w.want and w.greedy:
                    t = int(logits[-1].argmax())
                    self.last[w.sid] = t
                    res.append([t])
                else:
                    res.append([])
            return res

        def step_begin(self, work):
            res = self._run_one(work)
            sids = {w.sid for w in work}
            h = (len(self.q), True)
            self.q.append((res, sids))
            return h

        def step_wait(self, handle):
            res, _ = self.q.pop(0)
            return res

        def copy_blocks(self, pairs):
            if kind == "pages":
                assert not self.inflight_sids, "snapshot copy while sequence is inflight"
            super().copy_blocks(pairs)

        def save_state(self, sid, snap):
            assert sid not in self.inflight_sids, "save_state while sequence is inflight"
            super().save_state(sid, snap)

    ref_fn = fake_greedy if kind == "pages" else fake_greedy_b
    be = AsyncSnap()
    e = Engine(be, Config(max_model_len=100, max_num_seqs=2))
    # Prompt len 16 (bs=4 -> tail block 3 shared by snapshot at 15; step at 15->16 hits need > nb with ref > 1).
    p1 = prompt(16)
    e.add_request("a", p1, P(max_tokens=8))
    a = toks(run(e))[("a", 0)]
    assert a == ref_fn(p1, 8)
    assert be.chained > 0, "async decode must chain with prefix_cache=True"
    # Turn 2 resumes from the end-of-turn snapshot taken on reason=='length'.
    p2 = p1 + a + [4, 5]
    e.add_request("b", p2, P(max_tokens=6))
    out = run(e)
    st = [o for o in out if o.finished][0].stats
    assert st["cached_tokens"] == len(p1) + len(a) - 1 and toks(out)[("b", 0)] == ref_fn(p2, 6)
    e.kv.check([])

    # EOS while next step is already inflight must skip snapshot (no race/corruption) and leak no blocks.
    p3 = prompt(17, 2)
    full3 = ref_fn(p3, 8)
    e_eos = Engine(AsyncSnap(), Config(max_model_len=100, max_num_seqs=2), eos_ids={full3[2]})
    e_eos.add_request("c", p3, P(max_tokens=8))
    out_c = run(e_eos)
    assert toks(out_c)[("c", 0)] == full3[:3]
    assert [o for o in out_c if o.finished][0].finish_reason == "stop"
    e_eos.kv.check([])
    p4 = p3 + full3[:3] + [9, 8]
    e_eos.add_request("d", p4, P(max_tokens=5))
    assert toks(run(e_eos))[("d", 0)] == ref_fn(p4, 5)
    e_eos.kv.check([])


@pytest.mark.parametrize("bounded", [False, True])
def test_a_turn_that_replaces_its_last_message_resumes_from_the_checkpoint_as_cold(bounded):
    """A prompt's state is snapshotted at its checkpoint (inside a block) instead of before its last token; the next turn, which keeps the
    prompt only up to there, resumes from it and continues as it alone without the cache. Without the checkpoint it shares nothing; one
    past the prompt is refused."""
    from conftest import FakeBounded
    new = lambda: FakeBounded(96, 4, seqs=2, spare=4) if bounded else FakePages(seqs=2, spare=4, max_len=120)
    t1, c = prompt(30), 23
    t2 = t1[:c] + [4, 5, 6]
    for mark, hit in ((c, c), (None, 0)):
        e = Engine(new(), Config(max_model_len=100, max_num_seqs=2))
        e.add_request("t1", t1, P(max_tokens=6, checkpoint=mark))
        run(e)
        e.add_request("t2", t2, P(max_tokens=6))
        out = run(e)
        assert [o for o in out if o.finished][0].stats["cached_tokens"] == hit
        assert toks(out)[("t2", 0)] == go(new(), [(t2, P(max_tokens=6))], prefix_cache=False)[1][(0, 0)]
        e.check()
    with pytest.raises(ValueError, match="checkpoint"):
        e.add_request("x", t1, P(checkpoint=len(t1) - 1))


@pytest.mark.parametrize("cap", [1000, 5])   # the prompt in one step; in chunks
@pytest.mark.parametrize("n", range(27, 32))
def test_a_prompt_reaching_the_pools_last_block_runs_beside_its_own_snapshot(n, cap):
    """The prompt's snapshot shares its partly filled last block. With no block left to copy it to, the snapshot goes, not the request."""
    e = Engine(FakeBounded(8, 4), Config(max_model_len=32, long_prefill_token_threshold=cap))   # 32 tokens
    big = prompt(n)
    e.add_request("big", big, P(max_tokens=32 - n))
    e.add_request("tiny", [5, 6], P(max_tokens=2))
    outs = []
    while e.has_work():
        outs += e.step()
        e.check()
    assert not [o.error for o in outs if o.error]
    assert toks(outs) == {("big", 0): fake_greedy_b(big, 32 - n), ("tiny", 0): fake_greedy_b([5, 6], 2)}


def test_a_next_turn_in_a_full_pool_takes_over_its_snapshots_last_block():
    """Turn 2 resumes from turn 1's snapshot and needs every other block: it takes the snapshot's partial block instead of copying it."""
    e = Engine(FakeBounded(8, 4), Config(max_model_len=32))
    e.add_request("t1", prompt(26), P(max_tokens=4))
    turn = prompt(26) + toks(run(e))[("t1", 0)]
    e.add_request("t2", turn, P(max_tokens=2))
    outs = run(e)
    e.check()
    assert toks(outs)[("t2", 0)] == fake_greedy_b(turn, 2)
    assert next(o for o in outs if o.finished).stats["cached_tokens"] == 29


def test_a_request_that_cannot_be_scheduled_fails_alone():
    e = Engine(FakeBounded(8, 4), Config(max_model_len=32))
    reserve = e.kv.reserve
    e.kv.reserve = e.sched.kv.reserve = lambda s, upto: None if s.rid == "bad" else reserve(s, upto)
    e.add_request("bad", prompt(6), P(max_tokens=2))
    e.add_request("ok", [5, 6], P(max_tokens=2))
    outs = run(e)
    e.check()
    assert {o.rid: o.error for o in outs if o.finished} == {"bad": "cannot be scheduled", "ok": None}
    assert toks(outs)[("ok", 0)] == fake_greedy_b([5, 6], 2)
