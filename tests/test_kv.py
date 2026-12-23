import pytest

from goethe_engine.core.kv import BlockPool, KVManager, StateCache
from goethe_engine.core.scheduler import Sequence
from goethe_engine.core.sampling import SamplingParams


def seq(tokens, sid=1):
    return Sequence(sid, "r", 0, tokens, SamplingParams(), sid, 0, None, 100)


def test_attach_reserve_commit_release_no_leak():
    kv = KVManager(8, 2)
    a = seq(list(range(7)))
    kv.attach(a)
    assert a.computed == 0 and kv.reserve(a, 5) == []
    assert len(a.blocks) == 3
    a.computed = 5
    kv.commit(a)
    assert a.tpages == 2
    kv.check([a])
    kv.release(a)
    kv.check([])
    assert len(kv.pool.free) == 8 - 2  # the tree keeps two blocks


def test_prefix_hit_leaves_last_token_and_shares_blocks():
    kv = KVManager(16, 2)
    a = seq([1, 2, 3, 4, 5, 6])
    kv.attach(a)
    kv.reserve(a, 6)
    a.computed = 6
    kv.commit(a)
    b = seq([1, 2, 3, 4, 5, 6], 2)
    kv.attach(b)  # 6 tokens: at most (6 - 1) // 2 = 2 pages, the last token is recomputed
    assert b.computed == 4 and b.blocks == a.blocks[:2]
    assert [kv.pool.ref[x] for x in a.blocks] == [3, 3, 2]
    kv.check([a, b])
    c = seq([1, 2, 3, 4, 5, 6, 7], 3)
    kv.attach(c)
    assert c.computed == 6 and c.blocks == a.blocks
    kv.check([a, b, c])


def test_cow_on_forked_partial_block():
    kv = KVManager(8, 4)
    a = seq([1, 2, 3, 4, 5, 6])
    kv.attach(a)
    kv.reserve(a, 6)
    a.computed = 6
    b = seq([1, 2, 3, 4, 5, 6], 2)
    kv.fork(a, b)
    kv.check([a, b])
    assert kv.pool.ref[a.blocks[1]] == 2
    pairs = kv.reserve(b, 7)
    assert pairs == [(a.blocks[1], b.blocks[1])] and b.blocks[0] == a.blocks[0] and b.blocks[1] != a.blocks[1]
    assert kv.reserve(a, 7) == []  # sole owner now: in place
    kv.check([a, b])
    kv.release(a)
    kv.release(b)
    kv.check([])
    assert len(kv.pool.free) == 8


def test_reserve_is_atomic_when_short():
    kv = KVManager(3, 2, prefix_cache=False)
    a, b = seq([1] * 4), seq([2] * 8, 2)
    kv.attach(a)
    kv.reserve(a, 4)
    kv.attach(b)
    assert kv.reserve(b, 8) is None and b.blocks == []
    kv.check([a, b])


def test_evict_lru_leaf_and_never_in_use_blocks():
    kv = KVManager(6, 2)
    old, new = seq([1, 1, 1, 1], 1), seq([2, 2, 2, 2], 2)
    for s in (old, new):
        kv.attach(s)
        kv.reserve(s, 4)
        s.computed = 4
        kv.commit(s)
        kv.release(s)
    kv.cache.match([2, 2, 2, 2, 9], 2)  # touch: [1,1,1,1] is now least recent
    held = seq([2, 2, 2, 2, 9], 3)
    kv.attach(held)
    assert kv.cache.evict(2) == 2
    assert kv.cache.match([1, 1, 1, 1, 9], 2, touch=False) == []
    assert kv.cache.match([2, 2, 2, 2, 9], 2, touch=False) == held.blocks
    assert kv.cache.evict(10) == 0  # the rest is pinned by `held`
    kv.check([held])


def test_commit_adopts_existing_block_of_a_concurrent_twin():
    kv = KVManager(8, 2)
    a, b = seq([1, 2, 3, 4, 5], 1), seq([1, 2, 3, 4, 6], 2)
    for s in (a, b):
        kv.attach(s)
        kv.reserve(s, 5)
        s.computed = 5
    kv.commit(a)
    mine = list(b.blocks)
    kv.commit(b)
    assert b.blocks[:2] == a.blocks[:2] and b.blocks[2] == mine[2]
    assert kv.pool.ref[mine[0]] == 0  # the duplicate went back to the pool
    kv.check([a, b])


def test_commit_extends_a_cached_prefix_at_full_blocks_only():
    kv = KVManager(16, 2)
    a = seq([1, 2, 3, 4, 5, 6])
    kv.reserve(a, 6)
    a.computed = 6
    kv.commit(a)
    b = seq([1, 2, 3, 4, 7, 8, 9, 10, 11], 2)
    kv.attach(b)
    assert b.computed == 4 and b.blocks == a.blocks[:2]
    for pos, blocks in [(5, 2), (6, 3), (7, 3), (8, 4)]:
        old, ver = b.blocks[:], b.blocks_ver
        assert kv.reserve(b, pos) == []
        assert b.blocks[:len(old)] == old and b.blocks_ver == ver + (pos % 2)
        b.computed = pos
        kv.commit(b)
        assert kv.match(b.tokens) == b.blocks[:blocks]
        assert kv.match(a.tokens + [0]) == a.blocks
        kv.check([a, b])


def test_double_free_is_caught():
    kv = KVManager(2, 2)
    with pytest.raises(AssertionError):
        kv.pool.decref(0)


def test_a_release_is_one_pool_call_that_frees_only_the_last_refs():
    """release hands every block to one decref (a 1M-token request holds 65k: a call per block stalled the step); a block another
    holder keeps stays out of the free list, and a block twice in one call past its refs is a double free."""
    kv = KVManager(8, 2)
    a = seq(list(range(7)))
    kv.attach(a)
    kv.reserve(a, 7)
    held, calls, decref = a.blocks[0], [], kv.pool.decref
    kv.pool.incref(held)
    kv.pool.decref = lambda *bs: calls.append(bs) or decref(*bs)
    kv.release(a)
    assert len(calls) == 1 and len(calls[0]) == 4 and held not in kv.pool.free and kv.pool.ref[held] == 1
    with pytest.raises(AssertionError):
        decref(held, held)


@pytest.mark.parametrize("bounded", [False, True])
def test_a_waiting_requests_snapshot_hit_is_kept_until_the_snapshots_or_its_tokens_change(bounded, monkeypatch):
    """probe equals hit after every change (a new snapshot, an evicted one, more tokens) and matches only after one."""
    kv = KVManager(16, 4, state_pages=2, bounded=bounded)
    c, calls = kv.snaps, []
    put = c.put
    real = c.match
    monkeypatch.setattr(c, "match", lambda *a, **k: calls.append(1) or real(*a, **k))
    s = seq(list(range(1, 12)))
    steps = [(lambda: None, 0, 1), (lambda: None, 0, 0), (lambda: put(list(range(1, 5))), 4, 1), (lambda: None, 4, 0),
             (lambda: put(list(range(1, 9))), 8, 1), (lambda: put([7, 7]), 8, 1),   # the oldest (length 4) goes for [7, 7]: 8 stays
             (lambda: s.tokens.append(3), 8, 1), (lambda: None, 8, 0)]
    for i, (change, hit, matched) in enumerate(steps):
        change()
        calls.clear()
        assert (kv.probe(s), len(calls)) == (hit, matched) and hit == kv.hit(s.tokens), i


@pytest.fixture(params=[False, True], ids=["page", "bounded"])
def snapshots(request):
    bounded = request.param
    c = StateCache(0, 4, BlockPool(0)) if bounded else StateCache(10, 4)

    def match(tokens, touch=False):
        entry, pos = c.match(tokens, touch)
        return (entry[0] if entry is not None else None), pos

    return c, c.put, match


def test_snapshot_radix_splits_and_matches_only_through_the_penultimate_token(snapshots):
    class ScalarTokens(list):
        def __getitem__(self, i):
            assert not isinstance(i, slice), "match copied a token prefix"
            return super().__getitem__(i)

    c, put, match = snapshots
    deep, short, fork, mid = (put(key) for key in ([1, 2, 3, 4, 5], [1, 2], [1, 2, 3, 7], [1, 2, 3, 4]))
    for query, want in (
        ([1, 2, 3, 4, 5, 6], (deep, 5)),
        ([1, 2, 3, 4, 5], (mid, 4)),
        ([1, 2, 3, 4], (short, 2)),
        ([1, 2, 3, 7, 8], (fork, 4)),
        ([1, 2, 3, 8, 8], (short, 2)),
        ([1, 2], (None, 0)),
        ([], (None, 0)),
    ):
        assert match(ScalarTokens(query)) == want
    c.check()


def test_snapshot_radix_lru_prunes_leaves_and_compacts_unary_edges(snapshots):
    c, put, match = snapshots
    mid, deep, fork, other = (put(key) for key in ([1, 2], [1, 2, 3, 4], [1, 7], [8]))
    assert match([1, 2, 9], touch=False) == (mid, 2)
    assert put([9]) == mid
    assert match([1, 2, 9]) == (None, 0)
    assert match([1, 2, 3, 4, 0], touch=True) == (deep, 4)
    c.check()

    ver = c.ver
    assert put([1, 7]) is None and c.ver == ver
    assert put([10]) == other
    assert put([11]) == mid
    assert put([12]) == deep
    assert match([1, 2, 3, 4, 0]) == (None, 0)
    assert match([1, 7, 0]) == (fork, 2)
    assert list(c.root.children[1].edge) == [1, 7]
    c.check()


def test_snapshot_radix_handles_empty_keys_and_no_slots():
    c = StateCache(10, 1)
    slot = lambda t: (lambda e, pos: (e and e[0], pos))(*c.match(t))
    assert c.put([]) == 10 and slot([]) == (None, 0) and slot([1]) == (10, 0)
    assert c.put([1, 2]) == 10 and slot([1]) == (None, 0)
    assert c.put([1]) == 10 and slot([1, 2]) == (10, 1)
    c.check()
    empty = StateCache(10, 0)
    assert empty.put([1]) is None and empty.ver == 0
    empty.check()


def test_bounded_snapshot_eviction_releases_only_its_refs():
    pool = BlockPool(2)
    shared, old = pool.take(2)
    c = StateCache(0, 2, pool)
    assert c.put([1], [shared, old]) == 0
    assert c.put([1, 2], [shared]) == 1
    assert c.put([1], [shared]) is None and pool.ref == [3, 2] and c.ver == 2
    c.match([1, 2, 3])  # make the longer entry newer again
    pool.decref(old)
    assert c.evict_one(blocks=True)   # only the first unit frees a block: the other's one is shared
    assert pool.ref == [2, 0] and pool.free == [old]
    assert c.free == [0] and c.ver == 3
    entry, pos = c.match([1, 2, 3], False)
    assert (entry[0], entry[1], pos) == (1, [shared], 2)
    c.check()


@pytest.mark.parametrize(("damage", "message"), [
    ("slot", "slot leaked or twice owned"),
    ("index", "tree and index differ"),
    ("edge", "invalid snapshot edge"),
    ("dead", "uncompressed snapshot edge"),
])
def test_snapshot_check_rejects_broken_radix_and_slots(damage, message):
    c = StateCache(0, 2, BlockPool(0))
    slot = c.put([1, 2], [])
    leaf = c.root.children[1]
    if damage == "slot":
        c.free[0] = slot
    elif damage == "index":
        del c.keys[leaf]
    elif damage == "edge":
        leaf.parent = None
    else:
        del c.keys[leaf]
        leaf.entry = None
        c.free.append(slot)
    with pytest.raises(AssertionError, match=message):
        c.check()


def cache(kv, tokens, sid):
    """A sequence prefilled to its snapshot point (the engine's commit path), then released: its prefix endpoint stays cached."""
    s = seq(tokens, sid)
    kv.attach(s)
    pairs = kv.reserve(s, len(tokens))
    if pairs is not None:
        s.restore, s.computed = None, len(tokens) - 1
        kv.commit(s)
    kv.release(s)
    return pairs is not None


@pytest.mark.parametrize("bounded", [False, True])
def test_a_hot_prefix_survives_cold_ones_under_slot_pressure(bounded):
    kv = KVManager(40, 4 if bounded else 40, state_pages=3, bounded=bounded)
    hot = list(range(100, 109))
    assert cache(kv, hot, 1)
    for i in range(20):
        assert cache(kv, [i, i + 1, i + 2, i + 3, 7, 7, 7, 7, 7], 2 + i)   # every one needs a page: a cold unit goes each time
        s = seq(hot, 99)
        kv.attach(s)   # the hot prefix is used between the cold ones
        assert s.computed == 8, i
        kv.release(s)
        kv.check([])
    assert kv.hit(hot) == 8 and len(kv.snaps.keys) == 3


def test_a_hot_prefix_survives_cold_ones_under_block_pressure_and_a_shared_unit_is_not_a_victim():
    kv = KVManager(12, 4, state_pages=8, bounded=True)   # 8 pages, but 12 blocks: the blocks run out first
    hot = list(range(100, 109))   # 2 blocks
    assert cache(kv, hot, 1)
    for i in range(10):
        assert cache(kv, [i, i + 1, i + 2, i + 3, 7, 7, 7, 7, 7], 2 + i)
        s = seq(hot, 99)
        kv.attach(s)
        assert s.computed == 8
        kv.release(s)
        kv.check([])
    assert kv.hit(hot) == 8 and len(kv.snaps.keys) < 8
    # a running sequence holds the hot unit's blocks: evicting it would free none, so it is never taken for blocks
    s = seq(hot, 98)
    kv.attach(s)
    assert kv.reserve(s, 9) is not None and kv.reserve(seq(list(range(50, 59)), 97), 400) is None
    assert kv.hit(hot) == 8
    kv.release(s)


def test_one_ranking_weighs_bytes_a_unit_frees():
    """A unit with more blocks of its own frees more bytes: of two equally stale units the bigger one goes first."""
    kv = KVManager(30, 4, state_pages=4, bounded=True, slot_bytes=10, block_bytes=10)
    assert cache(kv, list(range(1, 10)), 1) and cache(kv, list(range(50, 55)), 2)   # 2 blocks, then 1
    kv.snaps.keys[next(n for n, e in kv.snaps.keys.items() if len(e[1]) == 1)][2] = \
        kv.snaps.keys[next(n for n, e in kv.snaps.keys.items() if len(e[1]) == 2)][2]   # equally stale
    kv.snaps.tick += 3
    assert kv.snaps.evict_one() and kv.hit(list(range(1, 10))) == 0 and kv.hit(list(range(50, 55))) == 4


@pytest.mark.parametrize("kind", ["radix", "page", "bounded"])
@pytest.mark.parametrize("seed", range(12))
def test_random_admit_evict_match_keeps_every_invariant_and_leaks_nothing(kind, seed):
    import random
    rnd = random.Random(seed)
    nb, bs = (10, 64) if kind == "page" else (14, 4)
    kv = KVManager(nb, bs, state_pages=0 if kind == "radix" else rnd.randint(1, 4), bounded=kind == "bounded",
                   slot_bytes=rnd.randint(1, 5), block_bytes=rnd.randint(1, 5))
    if kv.snaps:
        release = kv.snaps._release

        def watch(entry):   # a unit dies whole: its page and every block it holds go in one call
            refs = [kv.pool.ref[b] for b in entry[1]]
            assert entry[0] not in kv.snaps.free and all(r >= 1 for r in refs)
            release(entry)
            assert entry[0] in kv.snaps.free
        kv.snaps._release = watch
    live, sid = [], 0
    base = [rnd.randrange(3) for _ in range(40)]
    for _ in range(300):
        op = rnd.choice(["admit", "admit", "run", "run", "finish", "probe", "pressure"])
        if op == "admit" and len(live) < (nb if kind == "page" else 4):
            sid += 1
            s = seq(base[:rnd.randint(2, 40)] + [rnd.randrange(3) for _ in range(rnd.randint(0, 3))], sid)
            kv.attach(s)
            s.restore = None if kind == "bounded" else s.restore
            pairs = kv.reserve(s, s.nprompt)
            if pairs is None or (kind == "page" and not s.blocks):
                kv.release(s)
            else:
                live.append(s)
        elif op == "run" and live:
            s = rnd.choice(live)
            s.computed = s.nprompt - 1
            kv.commit(s)
        elif op == "finish" and live:
            kv.release(live.pop(rnd.randrange(len(live))))
        elif op == "probe":
            t = base[:rnd.randint(1, 40)]
            s = seq(t, 0)
            assert kv.probe(s) == kv.hit(t) <= len(t) - 1
        elif op == "pressure" and kind != "page":
            s = seq([rnd.randrange(3, 9) for _ in range(rnd.randint(8, 30))], 0)
            kv.attach(s)
            if kv.reserve(s, s.nprompt) is not None:
                live.append(s)
            else:
                kv.release(s)
        kv.check(live)
    for s in live:
        kv.release(s)
    kv.check([])
    while kv.snaps and kv.snaps.keys:
        assert kv.snaps.evict_one()
    while kv.cache and kv.cache.evict(nb):
        pass
    kv.check([])
    assert len(kv.pool.free) == nb and (not kv.snaps or len(kv.snaps.free) == kv.snaps.n)
