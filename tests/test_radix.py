import heapq
import random

from goethe_engine.core.kv import BlockPool, RadixCache


def build(n=32, bs=2):
    pool = BlockPool(n)
    return pool, RadixCache(pool, bs)


def put(pool, rc, tokens, start=0):
    blocks = pool.take(len(tokens) // rc.bs)
    canon = rc.insert(tokens, blocks, start)
    for b, c in zip(blocks, canon):
        if b != c:
            pool.decref(b)
    return blocks


def test_insert_match_split():
    pool, rc = build()
    a = put(pool, rc, [1, 2, 3, 4, 5, 6])
    assert rc.match([1, 2, 3, 4, 5, 6], 3) == a
    b = put(pool, rc, [1, 2, 3, 4, 9, 9])  # splits the edge after two pages
    assert rc.match([1, 2, 3, 4, 9, 9], 3)[:2] == a[:2] and rc.match([1, 2, 3, 4, 9, 9], 3)[2] == b[2]
    assert rc.match([1, 2, 3, 4, 5, 6], 3) == a
    assert rc.match([1, 2, 3, 4, 7, 7], 3) == a[:2]
    assert rc.match([1, 2, 3], 5) == a[:1]  # a partial page never matches
    assert rc.match([8, 8], 5) == []
    assert rc.match([1, 2, 3, 4, 5, 6], 2) == a[:2]  # max_blocks respected
    assert len(rc.root.children) == 1
    assert [len(n.blocks) for n in rc.nodes()].count(2) == 1


def test_insert_dedupes_and_start_skips_known_pages():
    pool, rc = build()
    a = put(pool, rc, [1, 2, 3, 4])
    own = pool.take(3)
    canon = rc.insert([1, 2, 3, 4, 5, 6], own, 0)
    assert canon[:2] == a and canon[2] == own[2]
    own2 = pool.take(4)
    canon = rc.insert([1, 2, 3, 4, 5, 6, 7, 8], own2, 3)
    assert canon == [own2[3]]
    assert pool.ref[own2[3]] == 2 and pool.ref[own2[2]] == 1


def test_evict_lru_leaves_then_parents_and_pinned_tail():
    pool, rc = build(8)
    a = put(pool, rc, [1, 2, 3, 4])
    b = put(pool, rc, [1, 2, 5, 6])
    rc.match([1, 2, 5, 6], 2)  # a-branch is older
    for x in a + b:
        pool.decref(x) if pool.ref[x] > 1 else None  # drop the caller refs, the tree keeps its own
    assert rc.evict(1) == 1 and rc.match([1, 2, 3, 4], 2, touch=False) == a[:1]
    assert rc.evict(10) == 2 and rc.match([1, 2, 5, 6], 2, touch=False) == []
    assert len(pool.free) == 8 and rc.nodes() == [rc.root]
    c = put(pool, rc, [1, 2, 3, 4, 5, 6])
    for x in c:
        pool.decref(x)
    pool.incref(c[0])  # a user holds the first page
    assert rc.evict(5) == 2
    assert rc.match([1, 2, 3, 4, 5, 6], 3, touch=False) == c[:1]


def walk_evict(rc, n):
    """The full-walk eviction the lazy leaf heap replaced (O(nodes log nodes) per call): the reference order."""
    heap, stack, freed = [], [rc.root], 0
    while stack:
        nd = stack.pop()
        stack += nd.children.values()
        if not nd.children and nd is not rc.root:
            heap.append((nd.last, id(nd), nd))
    heapq.heapify(heap)
    while freed < n and heap:
        _, _, nd = heapq.heappop(heap)
        key = nd.pages[0]
        while freed < n and nd.blocks and rc.pool.ref[nd.blocks[-1]] == 1:
            nd.pages.pop()
            rc.pool.decref(nd.blocks.pop())
            freed += 1
        if not nd.blocks:
            p = nd.parent
            del p.children[key]
            if not p.children and p is not rc.root:
                heapq.heappush(heap, (p.last, id(p), p))
    return freed


def hold(pool, rc, tokens):
    """Index a sequence's blocks as the engine's commit does: it then holds the tree's block for every page."""
    blocks = pool.take(len(tokens) // rc.bs)
    canon = rc.insert(tokens, blocks)
    for b, c in zip(blocks, canon):
        if b != c:
            pool.incref(c)
            pool.decref(b)
    return canon


def test_evict_frees_what_the_full_walk_frees():
    """Random inserts, touches, held and dropped pages and evictions: the lazy heap frees the same blocks in the same order as a walk
    over every leaf, and the trees answer every match alike."""
    rng = random.Random(5)
    caches = [build(64, 2), build(64, 2)]
    seqs, held = [], []
    for step in range(3000):
        op = rng.random()
        if op < 0.35 and min(len(p.free) for p, _ in caches) >= 8:
            t = [rng.choice((1, 2)) for _ in range(2 * rng.randint(1, 2))] + [rng.randint(1, 6) for _ in range(2 * rng.randint(0, 2))]
            got = [hold(p, rc, t) for p, rc in caches]
            assert got[0] == got[1]
            seqs.append(t)
            held.append(got[0])
        elif op < 0.55 and seqs:
            t = rng.choice(seqs)
            assert caches[0][1].match(t, 8) == caches[1][1].match(t, 8)
        elif op < 0.75 and held:
            for b in held.pop(rng.randrange(len(held))):
                for p, _ in caches:
                    p.decref(b)
        else:
            k = rng.randint(1, 6)
            assert caches[0][1].evict(k) == walk_evict(caches[1][1], k), step
        assert caches[0][0].free == caches[1][0].free and caches[0][0].ref == caches[1][0].ref, step
    assert all(caches[0][1].match(t, 8, touch=False) == caches[1][1].match(t, 8, touch=False) for t in seqs)


def test_the_leaf_heap_stays_bounded_without_evictions():
    """Matches touch leaves and push their uses; without an eviction the heap is still compacted, bounded by twice the pool."""
    pool, rc = build(16, 2)
    held = hold(pool, rc, [1, 2, 3, 4])
    for _ in range(5000):
        rc.match([1, 2, 3, 4], 8)
    for blk in held:
        pool.decref(blk)
    assert len(rc.heap) <= 2 * len(pool.ref) + 65 and rc.evict(2) == 2   # and still evicts the leaf
