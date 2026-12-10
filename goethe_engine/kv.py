"""Paged KV bookkeeping. BlockPool follows vLLM v1 block_pool (ref counts), RadixCache follows SGLang radix_cache
(prefix tree, LRU leaf eviction) at block granularity, KVManager follows vLLM v1 kv_cache_manager (allocate, CoW, free).
A page pack's block is a whole sequence page (KV rows, window ring, recurrent state): the same allocator, with StateCache
as its prefix cache."""
import heapq
from collections import OrderedDict, deque
from operator import eq


class BlockPool:
    def __init__(self, n):
        self.ref = [0] * n
        self.free = list(range(n - 1, -1, -1))

    def take(self, n):
        out = [self.free.pop() for _ in range(n)]
        for b in out:
            self.ref[b] = 1
        return out

    def incref(self, b):
        assert self.ref[b] > 0, f"incref of free block {b}"
        self.ref[b] += 1

    def decref(self, *bs):
        """One loop with locals, not a call per block: a 1M-token release is 65k blocks. O(len(bs))."""
        ref, free = self.ref, self.free
        for b in bs:
            r = ref[b] - 1
            assert r >= 0, f"double free of block {b}"
            ref[b] = r
            if not r:
                free.append(b)


class Node:
    __slots__ = ("pages", "blocks", "children", "parent", "last")

    def __init__(self, pages, blocks, parent):
        self.pages, self.blocks, self.parent, self.children, self.last = pages, blocks, parent, {}, 0


class RadixCache:
    """Radix tree over token pages. The tree holds one ref per block it indexes; a block with another ref is in use."""

    def __init__(self, pool, bs):
        self.pool, self.bs, self.tick = pool, bs, 0
        self.root = Node([], [], None)
        self.heap = []   # (last, id, node) per leaf use, lazily: an entry is live while its node is attached, a leaf, at that last

    def _leaf(self, nd):
        """Push a leaf's use; the heap is rebuilt from the live leaves (O(nodes), nodes <= blocks) once it outgrows twice the pool, so its
        size stays O(blocks) and the rebuild is O(1) amortized per push."""
        if not nd.children and nd is not self.root:
            heapq.heappush(self.heap, (nd.last, id(nd), nd))
            if len(self.heap) > 2 * len(self.pool.ref) + 64:
                self.heap = [(x.last, id(x), x) for x in self.nodes() if not x.children and x is not self.root]
                heapq.heapify(self.heap)

    def _page(self, tokens, i):
        return tuple(tokens[i * self.bs:(i + 1) * self.bs])

    def match(self, tokens, max_blocks, touch=True):
        """Blocks of the longest cached prefix of tokens, at most max_blocks."""
        self.tick += touch
        out, cur = [], self.root
        while len(out) < max_blocks:
            child = cur.children.get(self._page(tokens, len(out)))
            if child is None:
                break
            k, i = 0, len(out)
            while k < len(child.pages) and i + k < max_blocks and child.pages[k] == self._page(tokens, i + k):
                k += 1
            if touch:
                child.last = self.tick
                self._leaf(child)
            out += child.blocks[:k]
            if k < len(child.pages):
                break
            cur = child
        return out

    def _split(self, node, k):
        low = Node(node.pages[k:], node.blocks[k:], node)
        low.children, low.last = node.children, node.last
        for c in low.children.values():
            c.parent = low
        node.pages, node.blocks, node.children = node.pages[:k], node.blocks[:k], {low.pages[0]: low}
        self._leaf(low)

    def insert(self, tokens, blocks, start=0):
        """Index blocks for tokens[:len(blocks) * bs]; pages below start are known to be in the tree already.

        Returns the tree's block for every page from start on (a block already indexed wins over the caller's).
        O(path nodes + new pages) traversal at fixed block size, plus heap updates."""
        n, cur, i, canon = len(blocks), self.root, 0, []
        page = self._page
        self.tick += 1
        while i < n:
            child = cur.children.get(page(tokens, i))
            if child is None:
                new = Node([page(tokens, j) for j in range(i, n)], list(blocks[i:]), cur)
                for b in new.blocks:
                    self.pool.incref(b)
                new.last = self.tick
                cur.children[new.pages[0]] = new
                self._leaf(new)
                canon += blocks[max(i, start):]
                break
            size = len(child.pages)
            end = i + size
            if end > start or end > n:
                limit = min(size, n - i)
                known = max(0, start - i)
                k = min(known, limit)
                while k < limit and child.pages[k] == page(tokens, i + k):
                    k += 1
                if k < size:
                    self._split(child, k)
                if k > known:
                    canon += child.blocks[known:]
                end = i + k
            child.last = self.tick
            if not child.children:
                self._leaf(child)
            cur, i = child, end
        return canon

    def evict(self, n):
        """Free up to n blocks from least recently used leaves, trimming a leaf from its tail past unused blocks. O((n + stale and in-use
        leaf entries popped) log H) over the lazy heap H (bounded by _leaf)."""
        freed, kept = 0, []
        while freed < n and self.heap:
            e = heapq.heappop(self.heap)
            nd = e[2]
            if nd.parent is None or nd.children or e[0] != nd.last:
                continue   # stale: evicted, no longer a leaf, or touched since
            key = nd.pages[0]
            while freed < n and nd.blocks and self.pool.ref[nd.blocks[-1]] == 1:
                nd.pages.pop()
                self.pool.decref(nd.blocks.pop())
                freed += 1
            if nd.blocks:
                kept.append(e)   # its tail is in use, or enough is free: a leaf still
                continue
            p, nd.parent = nd.parent, None
            del p.children[key]
            self._leaf(p)
        for e in kept:
            heapq.heappush(self.heap, e)
        return freed

    def nodes(self):
        stack, out = [self.root], []
        while stack:
            nd = stack.pop()
            out.append(nd)
            stack += nd.children.values()
        return out


class _SnapshotNode:
    __slots__ = ("edge", "parent", "children", "entry")

    def __init__(self, edge, parent):
        self.edge, self.parent, self.children, self.entry = edge, parent, {}, None


class _SnapshotCache:
    """Exact-position snapshots: compressed token edges share prefixes, and the LRU contains only nodes with snapshots."""

    def __init__(self, first, n):
        self.first, self.n, self.free = first, n, list(range(first + n - 1, first - 1, -1))
        self.root, self.keys, self.ver = _SnapshotNode(deque(), None), OrderedDict(), 0

    def _walk(self, tokens, end):
        """Return the last full edge, the next partial edge if any, and the best snapshot. O(tokens compared), O(1) space."""
        node = best = self.root
        i = pos = 0
        child = None
        scan = iter(tokens)
        while i < end:
            child = node.children.get(tokens[i])
            if child is None:
                break
            j = i + len(child.edge)
            if j > end or not all(map(eq, child.edge, scan)):
                break
            node, i, child = child, j, None
            if node.entry is not None:
                best, pos = node, i
        return node, i, child, best, pos

    def match(self, tokens, touch=True):
        """(entry, pos) of the longest snapshot of tokens[:-1]; leave the last token for the next step."""
        end = len(tokens) - 1
        if end < 0:
            return None, 0
        _, _, _, best, pos = self._walk(tokens, end)
        if best.entry is not None and touch:
            self.keys.move_to_end(best)
        return best.entry, pos

    def _put(self, tokens, blocks=None):
        """Insert in O(len(tokens)); mark the new entry before eviction so pruning cannot remove its node."""
        if self.n <= 0:
            return None
        end = len(tokens)
        node, i, child, _, _ = self._walk(tokens, end)
        if i == end and node.entry is not None:
            self.keys.move_to_end(node)
            return None
        entry = [None, list(blocks) if blocks is not None else ()]
        if child is not None:
            j = i
            for tok in child.edge:
                if j == end or tokens[j] != tok:
                    break
                j += 1
            mid = _SnapshotNode(deque(child.edge.popleft() for _ in range(j - i)), node)
            node.children[mid.edge[0]] = mid
            mid.children[child.edge[0]], child.parent = child, mid
            node, i = mid, j
        if i < end:
            leaf = _SnapshotNode(deque(tokens[i:] if i else tokens), node)
            node.children[leaf.edge[0]] = leaf
            node = leaf
        node.entry = entry
        if not self.free:
            self._reclaim()
        entry[0] = self.free.pop()
        self.keys[node] = entry
        self.ver += 1
        return entry

    def _evict(self):
        """Pop the LRU in O(1), then drop a dead leaf and merge at most one unary edge, moving the shorter edge."""
        node, entry = self.keys.popitem(last=False)
        node.entry = None
        if node.parent is not None and not node.children:
            parent = node.parent
            del parent.children[node.edge[0]]
            node = parent
        if node.parent is not None and node.entry is None and len(node.children) == 1:
            child, = node.children.values()
            if len(node.edge) < len(child.edge):
                child.edge.extendleft(reversed(node.edge))
            else:
                node.edge.extend(child.edge)
                child.edge = node.edge
            child.parent = node.parent
            child.parent.children[child.edge[0]] = child
        return entry

    def _reclaim(self):
        self.free.append(self._evict()[0])

    def check(self):
        """Check radix shape, tree/LRU membership and exact slot ownership. O(n log n) time, O(n) space."""
        tree, stack = {}, [self.root]
        assert self.root.parent is None and not self.root.edge, "invalid snapshot root"
        while stack:
            node = stack.pop()
            if node.entry is not None:
                tree[node] = node.entry
            else:
                assert node is self.root or len(node.children) > 1, "uncompressed snapshot edge"
            for tok, child in node.children.items():
                assert child.parent is node and child.edge and child.edge[0] == tok, "invalid snapshot edge"
                stack.append(child)
        assert tree == self.keys, "snapshot tree and LRU differ"
        assert sorted(self.free + [e[0] for e in tree.values()]) == list(range(self.first, self.first + self.n)), \
            "snapshot slot leaked or twice owned"


class StateCache(_SnapshotCache):
    """Whole-page snapshots in spare pages first .. first + n - 1, copied back on an exact-position hit."""

    def match(self, tokens, touch=True):
        entry, pos = super().match(tokens, touch)
        return entry[0] if entry is not None else None, pos

    def put(self, tokens):
        """The spare page to save the state that followed tokens into, or None if cached already or there is no slot."""
        entry = self._put(tokens)
        return entry[0] if entry is not None else None


class BoundedCache(_SnapshotCache):
    """Bounded-state snapshots in slots 0 .. n - 1; a hit also shares the KV blocks held by the snapshot."""

    def __init__(self, pool, n):
        super().__init__(0, n)
        self.pool = pool

    def evict_one(self):
        snap, blocks = self._evict()
        self.ver += 1
        self.pool.decref(*blocks)
        self.free.append(snap)

    _reclaim = evict_one

    def put(self, tokens, blocks):
        """The snapshot slot to save the state that followed tokens into, or None if cached already or there is no slot."""
        entry = self._put(tokens, blocks)
        if entry is None:
            return None
        for b in entry[1]:
            self.pool.incref(b)
        return entry[0]


class KVManager:
    def __init__(self, num_blocks, bs, prefix_cache=True, state_pages=0, bounded=False):
        self.bs, self.pool = bs, BlockPool(num_blocks)
        self.cache = RadixCache(self.pool, bs) if prefix_cache and not state_pages else None
        self.snaps = StateCache(num_blocks, state_pages) if prefix_cache and state_pages and not bounded else None
        self.bsnaps = BoundedCache(self.pool, state_pages) if prefix_cache and state_pages and bounded else None

    def match(self, tokens, touch=False):
        """Cached blocks for a prompt; the last token is never cached, its step gives the next token."""
        return self.cache.match(tokens, (len(tokens) - 1) // self.bs, touch) if self.cache else []

    def hit(self, tokens):
        """Prompt tokens the prefix cache would serve."""
        if self.bsnaps:
            return self.bsnaps.match(tokens, False)[1]
        return self.snaps.match(tokens, False)[1] if self.snaps else len(self.match(tokens)) * self.bs

    def probe(self, seq):
        """hit(seq.tokens), kept on the sequence until a snapshot cache's set or the sequence's tokens change: a waiting request is ordered
        every step, and a snapshot match scans tokens along the matching path."""
        c = self.bsnaps or self.snaps
        if c is None:
            return self.hit(seq.tokens)
        key = (c.ver, len(seq.tokens))
        if seq.probe is None or seq.probe[0] != key:
            seq.probe = (key, self.hit(seq.tokens))
        return seq.probe[1]

    def attach(self, seq):
        if seq.plp is not None:   # prompt_logprobs: every prompt row is computed, none served from the cache
            seq.blocks, seq.tpages, seq.computed = [], 0, 0
            seq.blocks_ver += 1
            return
        if self.bsnaps:
            e, seq.computed = self.bsnaps.match(seq.tokens)
            seq.blocks, seq.tpages = (list(e[1]) if e else []), 0
            seq.blocks_ver += 1
            for b in seq.blocks:
                self.pool.incref(b)
            seq.restore = e[0] if e else None
            return
        if self.snaps:
            seq.restore, seq.computed = self.snaps.match(seq.tokens)
            seq.blocks, seq.tpages = [], 0
            seq.blocks_ver += 1
            return
        seq.blocks = self.match(seq.tokens, touch=True)
        seq.blocks_ver += 1
        for b in seq.blocks:
            self.pool.incref(b)
        seq.tpages = len(seq.blocks)
        seq.computed = seq.tpages * self.bs

    def reserve(self, seq, upto):
        """Make the blocks for rows [seq.computed, upto) writable. Returns the CoW copies (src, dst) or None if the pool is
        short, in which case nothing changed."""
        bs, pool, blocks = self.bs, self.pool, seq.blocks
        nb = len(blocks)
        need = -(-upto // bs)
        if need == nb and nb and seq.computed // bs == nb - 1 and pool.ref[blocks[-1]] == 1 and seq.restore is None:
            return []
        cow = [i for i in range(seq.computed // bs, min(nb, need)) if pool.ref[blocks[i]] > 1]
        fresh = max(0, need - nb)
        short = len(cow) + fresh - len(pool.free)
        if short > 0 and self.cache:
            self.cache.evict(short)
        while short > 0 and self.bsnaps and self.bsnaps.keys and len(cow) + fresh > len(pool.free):
            self.bsnaps.evict_one()
        if len(cow) + fresh > len(pool.free):
            return None
        pairs = []
        for i in cow:
            dst, = pool.take(1)
            pairs.append((blocks[i], dst))
            pool.decref(blocks[i])
            blocks[i] = dst
        if fresh:
            blocks += pool.take(fresh)
        if cow or fresh:
            seq.blocks_ver += 1
        if seq.restore is not None and self.snaps:
            pairs.append((seq.restore, blocks[0]))
            seq.restore = None
        return pairs

    def snapshot(self, seq):
        """Copies (page, spare) that save the sequence's page at its computed position, if that is worth a snapshot; a bounded
        pack's op is ("save", sid, slot): the state to a snapshot slot, the entry holding the blocks that cover the rows."""
        if self.bsnaps:
            n = seq.computed
            snap = self.bsnaps.put(seq.tokens[:n], seq.blocks[:-(-n // self.bs)]) if seq.blocks and n else None
            return [] if snap is None else [("save", seq.sid, snap)]
        spare = self.snaps.put(seq.tokens[:seq.computed]) if self.snaps and seq.blocks and seq.computed else None
        return [] if spare is None else [(seq.blocks[0], spare)]

    def commit(self, seq):
        """Index the full blocks of the computed rows; adopt the tree's block where another sequence indexed it first.
        A page pack snapshots a prompt at its checkpoint, else at its last token (a prompt step ends there), and returns the copies to run."""
        if self.snaps or self.bsnaps:
            return self.snapshot(seq) if seq.computed == (seq.params.checkpoint or seq.nprompt - 1) else []
        if not self.cache:
            return []
        nf = seq.computed // self.bs
        if nf <= seq.tpages:
            return []
        canon = self.cache.insert(seq.tokens, seq.blocks[:nf], seq.tpages)
        changed = False
        for j, c in enumerate(canon, seq.tpages):
            b = seq.blocks[j]
            if c != b:
                self.pool.incref(c)
                self.pool.decref(b)
                seq.blocks[j] = c
                changed = True
        if changed:
            seq.blocks_ver += 1
        seq.tpages = nf
        return []

    def release(self, seq):
        self.pool.decref(*seq.blocks)
        seq.blocks, seq.computed, seq.tpages, seq.restore = [], 0, 0, None
        seq.blocks_ver += 1

    def fork(self, seq, child):
        child.blocks, child.computed, child.tpages = list(seq.blocks), seq.computed, seq.tpages
        child.blocks_ver += 1
        for b in child.blocks:
            self.pool.incref(b)

    def check(self, seqs):
        """Every ref is explained by a sequence table or a tree node, and the free list is exactly the zero refs."""
        want = [0] * len(self.pool.ref)
        for s in seqs:
            assert len(set(s.blocks)) == len(s.blocks), "block twice in one table"
            for b in s.blocks:
                want[b] += 1
        for nd in self.cache.nodes() if self.cache else []:
            assert len(nd.pages) == len(nd.blocks)
            for b in nd.blocks:
                want[b] += 1
        for e in self.bsnaps.keys.values() if self.bsnaps else []:
            for b in e[1]:
                want[b] += 1
        assert want == self.pool.ref, "ref counts do not match owners"
        assert sorted(self.pool.free) == [b for b, r in enumerate(want) if r == 0], "free list mismatch"
        if self.bsnaps:
            self.bsnaps.check()
        if self.snaps:
            self.snaps.check()
