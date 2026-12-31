"""Paged KV bookkeeping. BlockPool follows vLLM v1 block_pool (ref counts), RadixCache follows SGLang radix_cache
(prefix tree, LRU leaf eviction) at block granularity, KVManager follows vLLM v1 kv_cache_manager (allocate, CoW, free).
A page pack's block is a whole sequence page (KV rows, window ring, recurrent state): the same allocator, with StateCache
as its prefix cache. A cached prefix endpoint (state page + KV blocks) is one unit in StateCache, one ranking over both kinds."""
import heapq
from collections import deque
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


class StateCache:
    """Prefix endpoints at exact token positions over one byte pool. An endpoint is one unit: its state page (slots first .. first + n - 1)
    and the KV blocks it holds (none on a page pack, where the page is the whole sequence). Compressed token edges share prefixes.
    Eviction ranks units by bytes freed times staleness: a block still held by a sequence frees nothing, so a unit only pays for what
    leaving it returns; a hot unit outlives colder ones of either size. Evicting a unit frees its page and its blocks together."""

    def __init__(self, first, n, pool=None, slot_b=1, blk_b=1):
        self.first, self.n, self.free = first, n, list(range(first + n - 1, first - 1, -1))
        self.pool, self.slot_b, self.blk_b = pool, slot_b, blk_b
        self.root, self.keys, self.ver, self.tick = _SnapshotNode(deque(), None), {}, 0, 0   # keys: node -> [slot, blocks, last use]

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

    def _touch(self, entry):
        self.tick += 1
        entry[2] = self.tick

    def match(self, tokens, touch=True):
        """(entry [slot, blocks, last], pos) of the longest snapshot of tokens[:-1]; leave the last token for the next step."""
        end = len(tokens) - 1
        if end < 0:
            return None, 0
        _, _, _, best, pos = self._walk(tokens, end)
        if best.entry is not None and touch:
            self._touch(best.entry)
        return best.entry, pos

    def put(self, tokens, blocks=()):
        """The slot to save the state that followed tokens into (the unit takes a ref on blocks), or None if cached already or there is
        no slot. Insert in O(len(tokens)); mark the new entry before eviction so pruning cannot remove its node."""
        if self.n <= 0:
            return None
        end = len(tokens)
        node, i, child, _, _ = self._walk(tokens, end)
        if i == end and node.entry is not None:
            self._touch(node.entry)
            return None
        entry = [None, list(blocks), 0]
        for b in entry[1]:
            self.pool.incref(b)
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
            self._release(self._evict())
        entry[0] = self.free.pop()
        self._touch(entry)
        self.keys[node] = entry
        self.ver += 1
        return entry[0]

    def _evict(self, blocks=False, share=None):
        """Pop the unit with the most bytes freed x staleness (blocks: only one that frees a block; share: only one that
        holds one of these), then drop a dead leaf and merge at most one unary edge, moving the shorter edge. O(units + their blocks): units <= state pages, a handful."""
        ref, best, top = self.pool.ref if self.pool else (), None, 0
        for node, e in self.keys.items():
            n = sum(ref[b] == 1 for b in e[1])
            if blocks and not n or share and share.isdisjoint(e[1]):
                continue
            score = (self.slot_b + self.blk_b * n) * (self.tick - e[2] + 1)
            if score > top:
                best, top = node, score
        if best is None:
            return None
        node, entry = best, self.keys.pop(best)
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

    def _release(self, entry):
        if entry[1]:
            self.pool.decref(*entry[1])
        self.free.append(entry[0])

    def evict_one(self, blocks=False, share=None):
        """Evict the best unit; False when none qualifies."""
        entry = self._evict(blocks, share)
        if entry is None:
            return False
        self.ver += 1
        self._release(entry)
        return True

    def check(self):
        """Check radix shape, tree/index membership and exact slot ownership. O(n log n) time, O(n) space."""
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
        assert tree == self.keys, "snapshot tree and index differ"
        assert sorted(self.free + [e[0] for e in tree.values()]) == list(range(self.first, self.first + self.n)), \
            "snapshot slot leaked or twice owned"
        assert len({e[2] for e in tree.values()}) == len(tree) and all(0 < e[2] <= self.tick for e in tree.values()), "bad use ticks"


class KVManager:
    def __init__(self, num_blocks, bs, prefix_cache=True, state_pages=0, bounded=False, slot_bytes=1, block_bytes=1):
        """slot_bytes, block_bytes: what a state page and a KV block cost, the weights of the unit ranking (equal: bytes unknown)."""
        self.bs, self.pool, self.bounded = bs, BlockPool(num_blocks), bounded
        self.cache = RadixCache(self.pool, bs) if prefix_cache and not state_pages else None
        self.snaps = StateCache(0 if bounded else num_blocks, state_pages, self.pool if bounded else None, slot_bytes, block_bytes) \
            if prefix_cache and state_pages else None

    def match(self, tokens, touch=False):
        """Cached blocks for a prompt; the last token is never cached, its step gives the next token."""
        return self.cache.match(tokens, (len(tokens) - 1) // self.bs, touch) if self.cache else []

    def hit(self, tokens):
        """Prompt tokens the prefix cache would serve."""
        return self.snaps.match(tokens, False)[1] if self.snaps else len(self.match(tokens)) * self.bs

    def probe(self, seq):
        """hit(seq.tokens), kept on the sequence until a snapshot cache's set or the sequence's tokens change: a waiting request is ordered
        every step, and a snapshot match scans tokens along the matching path."""
        c = self.snaps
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
        if self.snaps:   # a page pack's unit holds no blocks: its page is copied into the sequence's at reserve
            e, seq.computed = self.snaps.match(seq.tokens)
            seq.blocks, seq.tpages = (list(e[1]) if e else []), 0
            seq.blocks_ver += 1
            for b in seq.blocks:
                self.pool.incref(b)
            seq.restore = e[0] if e else None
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
        while self.snaps and len(cow) + fresh > len(pool.free) and self.snaps.evict_one(blocks=True):
            pass
        short = len(cow) + fresh - len(pool.free)
        if short > 0 and self.snaps and upto > seq.computed:
            # The last blocks to give are the copies only a snapshot asks for: it holds the sequence's partly filled block. Drop it and write in
            # place. (A state still to restore from its slot is read before this step saves another there: these rows run in it.)
            own = {b for b in (blocks[i] for i in cow) if pool.ref[b] == 1 + sum(b in e[1] for e in self.snaps.keys.values())}
            if short <= len(own):
                while self.snaps.evict_one(share=own):
                    pass
                cow = [i for i in cow if pool.ref[blocks[i]] > 1]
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
        if seq.restore is not None and self.snaps and not self.bounded:
            pairs.append((seq.restore, blocks[0]))
            seq.restore = None
        return pairs

    def snapshot(self, seq):
        """Copies (page, spare) that save the sequence's page at its computed position, if that is worth a snapshot; a bounded
        pack's op is ("save", sid, slot): the state to a snapshot slot, the entry holding the blocks that cover the rows."""
        n = seq.computed
        if not (self.snaps and seq.blocks and n):
            return []
        slot = self.snaps.put(seq.tokens[:n], seq.blocks[:-(-n // self.bs)] if self.bounded else ())
        if slot is None:
            return []
        return [("save", seq.sid, slot)] if self.bounded else [(seq.blocks[0], slot)]

    def commit(self, seq):
        """Index the full blocks of the computed rows; adopt the tree's block where another sequence indexed it first.
        A page pack snapshots a prompt at its checkpoint, else at its last token (a prompt step ends there), and returns the copies to run."""
        if self.snaps:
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
        for e in self.snaps.keys.values() if self.snaps else []:
            for b in e[1]:
                want[b] += 1
        assert want == self.pool.ref, "ref counts do not match owners"
        assert sorted(self.pool.free) == [b for b, r in enumerate(want) if r == 0], "free list mismatch"
        if self.snaps:
            self.snaps.check()
