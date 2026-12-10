"""Paged KV bookkeeping. BlockPool follows vLLM v1 block_pool (ref counts), RadixCache follows SGLang radix_cache
(prefix tree, LRU leaf eviction) at block granularity, KVManager follows vLLM v1 kv_cache_manager (allocate, CoW, free).
A page pack's block is a whole sequence page (KV rows, window ring, recurrent state): the same allocator, with StateCache
as its prefix cache."""
import heapq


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


class StateCache:
    """Prefix cache of a page pack. A page's recurrent state and window ring are valid at one position only, so a snapshot
    is a whole-page copy into a spare page, keyed by the exact tokens it followed, and a hit copies it back: no partial
    sharing. Spare pages are ids first .. first + n - 1; the least recently used snapshot is evicted for a new one."""

    def __init__(self, first, n):
        self.first, self.n, self.free, self.keys, self.tick = first, n, list(range(first + n - 1, first - 1, -1)), {}, 0
        self.ver = 0   # bumped when the set of snapshots changes

    def match(self, tokens, touch=True):
        """(page, pos) of the longest snapshot that is a prefix of tokens[:-1] (its step gives the next token), else (None, 0)."""
        self.tick += touch
        for pos in sorted({len(k) for k in self.keys}, reverse=True):
            e = self.keys.get(tuple(tokens[:pos])) if pos < len(tokens) else None
            if e:
                if touch:
                    e[1] = self.tick
                return e[0], pos
        return None, 0

    def put(self, tokens):
        """The spare page to copy the page that followed tokens into, or None if cached already or there is no spare page."""
        key = tuple(tokens)
        self.tick += 1
        if key in self.keys:
            self.keys[key][1] = self.tick
            return None
        if not self.free and self.keys:
            self.free.append(self.keys.pop(min(self.keys, key=lambda k: self.keys[k][1]))[0])
        if not self.free:
            return None
        self.ver += 1
        self.keys[key] = [self.free.pop(), self.tick]
        return self.keys[key][0]

    def check(self):
        used = [e[0] for e in self.keys.values()]
        assert sorted(self.free + used) == list(range(self.first, self.first + self.n)), "snapshot page leaked or twice owned"


class BoundedCache:
    """Prefix cache of a paged pack whose sequences also hold bounded state (window ring, recurrent state). That state is exact
    at one position, so an entry is the exact tokens it followed, the KV blocks that cover them (held by the entry) and a
    snapshot slot holding the bounded state; a hit shares the blocks and restores the snapshot. Snapshot slots are 0 .. n - 1."""

    def __init__(self, pool, n):
        self.pool, self.n, self.free, self.keys, self.tick = pool, n, list(range(n - 1, -1, -1)), {}, 0
        self.ver = 0   # bumped when the set of entries changes

    def match(self, tokens, touch=True):
        """(entry, pos) of the longest entry that is a prefix of tokens[:-1], else (None, 0)."""
        self.tick += touch
        for pos in sorted({len(k) for k in self.keys}, reverse=True):
            e = self.keys.get(tuple(tokens[:pos])) if pos < len(tokens) else None
            if e:
                if touch:
                    e[2] = self.tick
                return e, pos
        return None, 0

    def evict_one(self):
        k = min(self.keys, key=lambda k: self.keys[k][2])
        snap, blocks, _ = self.keys.pop(k)
        self.ver += 1
        for b in blocks:
            self.pool.decref(b)
        self.free.append(snap)

    def put(self, tokens, blocks):
        """The snapshot slot to save the state that followed tokens into, or None if cached already / no slot."""
        key = tuple(tokens)
        self.tick += 1
        if key in self.keys:
            self.keys[key][2] = self.tick
            return None
        if not self.free and self.keys:
            self.evict_one()
        if not self.free:
            return None
        for b in blocks:
            self.pool.incref(b)
        snap = self.free.pop()
        self.ver += 1
        self.keys[key] = [snap, list(blocks), self.tick]
        return snap

    def check(self):
        assert sorted(self.free + [e[0] for e in self.keys.values()]) == list(range(self.n)), "snapshot slot leaked or twice owned"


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
        every step, and a snapshot match is O(snapshots x tokens) (a radix's match is O(tokens / bs) and is not kept)."""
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
