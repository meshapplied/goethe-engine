"""Continuous batching with chunked prefill, preemption by recompute and cache-aware admission.

Budgeted mixed steps follow vLLM v1 core/sched/scheduler.py (running first, preempt the lowest priority on pressure,
admit waiting only if nothing was preempted); the waiting order follows SGLang schedule_policy.py (longest prefix
match, in-batch prefix deferral). A step item is a prefill chunk, a decode, or a verify (decode plus a draft tree)."""
from dataclasses import dataclass
from operator import attrgetter

from .kv import KVManager
from .spec import Tree, as_tree

_KEY = attrgetter("key")
_EMPTY_TREE = Tree([], [])


@dataclass
class Config:
    max_num_seqs: int | None = None  # None: the backend's capability (its lanes; 1 on a linear stream)
    max_num_batched_tokens: int = 2048
    long_prefill_token_threshold: int | None = None  # None: uncapped up to max_num_batched_tokens; int: cap one long prompt's chunk per step
    max_model_len: int = 4096
    policy: str = "lpm"  # "fcfs" | "lpm"
    prefix_cache: bool | None = None  # None: on where the backend can share KV pages (paged, no recurrent state), else off
    spec_k: int = 0
    spec_off: frozenset | None = None  # active batch sizes at which a pair's decodes run without rounds; None: the backend's (spec.rounds_off)
    kv_dtype: str = "f16"  # api.Model sets the backend's: the pinned kv, or with kv=auto the selected bucket's (fp8 or fp4_e4m3_b16 when the pack has no f16)

    def __post_init__(self):
        t = self.long_prefill_token_threshold
        if t is not None and (isinstance(t, bool) or not isinstance(t, int) or t < 1 or t > self.max_num_batched_tokens):
            raise ValueError(f"long_prefill_token_threshold must be an integer in 1..{self.max_num_batched_tokens}")


class Sequence:
    __slots__ = ("sid", "rid", "index", "params", "seed", "grammar", "tokens", "nprompt", "arrival", "limit",
                 "stop_len", "key", "blocks", "blocks_ver", "computed", "tpages", "restore", "hit", "prefilled",
                 "pbase", "preemptions", "preempted", "forks", "finished", "compiled", "plp", "gate", "probe")

    def __init__(self, sid, rid, index, prompt, params, arrival, seed, grammar, limit):
        self.sid, self.rid, self.index, self.params, self.seed, self.grammar = sid, rid, index, params, seed, grammar
        self.gate = None   # params.grammar_after: the matcher held back until that token is sampled (grammar None until then)
        if grammar is not None and params.grammar_after is not None:
            self.grammar, self.gate = None, grammar
        self.tokens, self.nprompt, self.arrival, self.limit = list(prompt), len(prompt), arrival, limit
        self.stop_len = self.nprompt + limit
        self.key = (params.priority, arrival)
        self.blocks, self.blocks_ver, self.computed, self.tpages = [], 0, 0, 0
        self.restore = None  # snapshot page to copy into the sequence's page when it gets one (page packs)
        self.hit = None  # prompt tokens served by the prefix cache at first admission
        self.pbase = 0  # where the canonical prefill chunk grid starts: position 0, or the cached prefix end
        self.prefilled = 0  # rows computed for the prompt, recompute included
        self.preemptions, self.preempted = 0, []
        self.forks = params.n - 1 if index == 0 else 0
        self.finished = None
        self.compiled = None
        self.plp = None if params.prompt_logprobs is None else []   # (log-probability, top) of prompt tokens 1 .. nprompt - 1 so far
        self.probe = None  # ((cache version, tokens), prompt tokens a snapshot cache would serve): KVManager.probe

    @property
    def nout(self):
        return len(self.tokens) - self.nprompt


@dataclass(slots=True)
class Item:
    seq: Sequence
    n: int
    tree: Tree  # drafts after the anchor (decodes only)
    spec: bool = False

    @property
    def tokens(self):
        s, tt = self.seq, self.tree.tokens
        if not tt:
            return [s.tokens[s.computed]] if self.n == 1 else s.tokens[s.computed:s.computed + self.n]
        return s.tokens[s.computed:s.computed + self.n - len(tt)] + tt

    @property
    def want(self):
        s, nt = self.seq, len(self.tree.tokens)
        want = nt + 1 if s.computed + self.n - nt >= len(s.tokens) else 0
        return want if s.plp is None else self.prompt_rows + want

    @property
    def prompt_rows(self):
        """Rows of this chunk wanted before its sampled one for prompt_logprobs: each that predicts a prompt token not yet scored."""
        s = self.seq
        return 0 if s.plp is None else max(0, min(s.computed + self.n, s.nprompt - 1) - max(s.computed, len(s.plp)))

    @property
    def parents(self):
        t = self.tree
        return None if not t.parents or t.is_chain else [-1] + t.parents


def strict(s):
    """Rejection acceptance at temperature > 0: drafts change the sampled tokens, so a tree is never cut by budget or
    pool pressure, and a recompute chunk stops before the anchor (the token after it comes from a verify, as before)."""
    return s.params.accept == "rejection" and s.params.temperature > 0


def plain(s):
    """A row the runtime cannot run as a speculative round (rt.cu: a round is device picks, no bitmask): a grammar, or a parameter only the
    host sampler or a device row applies. It runs as a plain row beside the rounds."""
    return s.grammar is not None or bool(s.params.host_params)


PLP_BYTES = 64 << 20   # host bytes of prompt_logprobs rows (float32 x vocab) one sequence brings back per step


def chunk(s, need, snaps=False, vocab=1 << 30, cap=None):
    """Tokens of the next chunk: a page pack's prompt stops where its state is snapshotted (its checkpoint, else before its last token); a
    prompt still scored for prompt_logprobs takes at most PLP_BYTES of rows; cap bounds a long prefill chunk so other sequences share the step."""
    if cap is not None and need > cap:
        need = cap
    if s.plp is not None and len(s.plp) < s.nprompt - 1:
        need = min(need, max(1, PLP_BYTES // (4 * vocab)))
    if snaps and s.computed < (p := s.params.checkpoint or s.nprompt - 1) < s.computed + need:
        return p - s.computed
    return need - 1 if need > 1 and s.nout and strict(s) else need


class Scheduler:
    def __init__(self, cfg, kv: KVManager, drafter=None, spec_round=False, vocab=1 << 30, spec_width=1, prefill_rows=None, prefill_invariant=False):
        self.cfg, self.kv, self.drafter, self.spec_round, self.vocab = cfg, kv, drafter, spec_round, vocab
        self.spec_width = max(1, spec_width)
        self.waiting, self.running = [], []
        self._running_unsorted = False
        self.preemptions = 0
        self.debt = False   # a prefill had demand and got no row last step
        # Reproducible prefill: unless the backend's prefill is row-invariant, a prefill chunk ends at a multiple of the prefill bucket's rows
        # from its grid start and runs alone in its step (whole steps alternate with the decodes').
        self.isolate, self.grid = not prefill_invariant, max(1, min(prefill_rows or cfg.max_num_batched_tokens, cfg.max_num_batched_tokens))

    def add(self, seq):
        self.waiting.append(seq)

    def start(self, seq):
        """Admission and forks append in step order; restore priority order at the start of the next schedule."""
        if self.running and self.running[-1].key > seq.key:
            self._running_unsorted = True
        self.running.append(seq)

    def remove(self, seq):
        """Drop a sequence from the queues and free its blocks."""
        for q in (self.waiting, self.running):
            if seq in q:
                q.remove(seq)
        self.kv.release(seq)

    def _preempt(self, seq):
        self.running.remove(seq)
        self.kv.release(seq)
        seq.preemptions += 1
        self.preemptions += 1
        self.preempted.append(seq.sid)
        self.waiting.append(seq)

    def _order(self):
        if self.cfg.policy == "fcfs" or len(self.waiting) > 128:
            return sorted(self.waiting, key=_KEY)
        hit = {s.sid: self.kv.probe(s) for s in self.waiting}
        return sorted(self.waiting, key=lambda s: (s.params.priority, -hit[s.sid], s.arrival))

    def blocked(self):
        """The waiting sequence the last schedule had no blocks for, when it ran nothing: the one it preempted, else the first in line."""
        return next((s for s in self.waiting if s.sid in self.preempted), None) or self._order()[0]

    def _chain(self, tokens, npages):
        bs, h, out = self.kv.bs, 0, []
        for i in range(npages):
            h = hash((h, tuple(tokens[i * bs:(i + 1) * bs])))
            out.append(h)
        return out

    def schedule(self):
        """(items, copies): O(running) time and space in steady decode, plus KV work and sorting on membership changes."""
        r = self._schedule()
        if self.isolate and not r[0] and not self.preempted and self.debt and any(len(s.tokens) - s.computed == 1 and s.nout for s in self.running):
            return self._schedule(True)   # the owed prefill step ran nothing (no seat, no blocks): the decodes do not starve for it
        return r

    def _align(self, s, n):
        return min(n, self.grid - (s.computed - s.pbase) % self.grid) if self.isolate and n > 1 else n

    def _schedule(self, decode_only=False):
        cfg, kv = self.cfg, self.kv
        budget, items, copies, preempted = cfg.max_num_batched_tokens, [], [], False
        self.preempted = []
        running = self.running
        if self._running_unsorted:
            running.sort(key=_KEY)
            self._running_unsorted = False
        trees, self.invalid = None, 0
        # Decode first: every decode owns a row before any draft or prefill chunk; a prefill that got no row last step
        # (its debt) is owed one now, so under any load it waits one step and a decode misses one step in a row, at most.
        decs = [s for s in running if len(s.tokens) - s.computed == 1 and s.nout]   # a prompt's last row is prefill
        pdemand = len(decs) < len(running) or bool(self.waiting and len(running) < cfg.max_num_seqs)
        mode = None   # mixed; isolated: "p" one prefill chunk alone, "d" decodes alone
        if self.isolate:
            mode = "d" if decode_only or not pdemand or (decs and not self.debt) else "p"
            if mode == "p":
                decs = []
        left, allow, prows = budget - bool(self.debt and pdemand), {}, 0
        for s in decs:
            allow[s.sid] = a = min(left, 1)
            left -= a
        hold = sum(allow.values())   # rows the decodes not yet reached keep; prefill chunks take the rest
        if self.drafter and cfg.spec_k and not self.spec_round:
            dec = []   # only the sequences whose drafts the budget will verify: a draft costs the drafter's reads, so none is wasted
            tree = getattr(self.drafter, "needs", {}).get("tree", True)   # a tree holds spec_k nodes at any depth; a chain, what is left of the limit
            for j, s in enumerate(decs):
                k = min(cfg.spec_k, s.limit - s.nout - 1) if not tree else cfg.spec_k if s.limit - s.nout > 1 else 0
                if not allow[s.sid] or k < 1:
                    continue
                if strict(s):   # a strict tree is never cut: it runs whole, taking the rows of the last decodes, or waits
                    last = [d for d in reversed(decs[j + 1:]) if allow[d.sid]]
                    if left + len(last) < k:
                        left, allow[s.sid], hold = left + 1, 0, hold - 1
                        continue
                    while left < k:
                        allow[last.pop(0).sid] = 0
                        left, hold = left + 1, hold - 1
                allow[s.sid] += (e := min(left, k))
                left, hold = left - e, hold + e
                if e:
                    dec.append(s)
            if dec:
                trees = {}
                for s, t in zip(dec, self.drafter.propose(dec, cfg.spec_k)):
                    t = as_tree(t)
                    if not t.ok(self.vocab):
                        self.invalid += 1
                        continue
                    trees[s.sid] = t.fit(cfg.spec_k, s.limit - s.nout - 1)
        snaps, cap = bool(kv.snaps), cfg.long_prefill_token_threshold
        i, empty, spec_round = 0, _EMPTY_TREE, self.spec_round and len(running) not in (cfg.spec_off or ())
        reserve = kv.reserve
        while i < len(running) and budget > 0:
            s = running[i]
            rem = len(s.tokens) - s.computed
            if mode == "d" and not (rem == 1 and s.nout):
                i += 1
                continue
            if rem == 1 and s.nout:
                a = allow.pop(s.sid, 0)
                hold -= a
                lim = min(a, budget)
            else:
                lim = budget - hold
            if lim < 1:
                i += 1
                continue
            need = self._align(s, chunk(s, rem, snaps, self.vocab, cap)) if rem > 1 else rem
            t = trees.get(s.sid, empty) if trees else empty
            nt = len(t.tokens)
            n = need + nt
            if n > lim:
                if nt:
                    if strict(s):
                        i += 1
                        continue
                    t = t.cut(lim - need)
                    nt = len(t.tokens)
                n = lim
            spec = spec_round and rem == 1 and s.computed + self.spec_width <= cfg.max_model_len and not plain(s)
            res_n = self.spec_width if spec else n
            while (pairs := reserve(s, s.computed + res_n)) is None:
                if nt and not strict(s):
                    t, nt, n = empty, 0, need if need < lim else lim
                    res_n = n
                    continue
                if spec:
                    spec, res_n = False, n
                    continue
                victim = running[-1]
                hold -= allow.pop(victim.sid, 0)
                self._preempt(victim)
                preempted = True
                if victim is s:
                    break
            if pairs is None:
                continue
            if pairs:
                copies += pairs
            items.append(Item(s, n, t, spec))
            budget -= n
            prows += 0 if rem == 1 and s.nout else n
            i += 1
            if mode == "p":
                budget = 0
        if preempted:
            return items, copies
        if not self.waiting or mode == "d":
            self.debt = pdemand and not prows
            return items, copies
        seen = set()
        for s in self._order():
            if budget <= 0 or len(running) >= cfg.max_num_seqs:
                break
            if len(running) + s.params.n > cfg.max_num_seqs:
                continue
            if cfg.policy == "lpm" and kv.cache and kv.hit(s.tokens) < 32:
                lead = 0
                for h in self._chain(s.tokens, (len(s.tokens) - 1) // kv.bs):
                    if h not in seen:
                        break
                    lead += 1
                if lead * kv.bs >= 32:
                    continue
            kv.attach(s)
            s.pbase = s.computed
            need = len(s.tokens) - s.computed
            n = min(self._align(s, chunk(s, need, snaps, self.vocab, cap)) if need > 1 else need, budget)
            if need == 1 and strict(s) and s.nout:
                n = 0  # the anchor alone: next step's decode carries its drafts
            pairs = reserve(s, s.computed + n)
            if pairs is None:
                kv.release(s)
                break
            if s.hit is None:
                s.hit = s.computed
            if pairs:
                copies += pairs
            seen.update(self._chain(s.tokens, (s.computed + n) // kv.bs))
            self.waiting.remove(s)
            self.start(s)
            if n:
                items.append(Item(s, n, empty))
            budget -= n
            prows += n
            if mode == "p" and n:
                break
        self.debt = pdemand and not prows
        return items, copies
