"""Data parallel: N Engines (one per device, each a whole copy of the pack) behind the Engine surface.

Each replica steps on its own thread (the only thread that calls its backend: GcBackend.bind_thread asserts it; gc_step releases the
GIL, so the replicas overlap). add_request routes by the longest cached prefix (KVManager.hit, no LRU touch) among the
replicas not over their share of the load (ReplicaSet.route), then by least running+waiting; abort goes to the replica that holds the
request. step() hands back what the replicas produced."""
import queue
import threading


MEANS = ("spec_acceptance", "step_seconds")   # Engine.metrics keys that are levels of one replica, not counts

SLACK, SHARE = 4, 1.25   # a replica takes requests for its cached prefixes up to SLACK of them, or SHARE times the average load if that is more


class ReplicaSet:
    def __init__(self, engines):
        if not engines:
            raise ValueError("a ReplicaSet needs at least one engine")
        self.engines, self.out, self.err = list(engines), queue.Queue(), None
        self.busy, self.kick, self.stop = [False] * len(engines), [threading.Event() for _ in engines], False
        self.threads = [threading.Thread(target=self._run, args=(i,), daemon=True, name=f"replica-{i}") for i in range(len(engines))]
        for t in self.threads:
            t.start()

    def _run(self, i):
        e = self.engines[i]
        bind = getattr(e.backend, "bind_thread", None)
        if bind:
            bind()
        try:
            while not self.stop:
                self.busy[i] = True
                if e.has_work():
                    self.out.put(e.step())
                    self.busy[i] = False
                else:
                    self.busy[i] = False
                    self.kick[i].wait(0.05)
                    self.kick[i].clear()
        except BaseException as ex:   # the replica is gone: step() raises it, as a single Engine's step would
            self.err = ex
            self.out.put([])

    def _load(self, e):
        return len(e.sched.running) + len(e.sched.waiting) + len(e.inbox)

    def _hit(self, e, prompt):
        try:
            return e.kv.hit(prompt)
        except RuntimeError:   # the replica's thread changed its prefix tree mid-scan: no affinity this time
            return 0

    def route(self, prompt):
        """The replica index for prompt: most cached prompt tokens, then least loaded, then lowest index, of the replicas with room. Without
        the bound a prefix every request shares (a system prompt) sends them all to the first replica that cached it. A replica below the
        average always has room."""
        es, loads = self.engines, [self._load(e) for e in self.engines]
        room = max(min(SLACK, es[0].cfg.max_num_seqs), SHARE * (sum(loads) + 1) / len(es))
        return min((i for i, n in enumerate(loads) if n < room), key=lambda i: (-self._hit(es[i], prompt), loads[i], i))

    def add_request(self, rid, prompt, params=None, **kw):
        if any(rid in e.live for e in self.engines):
            raise ValueError(f"duplicate request id {rid}")
        i = self.route(prompt)
        self.engines[i].add_request(rid, prompt, params, **kw)
        self.kick[i].set()

    def abort(self, rid):
        for i, e in enumerate(self.engines):
            if rid in e.live:
                e.abort(rid)
                self.kick[i].set()

    def has_work(self):
        # order matters: a worker queues its outputs before it clears busy, so reading the queue last misses nothing
        return any(e.has_work() for e in self.engines) or any(self.busy) or not self.out.empty()

    def step(self, timeout=0.05):
        """The outputs the replicas produced since the last call (waits up to timeout for the first)."""
        res = []
        try:
            res += self.out.get(timeout=timeout)
            while True:
                res += self.out.get_nowait()
        except queue.Empty:
            pass
        if self.err is not None:
            raise self.err
        return res

    def generate(self, reqs):
        for i, (p, sp) in enumerate(reqs):
            self.add_request(i, p, sp)
        out = [dict() for _ in reqs]
        while self.has_work():
            for o in self.step():
                out[o.rid].setdefault(o.index, []).extend(o.token_ids)
        return [[v[k] for k in sorted(v)] for v in out]

    def metrics(self):
        ms = [e.metrics() for e in self.engines]
        out = {k: sum(m[k] for m in ms) for k in ms[0] if k not in MEANS}
        for k in MEANS:   # ratios and times: the mean of the replicas that have one
            v = [m[k] for m in ms if k in m]
            if v:
                out[k] = sum(v) / len(v)
        return out

    def check(self):
        for e in self.engines:
            e.check()

    def close(self):
        self.stop = True

    @property
    def grammar(self):
        return self.engines[0].grammar

    @grammar.setter
    def grammar(self, g):
        for e in self.engines:
            e.grammar = g

    @property
    def eos(self):
        return self.engines[0].eos

    @eos.setter
    def eos(self, s):
        for e in self.engines:
            e.eos = set(s)

    def __getattr__(self, name):   # backend, cfg, caps, numerics(), ...: the replicas are copies of one pack
        if name in ("engines", "err"):
            raise AttributeError(name)
        return getattr(self.engines[0], name)
