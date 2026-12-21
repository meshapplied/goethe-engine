"""Tensor / expert parallel lockstep: R rank handles (one per device of a tp x ep group) behind one Backend.

Every rank runs the identical Work in its own graph (the brazer runtime does the collectives inside it), so the engine sees one
backend: step / copy_blocks / release / commit / save_state / restore_state fan out to all ranks, each on its own thread (the only
thread that calls that handle, as with replicas), and rank 0's outputs come back (sampling is replicated on identical logits). Any
rank's error fails the call for all, after every rank has returned (no rank is left inside a collective); the mesh is then dead.

The mesh blob is data handed to every rank's open (rank, blob): the runtime's opaque communicator id (NCCL unique id bytes), built once
per group by Platform.mesh_id. gc_work is untouched.

consensus=True hashes each rank's sampled tokens (the argmax of a logits row, or the tokens it returned) per step and refuses a step
where ranks differ: a diverged rank would otherwise silently decode another sequence."""
import hashlib
from concurrent.futures import ThreadPoolExecutor


class MeshDivergence(RuntimeError):
    pass


class MeshBackend:
    def __init__(self, ranks, consensus=False):
        if not ranks:
            raise ValueError("a mesh needs at least one rank")
        self.ranks, self.consensus, self.dead = list(ranks), consensus, None
        r0 = self.ranks[0]
        for i, r in enumerate(self.ranks[1:], 1):
            if (r.geometry, r.vocab_size, r.max_seqs) != (r0.geometry, r0.vocab_size, r0.max_seqs):
                raise ValueError(f"rank {i} disagrees with rank 0 on geometry / vocab / max_seqs")
        # one single-thread pool per rank: a handle is driven from one thread only (GcBackend.bind_thread)
        self.pools = [ThreadPoolExecutor(1, thread_name_prefix=f"rank-{i}", initializer=getattr(r, "bind_thread", None))
                      for i, r in enumerate(self.ranks)]
        self.async_step = False   # step_begin / step_wait are not fanned out: the engine takes the synchronous step
        for name in ("commit", "save_state", "restore_state"):   # optional Backend methods, present when the ranks have them
            if hasattr(r0, name):
                setattr(self, name, lambda *a, _n=name: self._all(_n, *a)[0])

    def _all(self, name, *args):
        """name(*args) on every rank in parallel; every rank's result in rank order; the first error after all have returned."""
        if self.dead is not None:
            raise RuntimeError(f"mesh is dead after: {self.dead!r}")
        fs = [p.submit(getattr(r, name), *args) for p, r in zip(self.pools, self.ranks)]
        res, err = [], None
        for f in fs:
            try:
                res.append(f.result())
            except BaseException as e:   # wait for every rank first: none may be left inside a collective
                err = err or e
        if err is not None:
            self.dead = err
            raise err
        return res

    @staticmethod
    def _tokens(out):
        rows = out[0] if isinstance(out, tuple) else out
        if isinstance(rows, list):
            return rows
        return rows.argmax(-1).tolist() if len(rows) else []

    def step(self, work):
        outs = self._all("step", work)
        if self.consensus:
            ds = {hashlib.sha256(repr(self._tokens(o)).encode()).digest() for o in outs}
            if len(ds) > 1:
                self.dead = MeshDivergence("ranks sampled different tokens")
                raise self.dead
        return outs[0]

    def copy_blocks(self, pairs):
        self._all("copy_blocks", pairs)

    def release(self, sid):
        if self.dead is None:   # a dead mesh holds nothing the engine can still free
            self._all("release", sid)

    def close(self):
        for p, r in zip(self.pools, self.ranks):
            try:
                p.submit(getattr(r, "close", lambda: None)).result()
            finally:
                p.shutdown()

    def __getattr__(self, name):   # geometry, vocab_size, caps, spec_width, bucket, ...: the ranks are copies of one program
        if name in ("ranks", "pools", "dead"):
            raise AttributeError(name)
        return getattr(self.ranks[0], name)
