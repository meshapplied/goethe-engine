"""Lockstep parallelism: R rank handles (one per device of a mesh group over any of its axes but dp, e.g. tp x ep) behind one Backend.

Every rank runs the identical Work in its own graph (the brazer runtime does the collectives inside it), so the engine sees one
backend: step / copy_blocks / release / commit / save_state / restore_state / warm_buckets / update_weights fan out to all ranks, each on its own thread (the only
thread that calls that handle, as with replicas), and rank 0's outputs come back (sampling is replicated on identical logits). Any
rank's error fails the call for all, after every rank has returned (no rank is left inside a collective); unless every rank refused or raised the
same RequestFault (nothing ran), the mesh is then dead, and says so as a DeviceFault (its engine stops, serve's /health turns 503) on that call and every one after.

The mesh blob is data handed to every rank's open (rank, blob): the runtime's opaque communicator id (NCCL unique id bytes), built once
per group (Mesh.groups) by Platform.mesh_id. gc_work is untouched.

consensus=True hashes each rank's sampled tokens (the argmax of a logits row, or the tokens it returned) per step and refuses a step
where ranks differ: a diverged rank would otherwise silently decode another sequence."""
import ctypes as C
import ctypes.util
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from ..core.errors import DeviceFault, Refused, RequestFault
from ..pack.manifest import MESH_AXES
from ..core.spec import caps_of


class MeshDivergence(DeviceFault):
    pass


def unique_id():
    """One ncclUniqueId (128 bytes) as 256 hex digits, from libnccl (the gc runtime does not export ncclGetUniqueId). Typed refusal without NCCL."""
    lib = None
    for n in filter(None, (ctypes.util.find_library("nccl"), "libnccl.so.2", "libnccl.so")):
        try:
            lib = C.CDLL(n)
            break
        except OSError:
            pass
    if lib is None:
        raise NotImplementedError("a lockstep mesh needs NCCL (libnccl not found): cannot make the communicator id")
    buf = C.create_string_buffer(128)
    if lib.ncclGetUniqueId(buf):
        raise RuntimeError("ncclGetUniqueId failed")
    return buf.raw.hex()


def rank_blob(groups, algo=None, proto=None):
    """The gcmesh blob of one rank (coll.h parse_mesh): head, optional algo / proto, then one `AXIS RANK RANKS ID` line per axis;
    groups: {axis: (rank in that axis's group, the group's size, its id as 256 hex digits)} (Mesh.groups with the ids)."""
    lines = []
    for a, (rank, ranks, uid) in sorted(groups.items()):
        if a not in MESH_AXES or a == "dp" or not 0 <= rank < ranks or not re.fullmatch(r"[0-9a-fA-F]{256}", uid):
            raise ValueError(f"mesh blob: axis {a!r} rank {rank} of {ranks}, id of {len(uid)} chars (want a mesh axis but dp and 256 hex digits)")
        lines.append(f"{a} {rank} {ranks} {uid.lower()}")
    if not lines:
        raise ValueError("mesh blob: no group")
    return "\n".join(["gcmesh 1"] + [f"{k} {v}" for k, v in (("algo", algo), ("proto", proto)) if v] + lines + [""]).encode()


class MeshBackend:
    READ = ("bucket", "stage", "m", "logprobs_out", "record")   # read from rank 0 (the ranks are copies of one program); nothing else is forwarded

    def __init__(self, ranks, consensus=False):
        if not ranks:
            raise ValueError("a mesh needs at least one rank")
        self.ranks, self.consensus, self.dead = list(ranks), consensus, None
        r0 = self.ranks[0]
        for i, r in enumerate(self.ranks[1:], 1):
            if (r.geometry, r.vocab_size, r.max_seqs) != (r0.geometry, r0.vocab_size, r0.max_seqs):
                raise ValueError(f"rank {i} disagrees with rank 0 on geometry / vocab / max_seqs")
        self.geometry, self.vocab_size, self.max_seqs = r0.geometry, r0.vocab_size, r0.max_seqs
        # one single-thread pool per rank: a handle is driven from one thread only (GcBackend.bind_thread)
        self.pools = [ThreadPoolExecutor(1, thread_name_prefix=f"rank-{i}", initializer=getattr(r, "bind_thread", None))
                      for i, r in enumerate(self.ranks)]
        self.caps = replace(caps_of(r0), async_step=False)   # step_begin / step_wait are not fanned out: the engine takes the synchronous step

    def _all(self, name, *args, **kw):
        """name(*args) on every rank in parallel; every rank's result in rank order; the first error after all have returned."""
        if self.dead is not None:
            raise DeviceFault(f"mesh is dead after: {self.dead!r}")
        fs = [p.submit(getattr(r, name), *args, **kw) for p, r in zip(self.pools, self.ranks)]
        res, errs = [], []
        for f in fs:
            try:
                res.append(f.result())
            except BaseException as e:   # wait for every rank first: none may be left inside a collective
                errs.append(e)
        if len(errs) == len(fs) and (all(isinstance(e, Refused) for e in errs) or all(isinstance(e, RequestFault) and e.sids == errs[0].sids for e in errs)):
            raise errs[0]   # every rank refused, or failed the same sequences, before it changed anything: the group is still one program
        if errs:
            self.dead = err = errs[0]
            raise err if isinstance(err, DeviceFault) else DeviceFault(f"mesh: a rank failed, the group is dead: {type(err).__name__}: {err}") from err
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

    # every mutator fans out to all ranks (the engine calls the optional ones only where caps, rank 0's, say the ranks have them)
    def copy_blocks(self, pairs):
        self._all("copy_blocks", pairs)

    def release(self, sid):
        if self.dead is None:   # a dead mesh holds nothing the engine can still free
            self._all("release", sid)

    def commit(self, sid, base, path):
        self._all("commit", sid, base, path)

    def save_state(self, sid, snap):
        self._all("save_state", sid, snap)

    def restore_state(self, snap, sid):
        self._all("restore_state", snap, sid)

    def warm_buckets(self, max_cols=None, dummy_block=0):
        self._all("warm_buckets", max_cols, dummy_block=dummy_block)

    def update_weights(self, weights):
        """Every rank swaps (each verifies before it copies); rank 0's sha256. Refused by every rank: nothing changed; by some: the ranks
        may now differ, so the mesh is dead, as after any rank error."""
        if not self.caps.update_weights:
            raise Refused("these ranks cannot update their weights in place")
        return self._all("update_weights", weights)[0]

    def close(self):
        for p, r in zip(self.pools, self.ranks):
            try:
                p.submit(getattr(r, "close", lambda: None)).result()
            finally:
                p.shutdown()


for _n in MeshBackend.READ:
    setattr(MeshBackend, _n, property(lambda self, _n=_n: getattr(self.ranks[0], _n)))
