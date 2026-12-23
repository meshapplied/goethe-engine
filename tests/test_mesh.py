"""Tensor / expert parallel lockstep: R mock ranks behind a MeshBackend are one backend to the engine (and to ReplicaSet)."""
import math
from dataclasses import replace

import pytest

from conftest import FakeBackend
from goethe_engine.pack import manifest as PM
from goethe_engine import Config, Engine, SamplingParams as P, plugins as R
from goethe_engine.core.errors import DeviceFault, RequestFault
from goethe_engine.backends.mesh import MeshBackend, MeshDivergence
from goethe_engine.backends.replicas import ReplicaSet
from test_platforms import FAKE_DEV, fake, fake_pack  # noqa: F401  (fixture)


def mesh(n, cls=FakeBackend, **kw):
    return MeshBackend([cls(64, 4) for _ in range(n)], **kw)


def reqs():
    return [([(7 * i + j) % 50 + 1 for j in range(5 + i)], P(max_tokens=6)) for i in range(6)]


def gen(be):
    e = Engine(be, Config())
    for i, (p, sp) in enumerate(reqs()):
        e.add_request(i, p, sp)
    res = {}
    while e.has_work():
        for o in e.step():
            res.setdefault(o.rid, []).extend(o.token_ids)
    e.check()
    return res


def test_lockstep_ranks_equal_one_rank():
    one = gen(FakeBackend(64, 4))
    m = mesh(4, consensus=True)
    assert gen(m) == one
    assert all(r.steps == m.ranks[0].steps for r in m.ranks)   # identical Work on every rank
    assert all(r.released == m.ranks[0].released and r.released for r in m.ranks)
    m.close()


class Drift(FakeBackend):
    def step(self, work):
        out = super().step(work)
        return out.roll(1, -1)   # another argmax per row


def test_a_diverging_rank_is_refused_only_with_consensus():
    ok = MeshBackend([FakeBackend(64, 4), Drift(64, 4)])   # no digest: rank 0 answers
    assert gen(ok) == gen(FakeBackend(64, 4))
    bad = MeshBackend([FakeBackend(64, 4), FakeBackend(64, 4), Drift(64, 4)], consensus=True)
    e = Engine(bad, Config())
    e.add_request("x", [1, 2, 3], P(max_tokens=4))
    with pytest.raises(DeviceFault, match="ranks sampled different tokens"):   # the group is not trusted after: the engine stops (503)
        e.step()
    assert isinstance(bad.dead, MeshDivergence)
    with pytest.raises(DeviceFault, match="dead"):
        bad.copy_blocks([(1, 2)])


def test_one_rank_error_kills_the_mesh_and_stops_the_engine_after_all_ranks_returned():
    """A dead mesh fails every call after, so its engine stops (serve: /health 503) instead of failing each request it takes."""
    m = mesh(3)
    m.ranks[2].fail = True
    e = Engine(m, Config())
    e.add_request("x", [1, 2, 3], P(max_tokens=4))
    with pytest.raises(DeviceFault, match="boom"):
        e.step()
    assert len(m.ranks[0].steps) == len(m.ranks[1].steps) == 1   # the healthy ranks ran the step too


def test_copy_blocks_release_and_abort_fan_out():
    m = mesh(2)
    seen = []
    for r in m.ranks:
        r.copy_blocks = lambda pairs, r=r: seen.append((id(r), pairs))
    m.copy_blocks([(1, 2)])
    assert [p for _, p in seen] == [[(1, 2)]] * 2 and len({i for i, _ in seen}) == 2
    e = Engine(m, Config())
    e.add_request("a", [1, 2, 3, 4, 5], P(max_tokens=50))
    e.step()
    e.abort("a")
    while e.has_work():
        e.step()
    assert all(r.released and r.released == m.ranks[0].released for r in m.ranks)


def test_dp_x_tp_replicas_route_over_meshes():
    one = gen(FakeBackend(64, 4))
    rs = ReplicaSet([Engine(mesh(2, consensus=True), Config()) for _ in range(2)])
    out = rs.generate(reqs())
    assert {i: v[0] for i, v in enumerate(out)} == one
    assert sum(e.m["steps"] > 0 for e in rs.engines) == 2
    rs.check()


class RankBackend(FakeBackend):
    def __init__(self, pack, weights, *, mesh, model_type, rank=0, mesh_blob=None, trusted=None, **_):
        super().__init__(64, 4)
        self.mesh, self.rank, self.blob, self.device = mesh, rank, mesh_blob, mesh.devices[rank]


def blob(rank, n):
    return b"gcmesh 1\ntp %d 2 %s\n" % (rank, b"%0256d" % n)


def test_registry_opens_ranks_where_the_pack_declares_the_mesh(fake, tmp_path, key, mocklib, monkeypatch):  # noqa: F811
    ids = []
    monkeypatch.setitem(R.PLATFORMS, "fake", R.Platform(RankBackend, lambda i: dict(FAKE_DEV), lambda i: 1 << 40, lambda: True,
                                                        axes=frozenset({"tp", "ep"}), mesh_id=lambda p, m: ids.append(m) or "%0256d" % len(ids)))
    pack, w, _ = fake_pack(tmp_path, key, mocklib)
    t = (key.kid,)
    b = R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), trusted=t)
    assert isinstance(b, MeshBackend) and [(r.rank, r.blob, r.device) for r in b.ranks] == [(0, blob(0, 1), 0), (1, blob(1, 1), 1)]
    with pytest.raises(PM.PackError, match="no bucket for platform fake, mesh {'ep': 2}"):   # tp is declared, ep is not
        R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"ep": 2}), trusted=t)
    assert R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), mesh_blob="f" * 256, mesh_algo="Ring", mesh_proto="LL", trusted=t).ranks[1].blob == \
        b"gcmesh 1\nalgo Ring\nproto LL\ntp 1 2 " + b"f" * 256 + b"\n"
    with pytest.raises(ValueError, match="open_replicas"):
        R.open_backend(pack, w, mesh=R.Mesh((0, 1, 2, 3), {"dp": 2, "tp": 2}), trusted=t)
    g = R.open_replicas(pack, w, R.Mesh((0, 1, 2, 3), {"dp": 2, "tp": 2}), trusted=t)   # dp x tp: one communicator per replica
    assert [[r.device for r in x.ranks] for x in g] == [[0, 1], [2, 3]] and [x.ranks[0].blob for x in g] == [blob(0, 2), blob(0, 3)]
    with pytest.raises(NotImplementedError, match="not pp"):
        R.open_replicas(pack, w, R.Mesh((0, 1), {"pp": 2}), trusted=t)


def test_a_failed_rank_open_closes_the_others(fake, tmp_path, key, mocklib, monkeypatch):  # noqa: F811
    opened = []

    class Flaky(RankBackend):
        def __init__(self, *a, rank, **k):
            if rank == 1:
                raise RuntimeError("rank 1 open failed")
            super().__init__(*a, rank=rank, **k)
            opened.append(self)
            self.close = lambda: setattr(self, "closed", True)

    monkeypatch.setitem(R.PLATFORMS, "fake", R.Platform(Flaky, lambda i: dict(FAKE_DEV), lambda i: 1 << 40, lambda: True,
                                                        axes=frozenset({"tp", "ep"}), mesh_id=lambda p, m: "0" * 256))
    pack, w, _ = fake_pack(tmp_path, key, mocklib)
    with pytest.raises(RuntimeError, match="rank 1 open failed"):
        R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), trusted=(key.kid,))
    assert opened and all(o.closed for o in opened)


def test_cuda_refuses_what_it_cannot_declare_or_open():
    with pytest.raises(PM.PackError, match="unreadable"):
        R.open_backend("x.gcpack", [], mesh=R.Mesh((0, 1), {"tp": 2}), platform="cuda")
    with pytest.raises(NotImplementedError, match="not pp"):
        R.open_replicas("x.gcpack", [], R.Mesh((0, 1), {"pp": 2}), platform="cuda")


def test_each_rank_opens_with_its_own_blob(tmp_path, key, mocklib):
    import ctypes as C
    from conftest import toy_pack
    from goethe_engine.backends import mesh as M
    uid = "ab" * 128
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    from goethe_engine.backends.gc.backend import GcBackend
    bs = [GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2, rank=r, mesh_blob=M.rank_blob({"tp": (r, 2, uid)}, "Ring", "Simple")) for r in range(2)]
    for r, b in enumerate(bs):   # each open loads its own copy of the library: its record is that rank's
        b.L.gck_mock_mesh_blob.restype = C.c_char_p
        assert b.L.gck_mock_mesh_count() == 1
        assert b.L.gck_mock_mesh_blob(0) == f"gcmesh 1\nalgo Ring\nproto Simple\ntp {r} 2 {uid}\n".encode()
    for b in bs:
        b.close()
    solo = GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)   # a non-mesh open records nothing
    assert solo.L.gck_mock_mesh_count() == 0
    solo.close()


def test_rank_blob_is_checked():
    from goethe_engine.backends import mesh as M
    assert M.rank_blob({"tp": (2, 3, "1" * 256), "ep": (1, 4, "0" * 256)}).decode().splitlines() == \
        ["gcmesh 1", "ep 1 4 " + "0" * 256, "tp 2 3 " + "1" * 256]   # one line per axis, sorted
    for bad in ({"tp": (2, 2, "0" * 256)}, {"tp": (0, 2, "0" * 255)}, {"dp": (0, 2, "0" * 256)}, {"xx": (0, 2, "0" * 256)}, {}):
        with pytest.raises(ValueError):
            M.rank_blob(bad)


def test_no_nccl_is_a_typed_refusal(monkeypatch):
    from goethe_engine.backends import mesh as M
    monkeypatch.setattr(M.C, "CDLL", lambda n: (_ for _ in ()).throw(OSError(n)))
    with pytest.raises(NotImplementedError, match="NCCL"):
        M.unique_id()


def test_model_opens_a_tp_mesh_in_lockstep(fake, tmp_path, key, mocklib, monkeypatch):  # noqa: F811
    from goethe_engine import api
    ids = []
    monkeypatch.setitem(R.PLATFORMS, "fake", R.Platform(RankBackend, lambda i: dict(FAKE_DEV), lambda i: 1 << 40, lambda: True,
                                                        axes=frozenset({"tp", "ep"}), mesh_id=lambda p, m: ids.append(m) or "%0256d" % len(ids)))
    pack, w, _ = fake_pack(tmp_path, key, mocklib)
    m = api.Model(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), platform="fake", trusted=(key.kid,))
    be = m.backend
    assert isinstance(be, MeshBackend) and ids == [R.Mesh((0, 1), {"tp": 2})]   # one id for the group
    assert [(r.rank, r.device, r.blob) for r in be.ranks] == [(0, 0, blob(0, 1)), (1, 1, blob(1, 1))]
    out = m.generate([[1, 2, 3], [4, 5]], 5)
    assert all(len(o) == 5 for o in out) and be.ranks[0].steps and be.ranks[0].steps == be.ranks[1].steps   # the same Work on both ranks
    m.backend.close()
    with pytest.raises(ValueError, match="span 2 devices, 1 given"):   # fewer devices than ranks
        R.Mesh((0,), {"tp": 2})
    with pytest.raises(PM.PackError, match="no bucket for platform fake, mesh {'tp': 4}"):   # the pack has no rank programs of this mesh
        api.Model(pack, w, mesh=R.Mesh((0, 1, 2, 3), {"tp": 4}), platform="fake", trusted=(key.kid,))
    with pytest.raises(PM.PackError, match="mesh or device"):
        api.Model(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), device=1, platform="fake", trusted=(key.kid,))


def test_a_runtime_that_does_not_slice_weights_is_refused(tmp_path, key, mocklib, monkeypatch):
    from conftest import toy_pack
    from goethe_engine.backends.gc import abi as GA, backend as GB
    from goethe_engine.backends import mesh as M
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    real = GA.bind
    def old(path):
        L = real(path)
        L.gc_abi_version = lambda: 1 << 16 | 8   # a 1.8 runtime reads the blob but loads whole weights
        return L
    monkeypatch.setattr(GA, "bind", old)
    with pytest.raises(PM.PackError, match="slice"):
        GB.GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2, rank=0, mesh_blob=M.rank_blob({"tp": (0, 2, "0" * 256)}))


def test_serve_tp_flag_is_a_mesh():
    from goethe_engine.serve import cli as SC
    assert SC.mesh_of({"tp": 2}, dp=1, device=-1) == R.Mesh((0, 1), {"tp": 2})
    assert SC.mesh_of({"tp": 2}, dp=2, device=-1, replica=1) == R.Mesh((2, 3), {"tp": 2})
    assert SC.mesh_of({"tp": 1, "ep": 1}, dp=1, device=3) == R.Mesh.single(3)
    assert SC.mesh_of({"tp": 3, "ep": 2}, dp=2, device=-1, replica=1).devices == tuple(range(6, 12))
    a = SC.parser().parse_args(["--pack", "p", "--weights", "w", "--tp", "4", "--ep", "2"])
    assert {k: getattr(a, k) for k in SC.RANK_AXES} == {"tp": 4, "pp": 1, "ep": 2, "sp": 1}


def test_groups_is_the_collective_plan():
    m = R.Mesh(tuple(range(12)), {"tp": 3, "ep": 2, "pp": 2})   # sorted axes ep, pp, tp: tp fastest
    assert m.groups(0) == {"ep": (0, 0, 2), "pp": (0, 0, 2), "tp": (0, 0, 3)}
    assert m.groups(7) == {"ep": (1, 1, 2), "pp": (4, 0, 2), "tp": (2, 1, 3)}   # 7 = ep 1, pp 0, tp 1; pp group = ep * 3 + tp
    assert R.Mesh((5,), {"tp": 1}).groups(0) == {}


def parse(blob):
    """What coll.h parse_mesh reads: {axis: (rank, ranks, id)} after the head line."""
    head, *lines = blob.decode().split("\n")[:-1]
    assert head == "gcmesh 1"
    return {a: (int(r), int(n), uid) for a, r, n, uid in (ln.split() for ln in lines)}


def lockstep(monkeypatch, ids):
    monkeypatch.setitem(R.PLATFORMS, "fake", R.Platform(RankBackend, lambda i: dict(FAKE_DEV), lambda i: 1 << 40, lambda: True,
                                                        axes=frozenset({"tp", "ep"}), mesh_id=lambda p, m: ids.append(m) or "%0256d" % len(ids)))


def check_groups(be, mesh):
    """Every group a fake runtime would join is consistent: one id per group, its members are the ranks sharing every other
    coordinate, ranks 0 .. n-1 once each, no id shared across groups."""
    seen = {}
    for r, x in enumerate(be.ranks):
        for a, (i, n, uid) in parse(x.blob).items():
            g, i2, n2 = mesh.groups(r)[a]
            assert (i, n) == (i2, n2) == (i, mesh.axes[a])
            seen.setdefault(uid, set()).add((a, g, i))
    for members in seen.values():
        assert len({(a, g) for a, g, _ in members}) == 1 and sorted(i for *_, i in members) == list(range(len(members)))
    return seen


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8])
def test_tp_of_any_size_opens_n_ranks_in_lockstep(fake, tmp_path, key, mocklib, monkeypatch, n):  # noqa: F811
    from test_platforms import fake_pack as fp
    ids = []
    lockstep(monkeypatch, ids)
    pack, w, _ = fp(tmp_path, key, mocklib, meshes=({"tp": n},) if n > 1 else ())
    mesh = R.Mesh(tuple(range(10, 10 + n)), {"tp": n})
    be = R.open_backend(pack, w, mesh=mesh, trusted=(key.kid,))
    if n == 1:   # no axis above 1: the plain one-device backend, no group, no id
        assert isinstance(be, RankBackend) and be.device == 10 and be.blob is None and ids == []
        return
    assert isinstance(be, MeshBackend) and len(ids) == 1 and [r.device for r in be.ranks] == list(mesh.devices)
    assert len(check_groups(be, mesh)) == 1
    assert gen(be) == gen(FakeBackend(64, 4)) and all(r.steps == be.ranks[0].steps for r in be.ranks)
    be.close()


def test_tp_x_ep_opens_one_communicator_per_group(fake, tmp_path, key, mocklib, monkeypatch):  # noqa: F811
    from test_platforms import fake_pack as fp
    ids = []
    lockstep(monkeypatch, ids)
    pack, w, _ = fp(tmp_path, key, mocklib, meshes=({"tp": 4, "ep": 2},))
    mesh = R.Mesh(tuple(range(8)), {"tp": 4, "ep": 2})
    be = R.open_backend(pack, w, mesh=mesh, trusted=(key.kid,), consensus=True)
    assert len(be.ranks) == 8 and len(ids) == 2 + 4   # 2 tp groups of 4, 4 ep groups of 2
    seen = check_groups(be, mesh)
    assert sorted(len(v) for v in seen.values()) == [2, 2, 2, 2, 4, 4]
    assert parse(be.ranks[5].blob) == {"ep": (1, 2, "%0256d" % 2), "tp": (1, 4, "%0256d" % 6)}   # rank 5 = ep 1, tp 1; ids in (axis, group) order
    assert gen(be) == gen(FakeBackend(64, 4))
    with pytest.raises(ValueError, match="6 groups"):   # one explicit id cannot name six communicators
        R.open_backend(pack, w, mesh=mesh, trusted=(key.kid,), mesh_blob="0" * 256)
    g = R.open_replicas(pack, w, R.Mesh(tuple(range(16)), {"dp": 2, "tp": 4, "ep": 2}), trusted=(key.kid,))   # dp x tp x ep
    assert [[r.device for r in x.ranks] for x in g] == [list(range(8)), list(range(8, 16))] and len(ids) == 6 * 3
    for x in [be] + g:
        x.close()


@pytest.mark.parametrize("axes", [{"pp": 2}, {"sp": 3}, {"tp": 2, "pp": 2}, {"ep": 2, "sp": 2}])
def test_an_axis_the_platform_cannot_run_is_refused_typed_before_any_open(monkeypatch, axes):
    ids = []
    lockstep(monkeypatch, ids)
    mesh = R.Mesh(tuple(range(math.prod(axes.values()))), axes)
    with pytest.raises(NotImplementedError, match="not " + " ".join(sorted(set(axes) - {"tp", "ep"}))):
        R.open_backend("x.gcpack", [], mesh=mesh, platform="fake")
    monkeypatch.setitem(R.PLATFORMS, "axisless", replace(R.PLATFORMS["fake"], axes=frozenset()))
    with pytest.raises(NotImplementedError, match="runs no parallel axes"):
        R.open_backend(None, [], mesh=R.Mesh((0, 1), {"tp": 2}), platform="axisless")
    assert ids == []


def test_a_weight_update_reaches_every_rank():
    """critic-3 1.2 (repro e2): a mutator the mesh does not fan out never reaches rank 0 alone."""
    from goethe_engine.backends.ref import RefModel, TorchBackend
    new = {k: t.clone() for k, t in RefModel(seed=1).state().items()}
    mb = MeshBackend([TorchBackend(RefModel(seed=0), 64, 4) for _ in range(2)], consensus=True)
    e = Engine(mb, Config(max_model_len=64), mode=R.open_mode("rl"))
    bad = e.update_weights({"emb": new["emb"]})   # refused by every rank before any copied: the group lives on
    e.step()
    from goethe_engine.core.errors import Refused
    with pytest.raises(Refused):
        bad.result(1)
    assert mb.dead is None
    job = e.update_weights(new)
    e.step()
    assert job.result(1)["version"] == 1 and all(r.m.emb.equal(new["emb"]) for r in mb.ranks)
    e.add_request("a", [1, 2, 3], P(max_tokens=8, temperature=1.0, seed=1))
    while e.has_work():
        e.step()   # MeshDivergence if one rank kept the old weights


def test_a_mesh_forwards_only_what_it_names():
    mb = mesh(2)
    assert (mb.geometry, mb.vocab_size, mb.max_seqs) == (mb.ranks[0].geometry, mb.ranks[0].vocab_size, mb.ranks[0].max_seqs)
    mb.ranks[0].poke = lambda: None   # a name a rank grows later is not the mesh's until it is named there
    with pytest.raises(AttributeError):
        mb.poke
    assert not hasattr(MeshBackend, "__getattr__")


class Own(FakeBackend):   # sequence 1's own input does not run (seq2seq raises exactly this); nothing ran
    def step(self, work):
        if any(w.sid == 1 for w in work):
            raise RequestFault("its audio does not encode", [1])
        return super().step(work)


def test_the_same_request_fault_on_every_rank_fails_that_request_and_the_mesh_lives():
    """critic-4 e2 b: the port's RequestFault contract answered the same way by one handle and a mesh of 2."""
    def run(be):
        e = Engine(be, Config(max_model_len=64))
        e.add_request("bad", [1, 2, 3], P(max_tokens=4))
        e.add_request("good", [4, 5, 6], P(max_tokens=4))
        outs = []
        while e.has_work():
            outs += e.step()
        return sorted((o.rid, o.finish_reason) for o in outs if o.finished)
    m = mesh(2, Own)
    assert run(m) == run(Own(64, 4)) == [("bad", "error"), ("good", "length")]
    assert m.dead is None
    m.ranks[1].step = lambda work: (_ for _ in ()).throw(RequestFault("other", [0]))   # ranks that disagree on the fault: the group is dead
    with pytest.raises(DeviceFault):
        m.step([type("W", (), {"sid": 0})()])
    m.close()
