"""Tensor / expert parallel lockstep: R mock ranks behind a MeshBackend are one backend to the engine (and to ReplicaSet)."""
import pytest

from conftest import FakeBackend
from goethe_engine import Config, Engine, SamplingParams as P, pack as PK, registry as R
from goethe_engine.mesh import MeshBackend, MeshDivergence
from goethe_engine.replicas import ReplicaSet
from test_platforms import FAKE_DEV, fake, fake_pack  # noqa: F401  (fixture)


def mesh(n, cls=FakeBackend, **kw):
    return MeshBackend([cls(64, 4) for _ in range(n)], **kw)


def reqs():
    return [([(7 * i + j) % 50 + 1 for j in range(5 + i)], P(max_tokens=6)) for i in range(6)]


def gen(be):
    e = Engine(be, Config())
    out = []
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
    outs = e.step()   # the engine turns the refused step into an error finish for its sequences
    assert [o.finish_reason for o in outs if o.finished] == ["error"] and "MeshDivergence" in outs[-1].error
    assert isinstance(bad.dead, MeshDivergence)
    with pytest.raises(RuntimeError, match="dead"):   # the group is not trusted after
        bad.copy_blocks([(1, 2)])


def test_one_rank_error_fails_every_call_after_all_ranks_returned():
    m = mesh(3)
    m.ranks[2].fail = True
    e = Engine(m, Config())
    e.add_request("x", [1, 2, 3], P(max_tokens=4))
    outs = e.step()
    assert [o.finish_reason for o in outs if o.finished] == ["error"] and "boom" in outs[-1].error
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


def test_registry_opens_ranks_where_the_pack_declares_the_mesh(fake, tmp_path, key, mocklib, monkeypatch):  # noqa: F811
    ids = []
    monkeypatch.setitem(R.PLATFORMS, "fake", R.Platform(RankBackend, lambda i: dict(FAKE_DEV), lambda i: 1 << 40, lambda: True,
                                                        max_devices=2, lockstep=True, mesh_id=lambda p, m: ids.append(m) or b"id-%d" % len(ids)))
    pack, w, _ = fake_pack(tmp_path, key, mocklib)
    t = (key.kid,)
    b = R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), trusted=t)
    assert isinstance(b, MeshBackend) and [(r.rank, r.blob, r.device) for r in b.ranks] == [(0, b"id-1", 0), (1, b"id-1", 1)]
    with pytest.raises(PK.PackError, match="no bucket for platform fake, mesh {'ep': 2}"):   # tp is declared, ep is not
        R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"ep": 2}), trusted=t)
    assert R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), mesh_blob=b"mine", trusted=t).ranks[1].blob == b"mine"
    with pytest.raises(ValueError, match="open_replicas"):
        R.open_backend(pack, w, mesh=R.Mesh((0, 1, 2, 3), {"dp": 2, "tp": 2}), trusted=t)
    g = R.open_replicas(pack, w, R.Mesh((0, 1, 2, 3), {"dp": 2, "tp": 2}), trusted=t)   # dp x tp: one communicator per replica
    assert [[r.device for r in x.ranks] for x in g] == [[0, 1], [2, 3]] and [x.ranks[0].blob for x in g] == [b"id-2", b"id-3"]
    with pytest.raises(NotImplementedError, match="only the dp axis"):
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
                                                        max_devices=2, lockstep=True, mesh_id=lambda p, m: b"x"))
    pack, w, _ = fake_pack(tmp_path, key, mocklib)
    with pytest.raises(RuntimeError, match="rank 1 open failed"):
        R.open_backend(pack, w, mesh=R.Mesh((0, 1), {"tp": 2}), trusted=(key.kid,))
    assert opened and all(o.closed for o in opened)


def test_cuda_refuses_what_it_cannot_declare_or_open():
    with pytest.raises(PK.PackError, match="unreadable"):
        R.open_backend("x.gcpack", [], mesh=R.Mesh((0, 1), {"tp": 2}), platform="cuda")
    with pytest.raises(NotImplementedError, match="only the dp axis"):
        R.open_replicas("x.gcpack", [], R.Mesh((0, 1), {"pp": 2}), platform="cuda")
