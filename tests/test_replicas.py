"""Data parallel: a ReplicaSet over N engines is one Engine to its caller (tokens, routing, abort, balance, invariants)."""
import threading

import pytest

from conftest import FakeBackend, toks
from goethe_engine import Config, Engine, SamplingParams as P, plugins as R
from goethe_engine.backends.gc.backend import GcBackend
from goethe_engine.backends.replicas import ReplicaSet


class Gated(FakeBackend):
    gate = None

    def step(self, work):
        if self.gate:
            self.gate.wait(10)
        return super().step(work)


def rs(n, backend=FakeBackend, **cfg):
    return ReplicaSet([Engine(backend(64, 4), Config(**cfg)) for _ in range(n)])


def drain(r, limit=2000):
    outs = []
    for _ in range(limit):
        if not r.has_work():
            return outs
        outs += r.step()
    raise AssertionError("did not drain")


def prompt(n, base=1):
    return [(base + i) % 50 + 1 for i in range(n)]


def test_same_greedy_tokens_through_one_and_many_replicas():
    reqs = [(prompt(5 + 2 * i, 7 * i), P(max_tokens=6)) for i in range(10)]
    one, many = rs(1), rs(3)
    assert many.generate(reqs) == one.generate(reqs)
    many.check()
    assert sum(e.m["steps"] > 0 for e in many.engines) > 1   # the work did spread
    assert many.metrics()["generation_tokens"] == one.metrics()["generation_tokens"]


def test_prefix_affinity_and_least_loaded_fallback():
    r = rs(3)
    shared = prompt(16, 3)
    r.add_request("a", shared + [40], P(max_tokens=2))
    drain(r)
    home = next(i for i, e in enumerate(r.engines) if e.m["steps"])
    for k in range(3):   # idle fleet: only the radix hit tells the replicas apart
        r.add_request(f"b{k}", shared + [41 + k], P(max_tokens=2))
        drain(r)
    assert [next(e.ids) - 1 for e in r.engines] == [4 if i == home else 0 for i in range(3)]
    assert r.engines[home].m["prefix_hit_tokens"] >= 3 * 16
    assert r.route(prompt(9, 30)) != home or home == 0   # no hit anywhere: least loaded, lowest index (home is 0 only if it ties)
    r.check()


def test_abort_goes_to_the_holder_and_unknown_is_ignored():
    g = threading.Event()
    Gated.gate = g
    try:
        r = rs(2, Gated)
        for i in range(4):
            r.add_request(i, prompt(6, 9 * i), P(max_tokens=50))
        r.abort(2)
        r.abort("nope")
        g.set()
        outs = drain(r)
    finally:
        Gated.gate = None
    fin = {o.rid: o.finish_reason for o in outs if o.finished}
    assert fin == {0: "length", 1: "length", 2: "abort", 3: "length"}
    r.check()


def test_balanced_load_and_duplicate_ids():
    g = threading.Event()
    Gated.gate = g
    try:
        r = rs(4, Gated)
        for i in range(8):
            r.add_request(i, prompt(6, 11 * i), P(max_tokens=3))
        assert [next(e.ids) - 1 for e in r.engines] == [2, 2, 2, 2]
        with pytest.raises(ValueError, match="duplicate"):
            r.add_request(0, prompt(6), P(max_tokens=3))
        g.set()
        out = toks(drain(r))
    finally:
        Gated.gate = None
    assert len(out) == 8 and all(len(v) == 3 for v in out.values())
    r.check()


def test_a_dead_replica_raises_from_step():
    r = rs(2)

    def boom():
        raise RuntimeError("replica gone")
    r.engines[1].step = boom
    r.add_request("x", prompt(5), P(max_tokens=3))   # lands on replica 0 (idle fleet, lowest index)
    r.add_request("y", prompt(5, 20), P(max_tokens=3))   # replica 1
    with pytest.raises(RuntimeError, match="replica gone"):
        drain(r)


def test_gcbackend_calls_stay_on_the_bound_thread():
    be = object.__new__(GcBackend)
    be.h = be.stage = None
    be._own()                       # unbound (the open path, one engine): no check
    be.bind_thread()
    be._own()
    err = []
    t = threading.Thread(target=lambda: err.append(pytest.raises(AssertionError, be._own)))
    t.start()
    t.join()
    assert err


def test_registry_dp_only():
    with pytest.raises(ValueError, match="open_replicas"):   # cuda is lockstep: dp x tp is replicas of mesh groups
        R.open_backend("x.gcpack", [], mesh=R.Mesh((0, 1, 2, 3), {"dp": 2, "tp": 2}), platform="cuda")
    with pytest.raises(ValueError, match="open_replicas"):
        R.open_backend("x.gcpack", [], mesh=R.Mesh((0, 1), {"dp": 2}), platform="cuda")
    with pytest.raises(NotImplementedError, match="platform cuda runs ep tp parallel axes in lockstep, not pp"):
        R.open_replicas("x.gcpack", [], R.Mesh((0, 1), {"pp": 2}), platform="cuda")


def test_a_replica_set_forwards_only_reads_and_refuses_a_weight_update_typed():
    from goethe_engine.core.errors import Refused
    r = rs(2)
    try:
        assert r.backend is r.engines[0].backend and r.cfg is r.engines[0].cfg and r.mode is None
        with pytest.raises(Refused, match="replica"):
            r.update_weights({})
        r.engines[0].poke = lambda: None
        with pytest.raises(AttributeError):
            r.poke
        assert not hasattr(ReplicaSet, "__getattr__")
    finally:
        r.close()
