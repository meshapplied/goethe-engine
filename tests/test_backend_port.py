"""The Backend port v1: optional values come from one Caps the backend declares (a renamed cap fails where it is built), an optional
method group is a Protocol the caps promise, Work binds every field past `want` by name, and the engine reads no other backend name."""
import os
import re
from dataclasses import fields

import pytest

from conftest import FakeBackend
from goethe_engine import Config, Engine
from goethe_engine.core.backend import Caps, KVGeometry, Work


def test_a_renamed_or_untyped_cap_fails_at_open():
    with pytest.raises(TypeError):
        Caps(pagd=False)
    be = FakeBackend()
    be.caps = dict(tree=True)   # the old dict form: refused, never read key by key
    with pytest.raises(TypeError, match="Caps"):
        Engine(be, Config())


def test_caps_that_promise_a_method_group_the_backend_lacks_fail_at_open():
    class NoAsync(FakeBackend):
        caps = Caps(async_step=True)
    with pytest.raises(TypeError, match="AsyncStep"):
        Engine(NoAsync(), Config())

    class NoCommit(FakeBackend):
        caps = Caps(commit=True)
        commit = None
    with pytest.raises(TypeError, match="Verify"):
        Engine(NoCommit(), Config())


@pytest.mark.parametrize("caps,proto", [(Caps(graph_buckets=(1, 2)), "WarmBuckets"), (Caps(update_weights=True), "UpdateWeights"),
                                        (Caps(device_params=frozenset({"logprobs"})), "LogprobsOut")])
def test_every_method_backed_cap_fails_at_open_where_the_backend_lacks_it(caps, proto):
    """critic-4 e4 a: these opened fine and failed in service (warm, a weight update, a logprobs row)."""
    be = FakeBackend()
    be.caps = caps
    with pytest.raises(TypeError, match=proto):
        Engine(be, Config(max_num_seqs=2))
    from goethe_engine.models.seq2seq import _Encoded
    with pytest.raises(TypeError, match=proto):   # a wrapper that names every optional method checks the backend it wraps
        _Encoded(be, None)


def test_work_binds_every_field_past_want_by_name():
    assert Work(1, [2], 0, [0], 1, greedy=True).greedy
    with pytest.raises(TypeError):
        Work(1, [2], 0, [0], 1, True)


def test_kv_geometry_holds_what_the_engine_uses():
    assert [f.name for f in fields(KVGeometry)] == ["block_size", "num_blocks", "dtype"]


def test_the_engine_reads_no_backend_name_outside_caps_of():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goethe_engine", "core")
    probe = re.compile(r"(getattr|hasattr)\((self\.)?backend\b|backend\.__dict__")
    for f in ("engine.py", "scheduler.py", "kv.py", "sampling.py"):
        src = open(os.path.join(root, f)).read()
        assert not probe.search(src), f
    spec = open(os.path.join(root, "spec.py")).read()
    assert len(probe.findall(spec)) == 1 and 'getattr(backend, "caps", None)' in spec   # caps_of, the one place
