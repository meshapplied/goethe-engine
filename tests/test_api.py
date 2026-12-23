"""The one engine API: the task kind comes from the manifest (generate, embed, transcribe), a call of another kind is refused, a
drafter opens the pack's speculative pair with output equal to plain decode."""
import numpy as np
import pytest

from goethe_engine.pack import manifest as PM, select as PS, verify as PV
from goethe_engine import api
from conftest import fake_greedy
from test_embed import encode_pack, mockgce  # noqa: F401 (fixture)
from test_media import media_pack, mockgcm  # noqa: F401 (fixture)
from toypack import toy_pack


def test_generate_and_capabilities(tmp_path, key, mocklib):
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    c = api.capabilities(pack)
    assert (c["type"], c["kind"], c["ladder"], c["spec"], c["media"]) == ("decoder", "generate", [2, 8], [], [])
    ps = [[1, 2, 3], [9, 9]]
    with api.open(pack, w, B=2, sku="mock", trusted=(key.kid,)) as m:
        assert m.kind == "generate" and m.generate(ps, 7) == [fake_greedy(p, 7) for p in ps]
        with pytest.raises(PM.PackError, match="this model is a text model, not an embedding model"):
            m.embed([[1]])


def test_spec_pair_equals_plain(tmp_path, key, mocklib):
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True)
    assert api.capabilities(pack)["spec"] == ["ar"]
    with api.open(pack, w, drafter=dw, sku="mock", trusted=(key.kid,)) as m:
        assert m.backend.spec_width == 4 and m.generate([[1, 2, 3]], 11) == [fake_greedy([1, 2, 3], 11)]


def test_embed_kind(tmp_path, key, mockgce):  # noqa: F811
    pack, w, _ = encode_pack(tmp_path, key, mockgce)
    with api.open(pack, w, device=0, sku="mock", trusted=(key.kid,)) as m:
        assert m.kind == "embed" and m.embed([[1, 2, 3]], normalize=False).tolist() == [[6, 3, 1, 3]]


def test_transcribe_kind(tmp_path, key, mockgcm):  # noqa: F811
    pack, ws = media_pack(tmp_path, key, mockgcm)
    assert api.capabilities(pack)["media"] == ["audio"]
    with api.open(pack, ws, device=0, sku="mock", trusted=(key.kid,)) as m:
        assert m.kind == "transcribe" and m.transcribe([np.ones(4, np.float32)], "<m>", 2) == [14, 1000]


def test_gc_c_paths_never_import_torch(tmp_path, key, mocklib, mockgce):  # noqa: F811
    """torch is the reference backends' optional extra: generate and embed on gc-c packs run on numpy buffers (torch would also preload
    its wheels' cuBLAS ahead of a pinned body's)."""
    import os
    import subprocess
    import sys
    pack, w, _ = toy_pack(str(tmp_path / "d"), key, mocklib)
    epack, ew, _ = encode_pack(tmp_path / "e", key, mockgce)
    code = (f"import sys; from goethe_engine import api\n"
            f"m = api.open({pack!r}, {w!r}, B=2, sku='mock', trusted=({key.kid!r},)); m.generate([[1, 2, 3]], 4); m.close()\n"
            f"m = api.open({epack!r}, {ew!r}, device=0, sku='mock', trusted=({key.kid!r},)); m.embed([[1, 2]]); m.close()\n"
            "assert 'torch' not in sys.modules, 'torch imported'")
    root = os.path.join(os.path.dirname(__file__), "..")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root, env=dict(os.environ, PYTHONPATH=root))


def test_request_parameters_are_checked_against_the_task_and_the_pack(tmp_path, key, mocklib, mockgce):  # noqa: F811
    """One mechanism (params.check): unknown names and names the pack does not declare in io.params are unsupported_parameter, bad
    values invalid_parameter; declared ones map onto the task (sampling, embedding dimensions)."""
    from goethe_engine.core.errors import InvalidParameter, UnsupportedParameter
    pack, w, _ = toy_pack(str(tmp_path / "d"), key, mocklib)
    with api.open(pack, w, B=2, sku="mock", trusted=(key.kid,)) as m:
        assert m.sampling(temperature=0.5, stop=["x"], seed=3).stop_sequences == ("x",)
        with pytest.raises(UnsupportedParameter, match="no parameter 'beam_width'"):
            m.generate([[1]], 2, beam_width=4)
        with pytest.raises(UnsupportedParameter, match="does not support it"):
            m.generate([[1]], 2, structured=dict(kind="regex", spec="a"))
        with pytest.raises(UnsupportedParameter, match="token ids only"):
            m.generate([[1]], 2, logprobs=2)
        assert m.generate([[1, 2]], 3, min_p=0.1, repetition_penalty=1.3, logit_bias={"5": 100}) == [[5, 5, 5]]   # the engine's own (logits)
    from goethe_engine.core import params
    narrow = {"io": {"params": ["temperature"]}}     # io.params gates the pack's names, never the engine's host names
    assert params.check("generate", dict(min_p=0.1, logprobs=2, logit_bias={"1": 2}), narrow) == dict(min_p=0.1, logprobs=2, logit_bias={"1": 2})
    with pytest.raises(UnsupportedParameter, match="does not support it"):
        params.check("generate", dict(top_k=3), narrow)
        with pytest.raises(InvalidParameter, match="top_p: <= 1"):
            m.generate([[1]], 2, top_p=1.5)
        with pytest.raises(InvalidParameter, match="temperature: number expected"):
            m.generate([[1]], 2, temperature="hot")

    epack, ew, _ = encode_pack(tmp_path / "e", key, mockgce)
    with api.open(epack, ew, device=0, sku="mock", trusted=(key.kid,)) as m:
        with pytest.raises(UnsupportedParameter, match="dimensions"):
            m.embed([[1, 2, 3]], dimensions=2)
    from toypack import toy_pack as tp

    def mut(mm):
        b = dict(mm["buckets"][1], id="target.mock.K1.64e.256", kind="encode", ncol=64, batch=False,
                 io=dict(out=dict(dim=4, pool="mean", normalize=True), params=["normalize", "dimensions"]))
        mm["buckets"] = [b]
        mm["model"]["type"] = "embedding"
    epack, ew, _ = tp(str(tmp_path / "f"), key, mockgce, mutate=mut)
    with api.open(epack, ew, device=0, sku="mock", trusted=(key.kid,)) as m:
        assert m.embed([[1, 2, 3]], normalize=False, dimensions=2).tolist() == [[6, 3]]
        assert abs(float((m.embed([[1, 2, 3]], dimensions=2) ** 2).sum()) - 1) < 1e-6


def test_a_failed_request_raises(tmp_path, key, mocklib):
    """A step error (finish_reason error) is raised by generate, never returned as an empty token list."""
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    with api.open(pack, w, B=2, sku="mock", trusted=(key.kid,)) as m:
        def boom(work):
            raise RuntimeError("launch: out of memory")
        m.backend.async_step = False   # the synchronous step: the patched step is the one a runner made now calls
        m = m.with_config({})
        m.backend.step = boom
        with pytest.raises(RuntimeError, match="out of memory"):
            m.generate([[1, 2, 3]], 4)



def test_a_request_that_fails_beside_others_leaves_no_work_behind(tmp_path, key, mocklib):
    """generate raises the first failed request and aborts the rest of its call, so the next call starts on an idle engine (its request
    ids are 0 .. n - 1 again), never with the last call's tokens mixed in."""
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    with api.open(pack, w, B=2, sku="mock", trusted=(key.kid,)) as m:
        m.backend.async_step = False   # the synchronous step: the patched step is the one a runner made now calls
        m = m.with_config({})
        step = m.backend.step
        m.backend.step = lambda work: [[-1] * len(t) if wk.sid == 1 else t for wk, t in zip(work, step(work))]   # sequence 1 has no token
        with pytest.raises(RuntimeError, match="request 0: no valid token"):
            m.generate([[1, 2, 3], [9, 9]], 6)
        assert not m.runner.has_work()
        m.backend.step = step
        assert m.generate([[4, 5], [9, 9]], 3) == [fake_greedy([4, 5], 3), fake_greedy([9, 9], 3)]


def test_transcribe_raises_a_failed_request_instead_of_its_partial_tokens():
    from goethe_engine.core.engine import RequestOutput

    class Runner:
        steps = [[RequestOutput(0, 0, [5, 6])], [RequestOutput(0, 0, [], True, "error", "no valid token")]]

        def add_request(self, *a, **k):
            pass

        def has_work(self):
            return bool(self.steps)

        def step(self):
            return self.steps.pop(0)

        def abort(self, rid):
            pass

    m = api.Model.__new__(api.Model)
    m.type, m.runner, m._need, m.check = "encoder-decoder", Runner(), lambda kind: None, lambda **r: r
    with pytest.raises(RuntimeError, match="no valid token"):
        m.transcribe(np.zeros((4, 3), np.float32), [1, 2], 8)


def test_fp8_only_pack_kv_auto_and_explicit(tmp_path, key, mocklib, monkeypatch):
    """An fp8-KV-only pack verifies with default kv=auto and opens through api.open under both kv=auto and kv=fp8; explicit
    mismatched kv_dtype or kv=f16 still fails closed."""
    def mut(mm):
        for b in mm["buckets"]:
            b["kv"] = "fp8"
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, mutate=mut)
    m_ver = PV.verify(pack, trusted=(key.kid,))
    assert PS.branch(m_ver, [w], sku="mock")[1]
    monkeypatch.setenv("GCK_MOCK_KV_FP8", "1")
    for kv in ("auto", "fp8"):
        with api.open(pack, w, B=2, sku="mock", kv=kv, trusted=(key.kid,)) as m:
            assert m.cfg.kv_dtype == "fp8"
            assert m.generate([[1, 2, 3]], 4) == [fake_greedy([1, 2, 3], 4)]
    with pytest.raises(ValueError, match="backend KV dtype fp8 != config f16"):
        api.open(pack, w, B=2, sku="mock", kv="fp8", config={"kv_dtype": "f16"}, trusted=(key.kid,))
    with pytest.raises(PM.PackError, match="kv=f16"):
        api.open(pack, w, B=2, sku="mock", kv="f16", trusted=(key.kid,))


def test_a_checkpoint_dir_stands_for_the_files_its_index_names(tmp_path):
    # An MTP drafter beside the checkpoint is not one of its weights; without an index every *.safetensors is.
    for f in ("model-00001-of-00001.safetensors", "mtp.safetensors"):
        (tmp_path / f).write_bytes(b"x")
    assert api.files(str(tmp_path)) == [str(tmp_path / f) for f in ("model-00001-of-00001.safetensors", "mtp.safetensors")]
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {"a": "model-00001-of-00001.safetensors"}}')
    assert api.files(str(tmp_path)) == [str(tmp_path / "model-00001-of-00001.safetensors")]
    assert api.files([str(tmp_path / "mtp.safetensors")]) == [str(tmp_path / "mtp.safetensors")]


def test_a_malformed_checkpoint_index_is_refused_typed(tmp_path):
    from goethe_engine.core.errors import Refused
    for body in ("{not json", '{"no": "weight_map"}'):
        (tmp_path / "model.safetensors.index.json").write_text(body)
        with pytest.raises(Refused, match="model.safetensors.index.json"):
            api.files(str(tmp_path))
