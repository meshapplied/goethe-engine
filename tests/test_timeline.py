"""bench/timeline.py books every step's wall time to its phases exactly, the library's calls to lib and the backend's Python around them
to marshal, on the CPU stand-in device and on the mock runtime."""
import importlib.util
import os

from goethe_engine import Config, Engine, SamplingParams
from goethe_engine.backends.gc.backend import GcBackend
from toypack import toy_pack

spec = importlib.util.spec_from_file_location("timeline", os.path.join(os.path.dirname(__file__), "..", "bench", "timeline.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def booked(rows):
    """Each row's phases sum to its wall time, none negative; a prefill step comes first and every later step decodes."""
    assert all(abs(r["lib_us"] + r["marshal_us"] + r["sched_us"] + r["post_us"] - r["wall_us"]) < 1e-6 for r in rows), rows
    assert all(r[f"{p}_us"] >= 0 for r in rows for p in T.PHASES), rows
    assert rows[0]["kind"] == "prefill" and {r["kind"] for r in rows[1:]} == {"decode"}, rows


def test_a_stand_in_device_is_booked_to_lib():
    """--nop with 2 ms a step: every step books at least that to lib; the summary's shares add up to 1."""
    rows = T.main(["--nop", "--device-us", "2000", "--batch", "2", "--prompt", "64", "--tokens", "8"])
    booked(rows)
    assert len(rows) == 8 and all(r["lib_us"] >= 2000 and r["marshal_us"] == 0 for r in rows), rows
    s = T.summary(rows)
    assert s["prefill"]["tokens"] == 128 and s["decode"]["tokens"] == 14, s
    assert all(abs(sum(k[f"{p}_share"] for p in T.PHASES) - 1) < 1e-3 and k["kernels_share"] == k["lib_share"] for k in s.values()), s


def test_a_device_sampling_stand_in_returns_no_logits(monkeypatch):
    """--nop --device-sample at T=1: the engine never samples on the host, so the rows book the engine without the host sampler."""
    monkeypatch.setattr("goethe_engine.core.engine.sample", lambda *a: (_ for _ in ()).throw(AssertionError("host sample")))
    rows = T.main(["--nop", "--device-sample", "--temperature", "1.0", "--vocab", "4096", "--batch", "2", "--prompt", "64", "--tokens", "8"])
    booked(rows)
    assert len(rows) == 8, rows


def test_the_mock_runtime_splits_its_library_call_from_marshalling(tmp_path, key, mocklib):
    """A gc-c handle: gc_step (or begin + wait) is lib, the backend's packing around it marshal; the library and the engine are unwrapped afterwards."""
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib)
    be = GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)
    try:
        before = {n: getattr(be.L, n) for n in ("gc_step", "gc_step_begin", "gc_step_wait") if hasattr(be.L, n)}
        eng = Engine(be, Config(max_num_seqs=2, max_model_len=100))
        for i in range(2):
            eng.add_request(i, [1 + i, 2, 3, 4, 5], SamplingParams(max_tokens=6, temperature=0.0))
        rows = T.timeline(eng)
        booked(rows)
        assert all(r["lib_us"] > 0 and r["marshal_us"] > 0 for r in rows), rows
        assert {n: getattr(be.L, n) for n in before} == before
        assert not {"step", "step_begin", "step_wait"} & set(vars(be)) and "_build_work" not in vars(eng) and "schedule" not in vars(eng.sched)
    finally:
        be.close()


def test_the_reference_model_runs_in_rl_mode_and_the_mode_is_booked_to_the_engine():
    """--ref --mode rl: the rl engine (every sampled token's logprob, host-scored) is timed like any other; the host rows carry the logprobs."""
    rows = T.main(["--ref", "--mode", "rl", "--vocab", "64", "--batch", "2", "--prompt", "8", "--tokens", "4"])
    assert rows and all(abs(r["lib_us"] + r["marshal_us"] + r["sched_us"] + r["post_us"] - r["wall_us"]) < 1e-6 for r in rows)   # its prefills run alone: no booked()
