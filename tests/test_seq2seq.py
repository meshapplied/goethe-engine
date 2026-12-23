"""Encoder-decoder model type: the encoder once per sequence into its cross slot, the Engine loop unchanged, equal to a dense oracle under
continuous batching and preemption; cross slots freed with the sequence; /v1/audio/transcriptions."""
import json
import threading
import urllib.request

import pytest
import torch

from goethe_engine.serve import cli as SC
from goethe_engine import plugins as R
from goethe_engine.core.sampling import SamplingParams
from goethe_engine.core.scheduler import Config
from goethe_engine.backends.ref_seq2seq import RefSeq2Seq, RefSeq2SeqBackend
from goethe_engine.models.seq2seq import GcSeq2Seq, Seq2SeqRunner


def frames(seed, T):
    return torch.randn(T, 8, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def model():
    return RefSeq2Seq(vocab=64, seed=0)


def run(eng, reqs):
    for rid, p, f, n in reqs:
        eng.add_request(rid, p, SamplingParams(max_tokens=n, temperature=0), frames=f)
    out = {}
    while eng.has_work():
        for o in eng.step():
            out.setdefault(o.rid, []).extend(o.token_ids)
    return out


def test_matches_the_dense_oracle_under_batching(model):
    be = RefSeq2SeqBackend(model, num_blocks=64, block_size=4, max_seqs=4)
    eng = R.runner(be, Config(max_num_seqs=4, max_model_len=48))
    assert isinstance(eng, Seq2SeqRunner) and not eng.cfg.prefix_cache
    reqs = [(f"r{i}", [1, 2, 3 + i % 2], frames(i, 5 + 3 * i), 12) for i in range(6)]
    got = run(eng, reqs)
    for rid, p, f, n in reqs:
        assert got[rid] == model.dense(f, p, n), rid
    assert got["r0"] != got["r2"] or reqs[0][2].shape != reqs[2][2].shape
    assert be.cross == {} and be.stats["encodes"] == 6


def test_same_prompt_other_audio_gives_other_tokens(model):
    be = RefSeq2SeqBackend(model, num_blocks=64, block_size=4, max_seqs=4)
    got = run(R.runner(be, Config(max_num_seqs=4, max_model_len=48)), [("a", [5, 6], frames(1, 9), 10), ("b", [5, 6], frames(2, 9), 10)])
    assert got["a"] != got["b"]


def test_preempted_sequences_are_encoded_again(model):
    be = RefSeq2SeqBackend(model, num_blocks=9, block_size=4, max_seqs=3)
    eng = R.runner(be, Config(max_num_seqs=3, max_model_len=24, max_num_batched_tokens=8))
    reqs = [(f"p{i}", [1, 2, 3], frames(10 + i, 6), 14) for i in range(3)]
    got = run(eng, reqs)
    for rid, p, f, n in reqs:
        assert got[rid] == model.dense(f, p, n), rid
    assert be.stats["encodes"] > 3 and be.cross == {}


def test_frames_are_checked(model):
    eng = R.runner(RefSeq2SeqBackend(model, num_blocks=16, block_size=4, max_seqs=2), Config(max_num_seqs=2, max_model_len=24))
    for bad in (None, torch.zeros(5, 7), torch.zeros(0, 8), torch.zeros(40, 8)):
        with pytest.raises(ValueError, match="frames"):
            eng.add_request("x", [1], SamplingParams(max_tokens=2), frames=bad)


def test_gc_backend_refuses_a_library_without_seq2seq(toy, key):
    pack, w, _ = toy
    with pytest.raises(RuntimeError, match="GC_L_SEQ2SEQ"):
        GcSeq2Seq(pack, w, sku="mock", trusted=(key.kid,), B=8)


def test_v1_audio_transcriptions():
    args = SC.parser().parse_args(["--ref", "--ref-type", "encoder-decoder", "--port", "0", "--context-length", "40"])
    httpd, s = SC.make_server(args)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode())
        try:
            return 200, json.loads(urllib.request.urlopen(req, timeout=60).read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    try:
        f = frames(3, 7)
        st, r = call("/v1/audio/transcriptions", dict(frames=f.tolist(), prompt=[1, 2], max_tokens=8))
        m = s.engine.backend._be.m
        assert st == 200 and r["tokens"] == [t for t in m.dense(f, [1, 2], 8)][:len(r["tokens"])] and r["tokens"]
        assert call("/v1/audio/transcriptions", dict(frames=[[0.0] * 3], prompt=[1]))[0] == 400
        assert call("/v1/completions", dict(prompt="hi"))[0] == 400
        assert call("/v1/embeddings", dict(input="hi"))[0] == 400
    finally:
        httpd.shutdown()
        s.stop = True


def seq2seq_pack(tmp_path, key, mocklib, monkeypatch):
    """An encoder-decoder toy pack on the mock (gc_encode hashes the frames into every row), a word-level tokenizer beside its weights."""
    import os
    from tokenizers import Tokenizer, models
    from toypack import toy_pack
    monkeypatch.setenv("GCK_MOCK_SEQ2SEQ", "1")
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, mutate=lambda m: m["model"].update(type="encoder-decoder"))
    d = os.path.dirname(w)
    Tokenizer(models.WordLevel({f"t{i}": i for i in range(53)}, unk_token="t0")).save(os.path.join(d, "tokenizer.json"))
    json.dump(dict(tokenizer_class="PreTrainedTokenizerFast", unk_token="t0"), open(os.path.join(d, "tokenizer_config.json"), "w"))
    return pack, w


@pytest.mark.parametrize("env,record", [({}, None), ({}, "passes"), ({"GCK_MOCK_SAMPLE_SKEW": "1"}, "fails")])
def test_a_transcription_samples_only_where_pack_check_proved_it(tmp_path, key, mocklib, monkeypatch, env, record):
    """pack check proves, on an encoder-decoder pack, that a transcription sampled on the device equals the engine's host sampler over
    the same logits (greedy and each seed), and lists the bucket as sampled. serve then takes a transcription temperature (and seed):
    its tokens are the host sampler's. Without a record, or with a failed one (a device sampler one step off), a temperature is
    refused naming it; greedy always answers."""
    import numpy as np
    from goethe_engine.pack import cli as PC, select as PS
    from goethe_engine.pack import sign
    from goethe_engine.api import Model
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w = seq2seq_pack(tmp_path, key, mocklib, monkeypatch)
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    monkeypatch.setattr(PS, "device", lambda i=None: dict(platform="cuda", name="toy", cc="12.0", sms=170, smem_block=1, cuda="12.8", arch_ok=PS.cuda_arch_ok))
    if record:
        with pytest.raises(SystemExit) as done:
            PC.main(["check", pack, "--weights", w, "--sku", "mock"])
        r = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
        bid = r["targets"][0]
        assert done.value.code == (record == "fails") and r.get("sampled") == ([bid] if record == "passes" else None), r
        assert record == "passes" or r["failures"] == [f"{bid}: a transcription sampled on the device differs from the host sampler's (seed 1)"], r
    f = np.array([[(i * 5 + j) % 7 / 7 for j in range(3)] for i in range(6)], np.float32)
    with Model(pack, w, sku="mock") as mo:   # the host sampler's tokens: a runner without device sampling
        mo.backend.device_sample, mo.backend.sampled = False, True
        r = mo.with_config(None).runner
        r.add_request(0, [1, 2], SamplingParams(max_tokens=8, temperature=1.0, seed=3), frames=f)
        host = [t for _ in iter(r.has_work, False) for o in r.step() for t in o.token_ids]
    args = SC.parser().parse_args(["--pack", pack, "--weights", w, "--port", "0", "--max-running-requests", "2"])
    httpd, s = SC.make_server(args)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    def call(body):
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/audio/transcriptions", data=json.dumps(body).encode())
        try:
            return 200, json.loads(urllib.request.urlopen(req, timeout=60).read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    try:
        body = dict(frames=f.tolist(), prompt=[1, 2], max_tokens=8)
        assert call(body)[0] == 200 and call(dict(body, temperature=0))[0] == 200
        st, got = call(dict(body, temperature=1.0, seed=3))
        if record == "passes":
            assert st == 200 and got["tokens"] == host, (got, host)
        else:
            assert st == 400 and (got["error"]["code"], got["error"]["param"]) == ("unsupported_parameter", "temperature"), got
    finally:
        httpd.shutdown()
        s.stop = True


def test_a_gc_transcription_encodes_its_audio_on_the_async_step_and_a_bad_one_fails_alone(tmp_path, key, mocklib, monkeypatch):
    """The mock runtime steps asynchronously (GC_L_ASYNC): each sequence's frames are still encoded before its first step, so other
    audio gives other tokens; an encode that fails is that request's error (RequestFault: the step ran nothing), the others run."""
    import numpy as np
    from goethe_engine.pack import sign
    from goethe_engine.api import Model
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    pack, w = seq2seq_pack(tmp_path, key, mocklib, monkeypatch)
    f1 = np.array([[(i * 5 + j) % 7 / 7 for j in range(3)] for i in range(6)], np.float32)
    f2 = f1[::-1].copy()
    with Model(pack, w, sku="mock", B=2) as mo:
        r = mo.runner
        assert r._async
        one = lambda f: run(r, [("x", [1, 2], f, 6)])["x"]
        a, b = one(f1), one(f2)
        assert a != b
        enc = mo.backend.encode
        def encode(sid, frames):
            if frames is f2:
                raise RuntimeError("frames do not encode")
            enc(sid, frames)
        mo.backend.encode = encode
        for rid, f in (("bad", f2), ("ok", f1)):
            r.add_request(rid, [1, 2], SamplingParams(max_tokens=6, temperature=0), frames=f)
        outs = [o for _ in iter(r.has_work, False) for o in r.step()]
        fin = {o.rid: o for o in outs if o.finished}
        assert fin["bad"].finish_reason == "error" and "frames do not encode" in fin["bad"].error
        assert fin["ok"].finish_reason == "length" and [t for o in outs if o.rid == "ok" for t in o.token_ids] == a
