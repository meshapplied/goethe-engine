"""What an opened pack guarantees through the engine, per pack: goethe_engine.conformance's properties on its backend (the same request gives
the same tokens however it is batched, drafted, chunked or cached; an abort gives its blocks back; rollout logprobs are scoring's); and over
HTTP a refusal is a coded 400 and a device fault a 503.

  CPU, the C mock's toy packs (a plain pack and a three-lane speculative pair):   python -m pytest tests/conformance -q
  GPU, a real pack (a pair when a drafter file follows the target):
    CONF_PACK=FILE CONF_WEIGHTS=TARGET[:DRAFTER] CONF_KEYID=HEX [CONF_SKU=..] [CONF_TOKENIZER=DIR] python -m pytest tests/conformance -q

CONF_PACK is the one switch: set, the toy packs are skipped and the same properties run on that pack (CONF_TOKENIZER, a Hugging Face directory,
adds the HTTP ones: refusals and the fault; the fault needs the mock's injection, so on a device kill -9 the server under load instead). Each
test states its property; one the pack cannot show (no prefix cache, no pair) is skipped with the reason."""
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from goethe_engine.serve import handler as SH, server as SS
from goethe_engine import api, conformance as C
from goethe_engine.core import params
from goethe_engine.text.tokenizer import ByteTokenizer

REAL = os.environ.get("CONF_PACK")
TRIALS = int(os.environ.get("CONF_TRIALS", "50"))
ERRORS = json.load(open(os.path.join(params.SPEC, "errors.json")))["codes"]


class ModTok(ByteTokenizer):
    """A tokenizer for the mock's 53-token vocabulary (no end token: a request ends on its length)."""

    vocab_size, eos_ids = 53, ()
    pieces = [bytes([97 + i % 26]) for i in range(53)]

    def encode(self, text):
        return [1 + b % 50 for b in text.encode()]

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


class Subject:
    """One opened pack: model (api.Model), its tokenizer for HTTP (None: none known), a context the properties stay inside."""

    def __init__(self, name, model, tok, ctx):
        self.name, self.m, self.tok, self.ctx = name, model, tok, ctx
        self.lanes = model.backend.max_seqs

    def runner(self, **cfg):
        return self.m.with_config(dict(max_model_len=self.ctx, **cfg)).runner


@pytest.fixture(scope="module", params=["plain", "pair"] if not REAL else ["pack"])
def subject(request, tmp_path_factory, key, mocklib):
    if REAL:
        ws = os.environ["CONF_WEIGHTS"].split(":")
        keyid = os.environ.get("CONF_KEYID")
        m = api.open(REAL, ws[:1], drafter=ws[1] if len(ws) > 1 else None, B=int(os.environ.get("CONF_LANES", "8")), sku=os.environ.get("CONF_SKU"),
                     trusted=(keyid,) if keyid else None, device=int(os.environ.get("CONF_DEVICE", "0")))
        tok = None
        if os.environ.get("CONF_TOKENIZER"):
            from goethe_engine.text.tokenizer import HFTokenizer
            tok = HFTokenizer(os.environ["CONF_TOKENIZER"])
        yield Subject("pack", m, tok, min(m.backend.max_len, 512))
        m.close()
        return
    from toypack import toy_pack
    pair, patch, d = request.param == "pair", pytest.MonkeyPatch(), tmp_path_factory.mktemp(request.param)
    if pair:
        for k, v in dict(GCK_MOCK_SPEC="sample", GCK_MOCK_SPEC_LANES="3", GCK_MOCK_SPEC_STATE="1").items():
            patch.setenv(k, v)
    p, w, dw = toy_pack(str(d), key, mocklib, spec=pair, mutate=(lambda m: m["buckets"][0]["spec_caps"].update(state_restore=True)) if pair else None)
    m = api.open(p, [w], drafter=dw if pair else None, B=1 if pair else 8, sku="mock", trusted=(key.kid,))
    yield Subject(request.param, m, ModTok(), 150 if pair else 200)
    m.close()
    patch.undo()


@pytest.mark.parametrize("prop", [p.__name__ for p in C.PROPERTIES])
def test_the_pack_s_backend_conforms(subject, prop):
    """goethe_engine.conformance on the opened pack's backend (every engine the check builds shares it, as api.Model.with_config does)."""
    r = C.check(lambda: subject.m.backend, ctx=subject.ctx, lanes=subject.lanes, trials=TRIALS, only=(prop,))[prop]
    if r.startswith("skip"):
        pytest.skip(r)


def test_the_reference_backend_conforms():
    """The same check on the CPU reference model: a second backend through the one suite."""
    from goethe_engine.backends.ref import RefModel, TorchBackend
    m = RefModel(seed=0)
    r = C.check(lambda: TorchBackend(m, 192, 4, max_seqs=8), ctx=96, lanes=4, trials=6)
    assert r == dict(batch="pass", speculation="skip: no speculative pair", chunks="pass", cache="pass", unique="pass", abort="pass",
                     logprobs="pass"), r


def test_a_nonconforming_backend_is_named():
    """A backend whose rows depend on the batch beside them fails the batch property, typed."""
    from goethe_engine.backends.ref import RefModel, TorchBackend

    class Leaky(TorchBackend):
        def step(self, work):
            out = super().step(work).clone()
            if len(work) > 1:
                out[:, 0] += 3.0   # a neighbour moves token 0's logit: a seeded draw changes
            return out
    m = RefModel(seed=0)
    with pytest.raises(C.Nonconformant) as x:
        C.check(lambda: Leaky(m, 192, 4, max_seqs=8), ctx=96, lanes=4, trials=2, only=("batch",))
    assert x.value.prop == "batch"


# --- HTTP: refusals are coded 400s, a fault is a 503 -------------------------------------------------------------------

def serve_http(s):
    tok = s.tok
    srv = SS.Server(s.runner(), tok, "conf", s.ctx, None)
    srv.thread.start()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (SH.Handler,), {"srv": srv}))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}", srv, httpd


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=60)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


REFUSALS = [
    (dict(prompt="hi", max_tokens=2, top_p=2.0), "invalid_parameter", "top_p"),
    (dict(prompt="hi", max_tokens=2, temperature=-1), "invalid_parameter", "temperature"),
    (dict(prompt="hi", max_tokens=2, stop=[""]), "invalid_parameter", "stop"),
    (dict(prompt="hi", max_tokens=2, beam_width=4), "unsupported_parameter", "beam_width"),
    (dict(prompt="hi", max_tokens=2, echo=True), "unsupported_parameter", "echo"),
    (dict(prompt="hi", max_tokens=2, top_logprobs=2), "unsupported_parameter", "top_logprobs"),
    (dict(prompt="hi", max_tokens=2, response_format="yaml"), "invalid_parameter", "response_format"),
    (dict(prompt="hi", max_tokens=2, logit_bias={"999999": 1}), "invalid_parameter", "logit_bias"),
    (dict(prompt="a" * 5000, max_tokens=2), "invalid_request", None),
    (dict(max_tokens=2), "invalid_parameter", "prompt"),
]


def test_every_refusal_is_a_coded_400(subject):
    if subject.tok is None:
        pytest.skip("set CONF_TOKENIZER (a Hugging Face directory) to run the HTTP properties on a real pack")
    base, srv, httpd = serve_http(subject)
    try:
        for body, code, param in REFUSALS:
            st, r = post(base, "/v1/completions", body)
            e = r["error"]
            assert st == 400 and e["type"] == "invalid_request_error" and e["code"] == code and e["message"] and e["code"] in ERRORS, (body, st, r)
            assert param is None or e["param"] == param, (body, r)
        st, r = post(base, "/v1/completions", dict(prompt="hi", max_tokens=3))
        assert st == 200 and r["usage"]["completion_tokens"] == 3, "the server is still up after its refusals"
    finally:
        httpd.shutdown()
        srv.stop = True


@pytest.mark.skipif(bool(REAL), reason="the fault is the mock's GCK_MOCK_DEVICE_FAULT; on a device run the kill -9 session")
def test_a_device_fault_is_a_503_and_health_goes_red(subject, monkeypatch):
    base, srv, httpd = serve_http(subject)
    try:
        assert post(base, "/v1/completions", dict(prompt="hi", max_tokens=2))[0] == 200
        monkeypatch.setenv("GCK_MOCK_DEVICE_FAULT", "1")
        st, r = post(base, "/v1/completions", dict(prompt="hi", max_tokens=4))
        assert st >= 500, (st, r)
        monkeypatch.delenv("GCK_MOCK_DEVICE_FAULT")
        for path in ("/health",):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + path, timeout=10)
            assert e.value.code == 503
        st, r = post(base, "/v1/completions", dict(prompt="hi", max_tokens=2))
        assert st == 503 and r["error"]["code"] == "device_fault" and r["error"]["code"] in ERRORS, (st, r)
    finally:
        httpd.shutdown()
        srv.stop = True
