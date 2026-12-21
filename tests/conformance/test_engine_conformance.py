"""What an opened pack guarantees through the engine, per pack: the same request gives the same tokens however it is batched, drafted, chunked
or cached; an abort gives its blocks back; a refusal is a coded 400; a device fault is a 503.

  CPU, the C mock's toy packs (a plain pack and a three-lane speculative pair):   python -m pytest tests/conformance -q
  GPU, a real pack (a pair when a drafter file follows the target):
    CONF_PACK=FILE CONF_WEIGHTS=TARGET[:DRAFTER] CONF_KEYID=HEX [CONF_SKU=..] [CONF_TOKENIZER=DIR] python -m pytest tests/conformance -q

CONF_PACK is the one switch: set, the toy packs are skipped and the same properties run on that pack (CONF_TOKENIZER, a Hugging Face directory,
adds the HTTP ones: refusals and the fault; the fault needs the mock's injection, so on a device kill -9 the server under load instead). Each
test states its property; one the pack cannot show (no prefix cache, no pair) is skipped with the reason."""
import copy
import json
import os
import random
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from goethe_engine import api, serve
from goethe_engine.sampling import SamplingParams as SP
from goethe_engine.tokenizer import ByteTokenizer

REAL = os.environ.get("CONF_PACK")
TRIALS = int(os.environ.get("CONF_TRIALS", "50"))
ERRORS = json.load(open(os.path.join(os.path.dirname(serve.__file__), "spec", "errors.json")))["codes"]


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
        be = model.backend
        self.lanes, self.pair, self.vocab = be.max_seqs, bool(getattr(be, "spec_width", 0)), be.vocab_size

    def runner(self, **cfg):
        return self.m.with_config(dict(max_model_len=self.ctx, **cfg)).runner

    def prompt(self, i, n):
        return [1 + (i * 7 + j * 3) % (self.vocab - 3) for j in range(n)]


def drive(e, reqs, stagger=None):
    """Add reqs [(rid, prompt, params)] (those named in stagger, after that many steps) and step to the end: {rid: tokens}."""
    got, later, steps = {}, dict(stagger or {}), 0
    for r in reqs:
        if r[0] not in later:
            e.add_request(*r)
    while e.has_work() or later:
        for r in [r for r in reqs if later.get(r[0], -1) <= steps and r[0] in later]:
            e.add_request(*r)
            del later[r[0]]
        for o in e.step():
            assert o.finish_reason != "error", o.error
            got.setdefault(o.rid, []).extend(o.token_ids)
        steps += 1
    return got


@pytest.fixture(scope="module", params=["plain", "pair"] if not REAL else ["pack"])
def subject(request, tmp_path_factory, key, mocklib):
    if REAL:
        ws = os.environ["CONF_WEIGHTS"].split(":")
        keyid = os.environ.get("CONF_KEYID")
        m = api.open(REAL, ws[:1], drafter=ws[1] if len(ws) > 1 else None, B=int(os.environ.get("CONF_LANES", "8")), sku=os.environ.get("CONF_SKU"),
                     trusted=(keyid,) if keyid else None, device=int(os.environ.get("CONF_DEVICE", "0")))
        tok = None
        if os.environ.get("CONF_TOKENIZER"):
            from goethe_engine.tokenizer import HFTokenizer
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


def mix(s, n=None, new=12):
    """Requests of different lengths, half greedy and half seeded: [(rid, prompt, SamplingParams)]."""
    n = n or s.lanes
    return [(i, s.prompt(i, 5 + (i * 17) % (s.ctx // 3)),
             SP(max_tokens=new, temperature=0.0 if i % 2 == 0 else 0.8, seed=100 + i)) for i in range(n)]


def test_tokens_are_the_same_alone_and_across_every_lane(subject):
    """B=1 vs lanes: each request alone, and all of them together, give the same tokens."""
    reqs = mix(subject)
    alone = {r[0]: drive(subject.runner(max_num_seqs=1), [r])[r[0]] for r in reqs}
    assert drive(subject.runner(), reqs) == alone


def test_speculation_on_and_off_give_the_same_tokens(subject):
    """Exact acceptance: a pair's output with rounds equals its output with rounds off at every batch size."""
    if not subject.pair:
        pytest.skip("no speculative pair: the pack opened without a drafter")
    reqs = mix(subject)
    off = frozenset(range(1, subject.lanes + 1))
    assert drive(subject.runner(spec_off=frozenset()), reqs) == drive(subject.runner(spec_off=off), reqs)
    e = subject.runner(spec_off=frozenset())
    drive(e, reqs)
    assert e.metrics()["spec_rounds"] > 0, "the rounds ran"


@pytest.mark.parametrize("budget", [16, 7])
def test_a_prompt_in_chunks_gives_the_tokens_of_the_whole_prompt(subject, budget):
    """Chunked vs whole prefill: a long prompt run in steps of `budget` tokens continues as the same prompt run in one step."""
    reqs = [(i, subject.prompt(i, subject.ctx // 2 + i), SP(max_tokens=10, temperature=0.0 if i % 2 == 0 else 0.8, seed=7 + i)) for i in range(2)]
    whole = drive(subject.runner(max_num_batched_tokens=subject.m.backend.max_cols or 2048), reqs)
    assert drive(subject.runner(max_num_batched_tokens=budget), reqs) == whole


def test_a_turn_served_from_the_cache_gives_the_tokens_of_a_cold_run(subject):
    """Cache hit vs cold: turn 2 (turn 1's prompt and reply and a new message) reads turn 1's cached prefix, with another conversation
    between, and continues as a run with no cache does; it did hit."""
    e = subject.runner()
    if not e.cfg.prefix_cache:
        pytest.skip("this handle keeps no prefix cache (a pair without state_restore, or no paged KV)")
    cold = subject.runner(prefix_cache=False)
    t1 = subject.prompt(1, subject.ctx // 3)
    reply = drive(e, [("t1", t1, SP(max_tokens=8))])["t1"]
    drive(e, [("other", subject.prompt(2, subject.ctx // 4), SP(max_tokens=8))])
    t2 = t1 + reply + subject.prompt(3, 5)
    for i, sp in enumerate((SP(max_tokens=8), SP(max_tokens=8, temperature=0.7, seed=3))):
        hit = e.metrics()["prefix_hit_tokens"]
        got = drive(e, [(f"t2{i}", t2, sp)])[f"t2{i}"]
        assert e.metrics()["prefix_hit_tokens"] - hit >= len(t1) // 2, "turn 2 hit the cache"
        assert got == drive(cold, [("c", t2, sp)])["c"]
    e.check()


def test_a_rollout_logprob_is_the_logprob_prefill_scores(subject):
    """What an RL trainer needs: the log-probability of each sampled token is the same alone and batched, and equals the one scoring the
    sequence (prefill rows, no cache) gives it (goethe_engine.rl.check; `goethe-engine rl check` on a pack)."""
    from goethe_engine import numerics_kw as NK, rl
    if NK.ORDER.index(NK.tier(subject.m.backend)) < NK.ORDER.index("invariant"):
        pytest.skip("a tolerance bucket owes no bitwise logprobs")
    if not subject.runner().caps["logits"]:
        pytest.skip("this handle returns device tokens only: no host logits to score")
    m = copy.copy(subject.m)   # the handle's backend, a runner in rl mode (its logprobs are the host's, never a device's)
    m._mode = "rl"
    m._configure(dict(max_model_len=subject.ctx))
    r = rl.check(m.runner, requests=min(4, subject.lanes), tokens=6)
    assert r["ok"], r


def test_one_request_gives_one_output_over_many_trials(subject):
    """unique=1: a greedy and a seeded request, each run TRIALS times among random neighbours, step budgets and arrival times (and a warm
    cache), give one set of tokens."""
    rng, outs = random.Random(0), {"greedy": set(), "seeded": set()}
    probes = {"greedy": SP(max_tokens=14), "seeded": SP(max_tokens=14, temperature=0.9, top_p=0.95, seed=42)}
    prompt = subject.prompt(9, subject.ctx // 4)
    budgets = [16, 24, 64, subject.m.backend.max_cols or 2048]
    for t in range(TRIALS):
        kind = "greedy" if t % 2 == 0 else "seeded"
        others = [(f"n{j}", subject.prompt(j + 20 * t, rng.randint(2, subject.ctx // 2)),
                   SP(max_tokens=rng.randint(1, 12), temperature=rng.choice([0.0, 0.7]), seed=rng.randrange(1 << 30)))
                  for j in range(rng.randint(0, subject.lanes - 1))]
        e = subject.runner(max_num_batched_tokens=rng.choice(budgets))
        got = drive(e, others + [("p", prompt, probes[kind])], stagger={"p": rng.randint(0, 3)} if others else None)
        outs[kind].add(tuple(got["p"]))
        e.check()
    assert {k: len(v) for k, v in outs.items()} == {"greedy": 1, "seeded": 1}, outs


def test_an_abort_gives_its_blocks_back(subject):
    """Requests aborted while waiting, mid-prefill and mid-decode leave every block free (or cached): free + cached = the pool, as before."""
    for cache in (False, True):
        e = subject.runner(prefix_cache=cache and subject.runner().cfg.prefix_cache, max_num_batched_tokens=16)
        total = e.metrics()["kv_blocks_total"]
        drive(e, [("w", subject.prompt(0, 20), SP(max_tokens=4))])
        reqs = mix(subject, subject.lanes + 2, new=40)
        for r in reqs:
            e.add_request(*r)
        for n, r in enumerate(reqs):   # abort one more request after each of the first steps, the rest after
            e.step()
            e.abort(r[0])
        while e.has_work():
            e.step()
        m = e.metrics()
        assert m["kv_blocks_free"] + m["kv_tree_blocks"] == total and m["running"] == m["waiting"] == 0, m
        e.check()
        assert not e.live


# --- HTTP: refusals are coded 400s, a fault is a 503 -------------------------------------------------------------------

def serve_http(s):
    tok = s.tok
    srv = serve.Server(s.runner(), tok, "conf", s.ctx, None)
    srv.thread.start()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (serve.Handler,), {"srv": srv}))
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
