"""The OpenAI request shape against a speculative pair: response_format, logprobs, penalties and logit_bias are served (plain rows beside the
rounds of other clients), the output equals the same request on an idle server, and no request fails."""
import json
import threading

import pytest

pytest.importorskip("xgrammar")
from pairfake import PairFake  # noqa: E402
from test_serve import call  # noqa: E402
from goethe_engine.serve import handler as SH, server as SS  # noqa: E402
from goethe_engine import Config, Engine
from goethe_engine.text.tokenizer import ByteTokenizer  # noqa: E402


@pytest.fixture(scope="module")
def pair():
    tok = ByteTokenizer()
    be = PairFake(blocks=400, bs=4, vocab=tok.vocab_size, lanes=4)
    s = SS.Server(Engine(be, Config(max_model_len=300), eos_ids=tok.eos_ids), tok, "pair", 300, None)
    s.thread.start()
    httpd = __import__("http.server").server.ThreadingHTTPServer(("127.0.0.1", 0), type("H", (SH.Handler,), {"srv": s}))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", s, be
    httpd.shutdown()
    s.stop = True


SCHEMA = {"type": "object", "properties": {"a": {"type": "boolean"}, "n": {"type": "integer"}}, "required": ["a", "n"], "additionalProperties": False}
CHAT = lambda **kw: dict(messages=[{"role": "user", "content": "hi"}], max_tokens=250, seed=0, **kw)   # noqa: E731


def concurrently(base, jobs):
    out = [None] * len(jobs)

    def go(i):
        out[i] = call(base, *jobs[i], key=None)
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


def test_json_schema_beside_plain_clients_is_valid_and_equals_idle(pair):
    base, s, be = pair
    rf = dict(type="json_schema", json_schema=dict(name="x", schema=SCHEMA))
    idle = call(base, "/v1/chat/completions", CHAT(response_format=rf), key=None)
    plain = lambda i: ("/v1/completions", dict(prompt=f"plain {i}", max_tokens=30, temperature=0))   # noqa: E731
    rounds0 = be.rounds
    got = concurrently(base, [("/v1/chat/completions", CHAT(response_format=rf)), plain(0), plain(1), plain(2)])
    assert [g[0] for g in got] == [200] * 4 and be.rounds > rounds0, "the plain clients ran rounds"
    for r in (idle, got[0]):
        v = json.loads(r[1]["choices"][0]["message"]["content"])
        assert set(v) == {"a", "n"} and isinstance(v["a"], bool) and isinstance(v["n"], int) and r[1]["choices"][0]["finish_reason"] == "stop"
    assert got[0][1]["choices"][0]["message"] == idle[1]["choices"][0]["message"]
    s.engine.check()
    assert s.engine.metrics()["errors"] == 0


def test_logprobs_penalties_and_logit_bias_are_served_on_a_pair(pair):
    base, s, _ = pair
    kw = dict(logprobs=True, top_logprobs=2, repetition_penalty=1.3, presence_penalty=0.2, frequency_penalty=0.1, logit_bias={"65": 3})
    idle = call(base, "/v1/chat/completions", CHAT(**kw) | dict(max_tokens=12), key=None)
    got = concurrently(base, [("/v1/chat/completions", CHAT(**kw) | dict(max_tokens=12)), ("/v1/completions", dict(prompt="x", max_tokens=20, temperature=0))])
    assert idle[0] == got[0][0] == got[1][0] == 200
    c = got[0][1]["choices"][0]
    assert c["message"] == idle[1]["choices"][0]["message"] and len(c["logprobs"]["content"]) == 12 and len(c["logprobs"]["content"][0]["top_logprobs"]) == 2
    assert s.engine.metrics()["errors"] == 0
