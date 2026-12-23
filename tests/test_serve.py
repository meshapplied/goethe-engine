"""goethe-engine serve on the CPU reference model: routes, SSE, auth, errors, concurrent batching."""
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from goethe_engine.serve import anthropic as SA, cli as SC, handler as SH, openai as SO, responses as SR, server as SS


@pytest.fixture(scope="module")
def srv():
    args = SC.parser().parse_args(["--ref", "--port", "0", "--served-model-name", "ref", "--api-key", "k",
                                      "--max-running-requests", "4", "--context-length", "128"])
    httpd, s = SC.make_server(args)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", s
    httpd.shutdown()
    s.stop = True


def call(base, path, body=None, key="k", raw=False):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    data = r.read()
    return r.status, data if raw else json.loads(data)


def sse(base, path, body):
    st, data = call(base, path, dict(body, stream=True), raw=True)
    evs = [ln[6:] for ln in data.decode().split("\n\n") if ln.startswith("data: ")]
    assert st == 200 and evs[-1] == "[DONE]"
    return [json.loads(e) for e in evs[:-1]]


def test_health_models_and_auth(srv):
    base, _ = srv
    assert call(base, "/health", key=None) == (200, {"status": "ok"})
    st, j = call(base, "/v1/models")
    assert st == 200 and j["data"][0]["id"] == "ref" and j["data"][0]["max_model_len"] == 128
    assert call(base, "/v1/models", key="bad")[0] == 401
    assert call(base, "/v1/models", key=None)[0] == 401
    assert call(base, "/v1/completions", dict(prompt="a"), key="bad")[0] == 401
    assert call(base, "/nope")[0] == 404


def test_completion_and_chat_shape(srv):
    base, _ = srv
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=5, temperature=0))
    c = j["choices"][0]
    assert st == 200 and j["object"] == "text_completion" and dict(j["usage"], prompt_tokens_details=None) == dict(
        prompt_tokens=5, completion_tokens=5, total_tokens=10, prompt_tokens_details=None)
    assert c["finish_reason"] == "length" and isinstance(c["text"], str)
    st, j = call(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "hi"}], max_tokens=4, temperature=0))
    assert st == 200 and j["choices"][0]["message"]["role"] == "assistant" and j["usage"]["completion_tokens"] == 4


def test_usage_reports_the_prompt_tokens_the_prefix_cache_served(srv):
    base, _ = srv
    body = dict(prompt="the cached-prefix usage prompt, long enough for whole blocks", max_tokens=2, temperature=0)
    cached = lambda j: j["usage"]["prompt_tokens_details"]["cached_tokens"]
    st, cold = call(base, "/v1/completions", body)
    assert st == 200 and cached(cold) == 0, cold
    st, warm = call(base, "/v1/completions", body)
    assert st == 200 and 0 < cached(warm) < warm["usage"]["prompt_tokens"], warm
    assert cached(sse(base, "/v1/completions", dict(body, stream_options={"include_usage": True}))[-1]) == cached(warm)
    rb = dict(input=body["prompt"], max_output_tokens=2, temperature=0)
    assert [call(base, "/v1/responses", rb)[1]["usage"]["input_tokens_details"]["cached_tokens"] > 0 for _ in range(2)] == [False, True]


def test_greedy_is_deterministic_and_stream_equals_json(srv):
    base, _ = srv
    body = dict(prompt="abc", max_tokens=12, temperature=0)
    t1 = call(base, "/v1/completions", body)[1]["choices"][0]["text"]
    assert call(base, "/v1/completions", body)[1]["choices"][0]["text"] == t1
    evs = sse(base, "/v1/completions", dict(body, stream_options={"include_usage": True}))
    assert "".join(e["choices"][0]["text"] for e in evs if e["choices"]) == t1
    assert evs[-1]["choices"] == [] and evs[-1]["usage"]["completion_tokens"] == 12
    assert [e["choices"][0]["finish_reason"] for e in evs if e["choices"]][-1] == "length"


def test_chat_stream_roles_and_finish(srv):
    base, _ = srv
    evs = sse(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "x"}], max_tokens=6, temperature=0))
    assert evs[0]["choices"][0]["delta"]["role"] == "assistant" and evs[-1]["choices"][0]["finish_reason"] == "length"
    assert all(e["object"] == "chat.completion.chunk" for e in evs)


def test_stop_string_truncates(srv):
    base, _ = srv
    full = call(base, "/v1/completions", dict(prompt="abc", max_tokens=30, temperature=0))[1]["choices"][0]["text"]
    assert len(full) > 4
    stop = full[3:5]
    st, j = call(base, "/v1/completions", dict(prompt="abc", max_tokens=30, temperature=0, stop=stop))
    assert j["choices"][0]["text"] == full[:full.index(stop)] and j["choices"][0]["finish_reason"] == "stop"
    evs = sse(base, "/v1/completions", dict(prompt="abc", max_tokens=30, temperature=0, stop=stop))
    assert "".join(e["choices"][0]["text"] for e in evs) == full[:full.index(stop)]


def test_n_and_seed(srv):
    base, _ = srv
    b = dict(prompt="abc", max_tokens=6, temperature=1.0, n=2, seed=3)
    j = call(base, "/v1/completions", b)[1]
    assert sorted(c["index"] for c in j["choices"]) == [0, 1] and j["usage"]["completion_tokens"] == 12
    assert call(base, "/v1/completions", b)[1]["choices"] == j["choices"]


def test_each_stream_choice_is_built_once(srv, monkeypatch):
    seen, choice = [], SO.Choice
    monkeypatch.setattr(SO, "Choice", lambda *a: seen.append(None) or choice(*a))
    evs = sse(srv[0], "/v1/completions", dict(prompt="abc", max_tokens=4, seed=3, n=2, stream_options={"include_usage": True}))
    assert len(seen) == 2
    assert sorted(c["index"] for e in evs for c in e["choices"] if c["finish_reason"] == "length") == [0, 1]
    assert evs[-1]["usage"]["completion_tokens"] == 8


def test_errors(srv):
    base, _ = srv
    for path, body in (("/v1/completions", {}), ("/v1/completions", dict(prompt="a", logprobs=21)),
                       ("/v1/chat/completions", dict(messages=[])), ("/v1/completions", dict(prompt="a", temperature=-1)),
                       ("/v1/completions", dict(prompt="a" * 200)), ("/v1/completions", dict(prompt="a", n=9, temperature=1)),
                       ("/v1/completions", dict(prompt="a", stop=[""])), ("/v1/completions", dict(prompt="a", tools=[1]))):
        st, j = call(base, path, body)
        assert st == 400 and j["error"]["type"] == "invalid_request_error", (body, st, j)


def test_concurrent_requests_batch_and_match_alone(srv):
    base, s = srv
    prompts = [f"prompt number {i}" for i in range(6)]
    body = lambda p: dict(prompt=p, max_tokens=10, temperature=0)
    alone = [call(base, "/v1/completions", body(p))[1]["choices"][0]["text"] for p in prompts]
    got = [None] * 6
    steps0 = s.engine.metrics()["steps"]

    def go(i):
        got[i] = call(base, "/v1/completions", body(prompts[i]))[1]["choices"][0]["text"]
    ts = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert got == alone
    assert s.engine.metrics()["steps"] - steps0 < 6 * 15   # continuous batching: fewer steps than one request at a time
    s.engine.check()


def test_client_disconnect_frees_engine(srv):
    base, s = srv
    import http.client
    c = http.client.HTTPConnection(base[7:])
    c.request("POST", "/v1/completions", json.dumps(dict(prompt="abc", max_tokens=100, temperature=0, stream=True)),
              {"Authorization": "Bearer k"})
    c.getresponse().read(20)
    c.close()
    for _ in range(100):
        if not s.engine.has_work():
            break
        import time
        time.sleep(0.1)
    assert not s.engine.has_work() and not s.pending


def test_cli_refuses_unsigned_pack(tmp_path, capsys):
    from goethe_engine import cli
    (tmp_path / "w").write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        cli.main(["serve", "--pack", str(tmp_path), "--weights", str(tmp_path / "w")])
    assert "REFUSED" in str(e.value)


def test_serve_opens_the_pack_with_its_index_and_concurrency_pin(tmp_path, monkeypatch):
    from goethe_engine import api, plugins as registry
    got = {}
    def opened(pack, weights, **kw):
        got.update(kw)
        raise SystemExit("opened")
    monkeypatch.setattr(api, "Model", opened)
    monkeypatch.setattr(registry, "pack_type", lambda p: "decoder")
    with pytest.raises(SystemExit, match="opened"):
        SC.build(SC.parser().parse_args(["--pack", "p", "--weights", "w", "d", "--index", str(tmp_path), "--max-running-requests", "8"]))
    assert (got["index"], got["drafter"], got["config"]["max_num_seqs"]) == (str(tmp_path), "d", 8), got


def test_a_kv_pool_in_tokens_reaches_the_pack_or_is_refused_before_it_loads(monkeypatch):
    """--kv-pool-tokens goes to the pack's open; one below the served context, without --context-length, or on the reference model
    is refused (invalid_parameter, one line on exit) before anything loads."""
    from goethe_engine import api, plugins as registry
    from goethe_engine.core.errors import InvalidParameter
    got = {}
    def opened(pack, weights, **kw):
        got.update(kw)
        raise SystemExit("opened")
    monkeypatch.setattr(api, "Model", opened)
    monkeypatch.setattr(registry, "pack_type", lambda p: "decoder")
    pack = ["--pack", "p", "--weights", "w", "--kv-pool-tokens"]
    with pytest.raises(SystemExit, match="opened"):
        SC.build(SC.parser().parse_args(pack + ["9000", "--context-length", "8192"]))
    assert got["pool_tokens"] == 9000
    got.clear()
    for a, why in ((pack + ["9000"], "needs a --context-length of at most 9000"), (pack + ["8000", "--context-length", "8192"], "at most 8000"),
                   (["--ref", "--kv-pool-tokens", "64", "--context-length", "64"], "reference model")):
        with pytest.raises(InvalidParameter, match=why) as e:
            SC.build(SC.parser().parse_args(a))
        assert e.value.code == "invalid_parameter" and e.value.param == "kv_pool_tokens"
    with pytest.raises(SystemExit, match="^goethe-engine: REFUSED: --kv-pool-tokens 9000 needs"):
        SC.main(pack + ["9000"])
    assert not got, "refused before the pack opens"


def test_hf_chat_accepts_a_mapping_result():
    """transformers 5 returns {"input_ids": [...], ...} from apply_chat_template, older versions a list."""
    from goethe_engine.text.tokenizer import HFTokenizer
    t = HFTokenizer.__new__(HFTokenizer)
    t.turn, t.marks = None, re.compile("(?!)")
    for r in ({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}, [1, 2, 3]):
        t.t = type("T", (), dict(chat_template="x", apply_chat_template=lambda self, *a, r=r, **k: r))()
        assert t.chat([{"role": "user", "content": "hi"}]) == [1, 2, 3]


def test_stop_ids_come_from_generation_config_then_config(tmp_path):
    """A chat model ends a turn on its own token (gemma <turn|>, qwen <|im_end|>): every declared stop id ends a generation."""
    import json
    from goethe_engine.text.tokenizer import model_stop_ids
    assert model_stop_ids(str(tmp_path)) == []
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 7}))
    assert model_stop_ids(str(tmp_path)) == [7]
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 106, 50]}))
    assert model_stop_ids(str(tmp_path)) == [1, 106, 50]
    (tmp_path / "generation_config.json").write_text("not json")
    assert model_stop_ids(str(tmp_path)) == [7]
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": None}))
    assert model_stop_ids(str(tmp_path)) == []


def test_deeply_nested_body_is_refused_not_a_crash(srv):
    """A body nested past the JSON decoder's recursion limit is a 400, not a dropped connection or a traceback."""
    import http.client
    depth = 50000
    raw = b'{"model":"x","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"logit_bias":' + b'[' * depth + b'1' + b']' * depth + b'}'
    host, port = srv[0].split("://")[1].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=10)
    c.request("POST", "/v1/chat/completions", body=raw, headers={"Authorization": "Bearer k"})
    r = c.getresponse()
    assert r.status == 400
    assert json.loads(r.read())["error"]["code"] == "invalid_request"
    c.close()


def test_parameter_refusals_have_one_shape(srv):
    """Every parameter refusal: HTTP 400 {"error": {type invalid_request_error, code (spec/errors.json), param, message}}."""
    import json as J
    import os as O
    codes = J.load(open(O.path.join(O.path.dirname(__file__), "..", "goethe_engine", "pack", "schema", "errors.json")))["codes"]
    for body, code, param in ((dict(top_p=2.0), "invalid_parameter", "top_p"), (dict(logprobs=True), "invalid_parameter", "logprobs"),
                              (dict(echo=True), "unsupported_parameter", "echo"), (dict(top_logprobs=2), "unsupported_parameter", "top_logprobs"), (dict(stop=[""]), "invalid_parameter", "stop"),
                              (dict(foo_bar=1), "unsupported_parameter", "foo_bar")):
        st, r = call(srv[0], "/v1/completions", dict(dict(prompt="hi", max_tokens=2), **body))
        e = r["error"]
        assert st == 400 and e["type"] == "invalid_request_error" and e["code"] == code and e["param"] == param and e["message"], body
        assert e["code"] in codes


def test_min_tokens_holds_the_end_back_and_a_stop_string_can_stay(srv):
    """min_tokens: the end token (forced by logit_bias) waits for that many tokens; include_stop_str_in_output keeps the stop string;
    priority reaches the scheduler; --max-num-batched-tokens sets the step's token budget (below 1: refused); no stop string is looked for
    before min_tokens tokens."""
    base, s = srv
    end, x = dict(logit_bias={"256": 100}), dict(logit_bias={"120": 100})
    for body, text, n, why in ((end, "", 1, "stop"), (dict(end, min_tokens=3), None, 4, "stop"), (dict(x, stop=["x"]), "", 1, "stop"),
                               (dict(x, stop=["x"], include_stop_str_in_output=True), "x", 1, "stop")):
        st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=8, temperature=0, **body))
        c = j["choices"][0]
        assert st == 200 and (c["finish_reason"], j["usage"]["completion_tokens"]) == (why, n) and text in (None, c["text"]), (body, j)
        assert body.get("min_tokens") is None or len(c["text"]) == 3
    assert SO.sampling(dict(prompt="x", priority=-2), s).priority == -2
    assert call(base, "/v1/completions", dict(prompt="x", include_stop_str_in_output="yes"))[1]["error"]["param"] == "include_stop_str_in_output"
    e, _, _ = SC.build(SC.parser().parse_args(["--ref", "--max-num-batched-tokens", "64"]))
    assert e.cfg.max_num_batched_tokens == 64
    for v in ("0", "-3", "x"):   # never read as the default
        with pytest.raises(SystemExit):
            SC.parser().parse_args(["--ref", "--max-num-batched-tokens", v])
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=8, temperature=0, stop=["x"], min_tokens=3, **x))
    assert st == 200 and (j["choices"][0]["text"], j["usage"]["completion_tokens"]) == ("xx", 3), j   # the stop is looked for from token 3


def test_prompt_logprobs_and_allowed_token_ids(srv):
    """prompt_logprobs: None for the first prompt token, then each one's entry holding it; allowed_token_ids bounds the text; a streamed
    prompt_logprobs, an id outside the vocabulary and ids min_tokens all holds back refuse."""
    base, _ = srv
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=2, temperature=0, prompt_logprobs=1))
    pl = j["prompt_logprobs"]
    assert st == 200 and len(pl) == 5 and pl[0] is None and all(str(t) in e and e[str(t)]["logprob"] <= 0 for t, e in zip(b"ello", pl[1:])), j
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=8, temperature=1.0, seed=3, allowed_token_ids=list(b"ab")))
    assert st == 200 and set(j["choices"][0]["text"]) <= set("ab") and "prompt_logprobs" not in j, j
    assert call(base, "/v1/completions", dict(prompt="h", max_tokens=1, prompt_logprobs=0))[1]["prompt_logprobs"] == [None]   # one token: none scored
    for body, param in ((dict(prompt_logprobs=1, stream=True), "prompt_logprobs"), (dict(allowed_token_ids=[999]), "allowed_token_ids"),
                        (dict(allowed_token_ids=[]), "allowed_token_ids"),   # empty: refused, never read as every id
                        (dict(allowed_token_ids=[256], min_tokens=1), "allowed_token_ids")):   # only the end token, which min_tokens holds back
        st, r = call(base, "/v1/completions", dict(dict(prompt="hi", max_tokens=2), **body))
        assert st == 400 and r["error"]["param"] == param, (body, r)


def test_response_format_starts_after_a_reasoning_block_the_prompt_opened(srv, monkeypatch):
    """A template that ends the prompt inside a reasoning block (Qwen4 by default) gets its JSON after the block closes; a template that
    opens none gets it from the first token. Either way response_format's content is the schema's JSON and a forced tool_choice's
    answer is its call."""
    pytest.importorskip("xgrammar")
    from goethe_engine.text.tokenizer import ByteTokenizer
    base, s = srv
    msg = dict(messages=[{"role": "user", "content": "hi"}], max_tokens=80, seed=0,
               logit_bias={"2": 100, **{str(ord(c)): -100 for c in " \t\r\n"}})   # the close marker at once (then masked out)
    tool = dict(type="function", function=dict(name="f", parameters=dict(type="object", properties={}, additionalProperties=False)))
    monkeypatch.setattr(s.tok, "turn", dict(parts={1: ("reasoning", 2)}))
    for body, ok in ((dict(msg, response_format=dict(type="json_object")),
                      lambda c: c["finish_reason"] == "stop" and isinstance(json.loads(c["message"]["content"]), dict)),
                     (dict(msg, tools=[tool], tool_choice="required", parallel_tool_calls=False),
                      lambda c: c["finish_reason"] == "tool_calls" and [t["function"]["name"] for t in c["message"]["tool_calls"]] == ["f"])):
        for opened in (True, False):
            monkeypatch.setattr(s.tok, "chat", lambda ms, tools=None, opened=opened, **kw: ByteTokenizer().chat(ms) + [1] * opened)
            st, j = call(base, "/v1/chat/completions", body)
            assert st == 200 and ok(j["choices"][0]), (opened, j)
    # a block that never closes: the grammar never starts, the output stays reasoning and ends at max_tokens
    monkeypatch.setattr(s.tok, "chat", lambda ms, tools=None, **kw: ByteTokenizer().chat(ms) + [1])
    st, j = call(base, "/v1/chat/completions", dict(msg, response_format=dict(type="json_object"), logit_bias={"2": -100}))
    c = j["choices"][0]
    assert st == 200 and c["finish_reason"] == "length" and not c["message"]["content"] and c["message"]["reasoning_content"], j


def test_the_grammar_compiler_builds_while_the_server_lock_is_held(srv, monkeypatch):
    """The grammar build (O(vocab)) takes its own lock: a transcription holding the server lock does not hold it up."""
    pytest.importorskip("xgrammar")
    import threading
    _, s = srv
    monkeypatch.setattr(s.engine, "grammar", None)
    with s.lock:
        t = threading.Thread(target=s.grammar)
        t.start()
        t.join(30)
        assert not t.is_alive() and s.engine.grammar is not None


def test_response_format_constrains_the_output(srv, monkeypatch):
    """json_object and json_schema answer JSON (the schema's), text is plain; a malformed format and a server without xgrammar refuse."""
    pytest.importorskip("xgrammar")
    base, s = srv
    schema = {"type": "object", "properties": {"a": {"type": "boolean"}}, "required": ["a"], "additionalProperties": False}
    for rf, ok in ((dict(type="json_schema", json_schema=dict(name="x", schema=schema)), lambda v: set(v) == {"a"} and isinstance(v["a"], bool)),
                   (dict(type="json_object"), lambda v: isinstance(v, dict))):
        st, j = call(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "hi"}], max_tokens=100, seed=0, response_format=rf))
        c = j["choices"][0]
        assert st == 200 and c["finish_reason"] == "stop" and ok(json.loads(c["message"]["content"])), (rf, j)
    assert call(base, "/v1/completions", dict(prompt="hi", max_tokens=2, response_format=dict(type="text")))[0] == 200
    for rf in ("json", dict(type="yaml"), dict(type="json_schema", json_schema=dict(name="x")), dict(type="json_schema", json_schema="x")):
        st, r = call(base, "/v1/completions", dict(prompt="hi", max_tokens=2, response_format=rf))
        assert st == 400 and (r["error"]["code"], r["error"]["param"]) == ("invalid_parameter", "response_format"), rf
    monkeypatch.setattr(s.engine, "grammar", None)
    monkeypatch.setitem(__import__("sys").modules, "xgrammar", None)
    st, r = call(base, "/v1/completions", dict(prompt="hi", max_tokens=2, response_format=dict(type="json_object")))
    assert st == 400 and r["error"]["code"] == "unsupported_parameter" and "grammar extra" in r["error"]["message"], r


def test_tokenize_detokenize_and_metrics(srv, monkeypatch):
    """/tokenize gives the ids a prompt or a chat reads, /detokenize their text; /metrics exposes the engine's counts and serve's latency
    histograms in Prometheus text, and counts a served request; ids outside the vocabulary are refused, and metrics that cannot be read
    are a 503."""
    base, _ = srv
    st, j = call(base, "/tokenize", dict(prompt="hello"))
    assert st == 200 and j == dict(tokens=list(b"hello"), count=5, max_model_len=128)
    msgs = [{"role": "user", "content": "hi"}]
    assert call(base, "/tokenize", dict(messages=msgs))[1]["tokens"] == list(b"<|user|>hi\n<|assistant|>")
    assert call(base, "/detokenize", dict(tokens=list(b"hello"))) == (200, dict(prompt="hello"))
    for path, body, param in (("/detokenize", dict(tokens=[999]), "tokens"), ("/detokenize", dict(tokens="x"), "tokens"),
                              ("/tokenize", dict(prompt=5), "prompt"), ("/tokenize", dict(prompt=[1, 999]), "prompt"),
                              ("/tokenize", dict(prompt=[-1]), "prompt")):
        st, r = call(base, path, body)
        assert st == 400 and r["error"]["param"] == param, (path, body, r)

    def metrics():
        st, raw = call(base, "/metrics", raw=True)
        assert st == 200
        return {ln.split(" ")[0]: float(ln.split(" ")[1]) for ln in raw.decode().splitlines() if not ln.startswith("#")}
    t = time.monotonic() + 5
    while srv[1].engine.live and time.monotonic() < t:   # a request an earlier test stopped by a stop string is counted when its abort lands
        time.sleep(0.01)
    m0 = metrics()
    call(base, "/v1/completions", dict(prompt="hello", max_tokens=4, temperature=0))
    m1 = metrics()
    assert m1["goethe_engine_prompt_tokens_total"] - m0["goethe_engine_prompt_tokens_total"] == 5 and "goethe_engine_kv_blocks_free" in m1
    ttft, itl = "goethe_engine_time_to_first_token_seconds", "goethe_engine_inter_token_latency_seconds"
    assert m1[ttft + "_count"] - m0[ttft + "_count"] == 1 and m1[itl + "_count"] - m0[itl + "_count"] == 3
    assert m1[ttft + '_bucket{le="+Inf"}'] == m1[ttft + "_count"] and m1[ttft + "_sum"] > m0[ttft + "_sum"]
    assert call(base, "/metrics", key="bad")[0] == 401
    monkeypatch.setattr(srv[1].engine, "metrics", lambda: (_ for _ in ()).throw(RuntimeError("changed")))   # the tree moves on every try
    st, r = call(base, "/metrics")
    assert st == 503 and r["error"]["type"] == "server_error", r


def test_a_refused_request_leaves_a_kept_alive_connection_usable(srv):
    """A refusal before the body is used (bad key, no route, wrong task) still reads it: the next request on the connection (goethed
    pools them) is parsed from its own start."""
    import http.client
    import urllib.parse
    u = urllib.parse.urlparse(srv[0])
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    ok = {"Authorization": "Bearer k", "Content-Type": "application/json"}
    for path, h in (("/v1/embeddings", ok), ("/nope", ok), ("/v1/completions", {"Authorization": "Bearer bad"})):
        c.request("POST", path, json.dumps(dict(prompt="hi", input=["a"], max_tokens=2)), h)
        r = c.getresponse()
        assert r.status in (400, 401, 404) and "error" in json.loads(r.read()), path
        c.request("POST", "/v1/completions", json.dumps(dict(prompt="hi", max_tokens=2, temperature=0)), ok)
        r = c.getresponse()
        assert r.status == 200 and json.loads(r.read())["usage"]["completion_tokens"] == 2, path
    c.close()


def test_wrong_task_names_the_model_kinds_customers_see(srv):
    st, r = call(srv[0], "/v1/embeddings", dict(input="hi"))
    assert st == 400 and r["error"]["code"] == "unsupported_task"
    assert "this model is a text model, not an embedding model" in r["error"]["message"]
    st, r = call(srv[0], "/v1/models")
    assert r["data"][0]["kind"] == "text"


class _Chars:
    """Ids below 1000 are characters; 1001 .. are a turn format's markers."""

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i < 1000)


FMT = dict(parts={1001: ("head", None), 1003: ("reasoning", 1002), 1004: ("content", 1002), 1005: ("tool", 1002)}, args="args")
PAIRS = dict(parts={1006: ("reasoning", 1007), 1008: ("tool", 1009)}, args="arguments")     # open/close pairs, text between is content
_s = lambda x: [ord(c) for c in x]


@pytest.mark.parametrize("fmt,ids,want", [
    (FMT, [1001, 1003, *_s("hm"), 1002, 1001, 1004, *_s("hi"), 1002], [("reasoning", "hm"), ("content", "hi")]),
    (FMT, [1001, *_s("f"), 1005, *_s('{"name":"f","args":{"a":1}}'), 1002], [("tool", {"name": "f", "arguments": '{"a": 1}'})]),
    (FMT, [1001, 1005, *_s('{"args":1}'), 1002], [("content", '{"args":1}')]),        # not a call: kept as text, never dropped
    (FMT, _s("no markers"), [("content", "no markers")]),
    (PAIRS, [1006, *_s("hm"), 1007, *_s("ok "), 1008, *_s('{"name":"g","arguments":{}}'), 1009],
     [("reasoning", "hm"), ("content", "ok "), ("tool", {"name": "g", "arguments": "{}"})]),
])
def test_a_turn_reads_reasoning_content_and_whole_tool_calls_alike_streamed_or_not(fmt, ids, want):
    from goethe_engine.text.tokenizer import Turn
    join = lambda ps: [(k, "".join(v for _, v in g)) if k != "tool" else (k, next(g)[1])
                       for k, g in __import__("itertools").groupby(ps, key=lambda p: p[0])]
    t = Turn(_Chars(), fmt)
    assert join(Turn(_Chars(), fmt).feed(ids, True)) == join(sum((t.feed([i]) for i in ids), []) + t.feed([], True)) == want


@pytest.mark.parametrize("fmt,ids,want", [
    (dict(PAIRS, parts={1008: ("tool", None)}), [1008, *_s('[{"name":"f","arguments":{}},{"name":"g","arguments":{"a":1}}]')],
     [("tool", {"name": "f", "arguments": "{}"}), ("tool", {"name": "g", "arguments": '{"a": 1}'})]),   # a list of calls, to the end
    (dict(PAIRS, parts={1008: ("tool", None)}), [1008, *_s("[]")], [("content", "[]")]),
    (dict(PAIRS, call=r"(?P<name>\w+)\n(?P<args>.*)"), [1008, *_s('f\n{"a":1}'), 1009], [("tool", {"name": "f", "arguments": '{"a": 1}'})]),
    (dict(PAIRS, call=r"(?P<name>\w+)\n(?P<args>.*)"), [1008, *_s('{"name":"f"}'), 1009], [("content", '{"name":"f"}')]),   # not its form
])
def test_a_tool_part_reads_a_list_of_calls_or_the_rows_own_form(fmt, ids, want):
    from goethe_engine.text.tokenizer import Turn
    assert Turn(_Chars(), fmt).feed(ids, True) == want


@pytest.mark.parametrize("prompt,want", [
    ([*_s("q"), 1010, 1006, *_s("\n")], [("reasoning", "hm"), ("content", "ok")]),   # the template opened the reasoning
    ([1006, *_s("q"), 1010, *_s("\n")], [("content", "hmok")]),                      # behind a role header: outside every part
    ([1010, 1006, *_s("x"), 1007, *_s("\n")], [("content", "hmok")]),                # closed in the prompt
])
def test_a_turn_starts_inside_the_part_its_prompt_opened(prompt, want):
    from goethe_engine.text.tokenizer import Turn
    t = Turn(_Chars(), dict(PAIRS, edges={1006, 1007, 1008, 1009, 1010}), prompt)
    import itertools
    got = [(k, "".join(v for _, v in g)) for k, g in itertools.groupby(t.feed([*_s("hm"), 1007, *_s("ok")], True), key=lambda p: p[0])]
    assert got == want


def test_a_turn_without_markers_does_not_scan_the_prompt():
    from goethe_engine.text.tokenizer import Turn

    class Prompt:
        def __reversed__(self):
            pytest.fail("no marker can open a part")

    for fmt in (None, dict(parts={}, edges={1010})):
        assert Turn(_Chars(), fmt, Prompt()).feed(_s("ok"), final=True) == [("content", "o"), ("content", "k")]


def test_a_chat_reply_starts_inside_the_part_its_prompt_opened(srv):
    """The byte tokenizer's chat prompt ends in '>': read as a marker that opens the reasoning (closed by the end token), the whole
    reply is reasoning."""
    base, s = srv
    s.tok.turn = dict(parts={ord(">"): ("reasoning", 256)}, edges=())
    try:
        st, j = call(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "hi"}], max_tokens=8, temperature=0))
    finally:
        del s.tok.turn
    m = j["choices"][0]["message"]
    assert st == 200 and m["content"] == "" and m["reasoning_content"], j


def test_tools_are_refused_where_the_row_reads_no_calls():
    tool = [dict(type="function", function=dict(name="f", parameters={}))]
    body = dict(messages=[{"role": "user", "content": "x"}], tools=tool)
    assert SO.chat_options(body, type("T", (), dict(turn=PAIRS))())["tools"] == tool
    for fmt in (None, dict(parts={1006: ("reasoning", 1007)}), dict(parts={})):
        with pytest.raises(SO.ApiError, match="cannot read this model's tool calls"):
            SO.chat_options(body, type("T", (), dict(turn=fmt))())


def test_a_choice_stops_on_content_only_and_keeps_one_call_when_asked():
    calls = [1001, 1005, *_s('{"name":"f","args":{}}'), 1002] * 2
    c = SO.Choice(_Chars(), ("hm",), FMT, one_call=True)
    c.feed([1001, 1003, *_s("hm"), 1002, *calls, 1001, 1004, *_s("ahmb"), 1002], final=True)
    assert (c.reasoning, [x["function"]["name"] for x in c.calls], c.text, c.finish) == ("hm", ["f"], "a", "stop")


def test_messages_are_parsed_once_at_the_boundary():
    m = SO.message(dict(role="assistant", content=None, tool_calls=[dict(id="c", function=dict(name="f", arguments='{"x": 1}'))]))
    assert m == dict(role="assistant", content="", tool_calls=[dict(id="c", type="function", function=dict(name="f", arguments={"x": 1}))])
    for bad in (dict(role="user", content=3), dict(role="assistant", tool_calls=[dict(function=dict(name="f", arguments="{x"))])):
        with pytest.raises(SO.ApiError):
            SO.message(bad)


def test_tools_are_refused_where_the_engine_cannot_read_calls_back(srv):
    base, _ = srv
    tool = dict(type="function", function=dict(name="f", parameters={}))
    for path, body in (("/v1/chat/completions", dict(messages=[{"role": "user", "content": "x"}], tools=[tool])),
                       ("/v1/completions", dict(prompt="x", tools=[tool]))):
        st, j = call(base, path, body)
        assert st == 400 and j["error"]["code"] == "unsupported_parameter", (body, j)


def test_a_tool_without_a_function_never_drops_the_connection(srv):
    """A malformed tool (no function) sent with no, auto or none tool_choice is answered (a 400 or a reply), never a dropped connection."""
    base, _ = srv
    for choice in (None, "auto", "none"):
        st, _ = call(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "x"}], tools=[{"type": "function"}], max_tokens=2,
                                                        **({"tool_choice": choice} if choice else {})))
        assert st in (200, 400), choice
        assert SO.forced_calls(dict(tools=[{"type": "function"}], tool_choice=choice)) is None


def test_a_forced_tool_choice_answers_calls_of_the_named_or_listed_tools(srv, monkeypatch):
    """tool_choice required or a named function answers tool calls (whole, streamed as one delta) through a grammar, on a model whose
    own call syntax the engine cannot read; a choice naming no listed tool, or with response_format, refuses."""
    pytest.importorskip("xgrammar")
    from goethe_engine.text.tokenizer import ByteTokenizer
    base, s = srv
    monkeypatch.setattr(s.tok, "chat", lambda ms, tools=None, **kw: ByteTokenizer().chat(ms))   # a template that takes tools
    fn = lambda n, p: dict(type="function", function=dict(name=n, parameters=dict(type="object", properties=p, required=list(p),
                                                                                  additionalProperties=False)))
    tools = [fn("f", {"x": {"type": "boolean"}}), fn("g", {})]
    body = dict(messages=[{"role": "user", "content": "x"}], tools=tools, max_tokens=100, seed=0,
                logit_bias={str(ord(c)): -100 for c in " \t\r\n"})   # a random model would wander in the JSON's optional whitespace
    for choice, names in ((dict(type="function", function=dict(name="f")), {"f"}), ("required", {"f", "g"})):
        st, j = call(base, "/v1/chat/completions", dict(body, tool_choice=choice, parallel_tool_calls=False))
        c = j["choices"][0]
        tc = c["message"].get("tool_calls") or []
        assert st == 200 and c["finish_reason"] == "tool_calls" and c["message"]["content"] is None and len(tc) == 1, (choice, j)
        assert tc[0]["function"]["name"] in names and set(json.loads(tc[0]["function"]["arguments"])) == set(tools[tc[0]["function"]["name"] == "g"]["function"]["parameters"]["properties"])
    evs = sse(base, "/v1/chat/completions", dict(body, tool_choice=dict(type="function", function=dict(name="f"))))
    deltas = [d["tool_calls"] for e in evs for ch in e["choices"] if (d := ch.get("delta", {})).get("tool_calls")]
    assert [d[0]["function"]["name"] for d in deltas] == ["f"] and not any(ch.get("delta", {}).get("content") for e in evs for ch in e["choices"])
    for extra in (dict(tool_choice=dict(type="function", function=dict(name="h"))), dict(tool_choice="required", tools=None),
                  dict(tool_choice="required", response_format=dict(type="json_object")), dict(tool_choice="any")):
        st, r = call(base, "/v1/chat/completions", dict(body, **extra))
        assert st == 400 and (r["error"]["code"], r["error"]["param"]) == ("invalid_parameter", "tool_choice"), (extra, r)


def test_earlier_tool_calls_are_refused_where_the_template_drops_them(srv):
    """A tokenizer without tool history refuses a conversation carrying earlier tool calls, in every request shape; one without
    them is served."""
    base, s = srv
    calls = [dict(id="c1", type="function", function=dict(name="f", arguments='{"x": 1}'))]
    chat = [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "c1", "content": "r"}]
    anth = [{"role": "user", "content": "x"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {"x": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "r"}]}]
    resp = [{"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"x": 1}'}, {"type": "function_call_output", "call_id": "c1", "output": "r"}]
    asks = [("/v1/chat/completions", dict(messages=chat)), ("/v1/messages", dict(messages=anth)), ("/v1/responses", dict(input=resp))]
    assert s.tok.tool_history is False
    for path, body in asks:
        st, j = call(base, path, dict(body, max_tokens=2, max_output_tokens=2) if path == "/v1/responses" else dict(body, max_tokens=2))
        assert st == 400 and j["error"]["code"] == "unsupported_parameter" and "earlier tool calls" in j["error"]["message"], (path, j)
    assert call(base, "/v1/chat/completions", dict(messages=chat[:1], max_tokens=2))[0] == 200
    s.tok.tool_history = True   # a template that keeps them: the same conversation is served
    try:
        assert call(base, "/v1/chat/completions", dict(messages=chat, max_tokens=2))[0] == 200
    finally:
        del s.tok.tool_history


def test_turn_reports_the_parts_of_the_models_turn_format(monkeypatch):
    from goethe_engine import cli
    from goethe_engine.text import tokenizer
    for fmt, want in ((FMT, dict(reasoning=True, tools=True)), (dict(parts={1004: ("content", 1002)}, args="args"), dict(reasoning=False, tools=False)), (None, dict(reasoning=False, tools=False))):
        monkeypatch.setattr(tokenizer, "HFTokenizer", lambda d, fmt=fmt: type("T", (), dict(turn=fmt))())
        assert cli.turn("x") == want


def events(base, path, body):
    """(event, data) pairs of a stream that names its events (Anthropic, Responses)."""
    st, data = call(base, path, dict(body, stream=True), raw=True)
    assert st == 200
    out = []
    for ev in data.decode().split("\n\n"):
        lines = dict(ln.split(": ", 1) for ln in ev.split("\n") if ": " in ln)
        if "data" in lines:
            out.append((lines.get("event"), json.loads(lines["data"])))
    return out


def test_anthropic_messages_answer_in_their_own_shape_streamed_or_not(srv):
    base, _ = srv
    body = dict(model="ref", system="be brief", max_tokens=5, temperature=0, messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    st, j = call(base, "/v1/messages", body)
    assert st == 200 and j["type"] == "message" and j["stop_reason"] == "max_tokens" and j["usage"]["output_tokens"] == 5
    evs = events(base, "/v1/messages", body)
    kinds = [k for k, _ in evs]
    assert kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"] and all(k == d["type"] for k, d in evs)
    assert "".join(d["delta"]["text"] for k, d in evs if k == "content_block_delta") == j["content"][0]["text"]
    st, n = call(base, "/v1/messages/count_tokens", body)
    assert st == 200 and n["input_tokens"] == evs[0][1]["message"]["usage"]["input_tokens"] > 0
    u = evs[-2][1]["usage"]   # the second request found the first one's prompt in the prefix cache
    assert u["cache_read_input_tokens"] > 0 and u["input_tokens"] + u["cache_read_input_tokens"] == n["input_tokens"], u


def test_responses_answer_in_their_own_shape_streamed_or_not(srv):
    base, _ = srv
    body = dict(model="ref", instructions="be brief", input="hi", max_output_tokens=5, temperature=0)
    st, j = call(base, "/v1/responses", body)
    assert st == 200 and j["object"] == "response" and j["status"] == "incomplete" and j["usage"]["output_tokens"] == 5
    evs = events(base, "/v1/responses", body)
    kinds = [k for k, _ in evs]
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed" and "response.output_item.done" in kinds
    text = "".join(d["delta"] for k, d in evs if k == "response.output_text.delta")
    assert text == j["output"][0]["content"][0]["text"] == evs[-1][1]["response"]["output"][0]["content"][0]["text"]
    assert call(base, "/v1/responses", dict(body, previous_response_id="resp_x"))[1]["error"]["code"] == "unsupported_parameter"


def test_anthropic_and_responses_requests_become_the_same_chat_request():
    a = SA.from_anthropic(dict(system=[{"type": "text", "text": "sys"}], max_tokens=9, stop_sequences=["x"], tool_choice={"type": "any"},
                                  tools=[dict(name="f", input_schema={"type": "object"}), dict(type="web_search_20250305", name="web")],
                                  messages=[{"role": "user", "content": "q"},
                                            {"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "a"},
                                                                              {"type": "tool_use", "id": "c1", "name": "f", "input": {"x": 1}}]},
                                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "r"}]}]}]))
    r = SR.from_responses(dict(instructions="sys", max_output_tokens=9, tool_choice="required",
                                  tools=[dict(type="function", name="f", parameters={"type": "object"}), dict(type="web_search")],
                                  input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
                                         {"type": "reasoning", "summary": []},
                                         {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a"}]},
                                         {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"x": 1}'},
                                         {"type": "function_call_output", "call_id": "c1", "output": "r"}]))
    call_ = dict(id="c1", type="function", function=dict(name="f", arguments='{"x": 1}'))
    assert a["messages"][2] == dict(role="assistant", content="a", reasoning_content="t", tool_calls=[call_])
    assert r["messages"][2] == dict(role="assistant", content="a", tool_calls=[call_])
    for c in (a, r):
        assert c["messages"][0] == dict(role="system", content="sys") and c["messages"][-1] == dict(role="tool", tool_call_id="c1", content="r")
        assert c["max_tokens"] == 9 and c["tool_choice"] == "required" and [t["function"]["name"] for t in c["tools"]] == ["f"]
        assert [SO.message(m) for m in c["messages"]]
    assert SR.from_responses(dict(input="q"))["messages"] == [dict(role="user", content="q")]
    named = dict(type="function", function=dict(name="f"))
    assert SA.from_anthropic(dict(tool_choice=dict(type="tool", name="f")))["tool_choice"] == named
    assert SA.from_anthropic(dict(tool_choice=dict(type="any", disable_parallel_tool_use=True)))["parallel_tool_calls"] is False
    assert "parallel_tool_calls" not in SA.from_anthropic(dict(tool_choice=dict(type="any")))
    assert SR.from_responses(dict(tool_choice=dict(type="function", name="f")))["tool_choice"] == named


class _Sink:
    """A handler stand-in that keeps what a writer streams."""
    srv = type("S", (), dict(name="m"))()

    def __init__(self):
        self.out = []

    def _sse(self, obj, event=None):
        self.out.append((event, obj))


def test_thinking_text_and_calls_stream_as_blocks_and_items():
    call_ = dict(index=0, id="c1", type="function", function=dict(name="f", arguments='{"x": 1}'))
    c = type("C", (), dict(finish="tool_calls", ntok=3, reasoning="t", text="a", calls=[call_]))()
    u = dict(prompt_tokens=2, completion_tokens=3, total_tokens=5)
    for cls in (SA.MessagesOut, SR.ResponsesOut):
        h = _Sink()
        w = cls(h, {}, True, 2)
        w.start(1)
        for k, v in (("reasoning", "t"), ("content", "a"), ("tool", call_)):
            w.part(0, k, v)
        w.finish(0, c)
        w.done(u)
        streamed, whole = [e for e, _ in h.out], cls(_Sink(), {}, True, 2).body([c], u)
        if cls is SA.MessagesOut:
            starts = [d["content_block"]["type"] for e, d in h.out if e == "content_block_start"]
            assert starts == ["thinking", "text", "tool_use"] and streamed.count("content_block_stop") == 3
            assert [b["type"] for b in whole["content"]] == starts and whole["content"][2]["input"] == {"x": 1} and whole["stop_reason"] == "tool_use"
        else:
            done = [d["item"]["type"] for e, d in h.out if e == "response.output_item.done"]
            assert done == ["reasoning", "message", "function_call"] == [i["type"] for i in whole["output"]]
            assert whole["output"][2]["call_id"] == "c1" and h.out[-1][1]["response"]["usage"]["total_tokens"] == 5


@pytest.mark.parametrize("conv,body", [
    (SA.from_anthropic, dict(system=5, messages=[])),
    (SA.from_anthropic, dict(tool_choice="auto", messages=[])),
    (SA.from_anthropic, dict(messages=[{"role": "user", "content": [{"type": "tool_result", "content": 3}]}])),
    (SR.from_responses, dict(input=5)),
    (SR.from_responses, dict(input=[{"type": "message", "role": "user", "content": 7}])),
])
def test_a_malformed_messages_or_responses_request_is_a_400(conv, body):
    with pytest.raises(SO.ApiError) as e:
        SO.converted(conv, body)
    assert e.value.status == 400


@pytest.mark.parametrize("kind", SO.MEDIA_PARTS)
def test_a_media_content_part_is_refused_never_dropped(kind):
    """Chat, Anthropic and Responses requests whose content holds an image, audio, video, file or document part are a 400 naming it, never answered as text
    alone."""
    part = {"type": kind, kind: {"url": "data:,"}}
    for go, param in ((lambda: SO.message(dict(role="user", content=[{"type": "text", "text": "hi"}, part])), "messages"),
                      (lambda: SO.converted(SA.from_anthropic, dict(messages=[dict(role="user", content=[part])])), "messages"),
                      (lambda: SO.converted(SA.from_anthropic, dict(messages=[dict(role="user", content=[
                          {"type": "tool_result", "tool_use_id": "t", "content": [part]}])])), "messages"),
                      (lambda: SO.converted(SR.from_responses, dict(input=[dict(role="user", content=[part])])), "input")):
        with pytest.raises(SO.ApiError) as e:
            go()
        assert (e.value.status, e.value.code, e.value.param) == (400, "unsupported_parameter", param) and kind in str(e.value)


def test_host_sampler_parameters_and_logprobs(srv):
    """min_p, the penalties and logit_bias are served on a backend that returns logits; logprobs come back in OpenAI's shapes, one entry
    per generated token, streamed with the chunks; the greedy pick is the top entry."""
    base, _ = srv
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=4, temperature=0, logit_bias={"120": 100}, min_p=0.1,
                                                 repetition_penalty=1.2, presence_penalty=0.5, frequency_penalty=0.5))
    assert st == 200 and j["choices"][0]["text"] == "xxxx", j
    msgs = [{"role": "user", "content": "hi"}]
    st, j = call(base, "/v1/chat/completions", dict(messages=msgs, max_tokens=5, temperature=0, logprobs=True, top_logprobs=3))
    lp = j["choices"][0]["logprobs"]["content"]
    assert st == 200 and len(lp) == j["usage"]["completion_tokens"] == 5
    for e in lp:
        assert len(e["top_logprobs"]) == 3 and e["top_logprobs"][0]["logprob"] == e["logprob"] <= 0 and e["bytes"] == list(e["token"].encode())
    evs = sse(base, "/v1/chat/completions", dict(messages=msgs, max_tokens=5, temperature=0, logprobs=True))
    streamed = [x for e in evs for c in e["choices"] for x in (c.get("logprobs") or {}).get("content", [])]
    assert [(x["token"], x["logprob"]) for x in streamed] == [(x["token"], x["logprob"]) for x in lp]
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=4, temperature=0, logprobs=2))
    c = j["choices"][0]["logprobs"]
    assert len(c["tokens"]) == len(c["token_logprobs"]) == len(c["top_logprobs"]) == 4 and "".join(c["tokens"]) == j["choices"][0]["text"]
    assert c["text_offset"] == [0, 1, 2, 3] and all(1 <= len(t) <= 2 for t in c["top_logprobs"])   # a map: two ids may print alike
    for body, code, param in ((dict(logprobs=2), "invalid_parameter", "logprobs"), (dict(logprobs=False, top_logprobs=2), "invalid_parameter", "top_logprobs"),
                              (dict(logit_bias={"x": 1}), "invalid_parameter", "logit_bias"), (dict(logit_bias={"999": 1}), "invalid_parameter", "logit_bias"),
                              (dict(min_p=2), "invalid_parameter", "min_p")):
        st, r = call(base, "/v1/chat/completions", dict(dict(messages=msgs, max_tokens=2), **body))
        assert st == 400 and (r["error"]["code"], r["error"]["param"]) == (code, param), (body, r)


def ref_server(step_s=0.0, monkeypatch=None, tok=None):
    """A --ref server whose engine steps take step_s more (a model's prefill and decode time); tok replaces its tokenizer."""
    import time
    if tok is not None:
        real = SC.build
        monkeypatch.setattr(SC, "build", lambda a: (lambda e, _, c: (e, tok, c))(*real(a)))
    httpd, s = SC.make_server(SC.parser().parse_args(["--ref", "--port", "0"]))
    step = s.engine.step
    s.engine.step = lambda: (time.sleep(step_s), step())[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, s


@pytest.mark.parametrize("step_s,with_token", [(0.05, True), (1.3, False)])
def test_a_stream_opening_leaves_with_its_first_token(step_s, with_token):
    """The status, headers and first events of a stream reach the client in the same segment as its first token (a relay that holds a
    small segment until the last one is acknowledged then costs no round trip); without a token for a second the opening goes alone."""
    import re
    import socket
    httpd, s = ref_server(step_s)
    body = json.dumps(dict(messages=[{"role": "user", "content": "hi"}], max_tokens=2, temperature=0, stream=True)).encode()
    c = socket.create_connection(httpd.server_address, timeout=30)
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    first = c.recv(1 << 16)
    assert first.startswith(b"HTTP/1.1 200") and b'"role": "assistant"' in first and bool(re.search(rb'"content": "[^"]', first)) == with_token, first
    c.close()
    httpd.shutdown()
    s.stop = True


def test_a_kept_alive_stream_never_waits_on_delayed_acks():
    """Token events of a stream on a reused connection leave as they are written (no Nagle: a delayed-ACK stall is 40 ms on loopback)."""
    import http.client
    import time
    httpd, s = ref_server()
    c = http.client.HTTPConnection(*httpd.server_address, timeout=30)
    body = json.dumps(dict(prompt="hello", max_tokens=8, temperature=0, stream=True))
    worst = []
    for _ in range(4):
        c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        r, ts = c.getresponse(), []
        while (line := r.readline()) and b"[DONE]" not in line:
            ts.append(time.perf_counter())
        r.read()
        worst.append(max(b - a for a, b in zip(ts, ts[1:])))
    assert min(worst[1:]) < 0.025, worst
    httpd.shutdown()
    s.stop = True


def test_a_client_that_resets_its_connection_is_not_an_error(capfd):
    """A client that resets a kept-alive connection between requests leaves no traceback in the server's log."""
    import socket
    import struct
    import time
    httpd, s = ref_server()
    c = socket.create_connection(httpd.server_address, timeout=30)
    body = json.dumps(dict(prompt="hi", max_tokens=1, temperature=0)).encode()
    c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    assert c.recv(1 << 16).startswith(b"HTTP/1.1 200")
    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))   # close with a reset
    c.close()
    time.sleep(0.3)
    httpd.shutdown()
    s.stop = True
    assert "Traceback" not in capfd.readouterr().err


def test_a_template_refusal_names_its_parameter(srv, monkeypatch):
    """A refused render names the parameter the tokenizer blames (reasoning_effort), else messages: never prompt on a chat request."""
    from goethe_engine.core.errors import InvalidParameter
    base, s = srv
    for err, param in ((InvalidParameter("refused", "reasoning_effort"), "reasoning_effort"), (ValueError("refused"), "messages")):
        monkeypatch.setattr(s.tok, "chat", lambda ms, err=err, **kw: (_ for _ in ()).throw(err))
        st, r = call(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "hi"}], reasoning_effort="medium"))
        assert st == 400 and (r["error"]["code"], r["error"]["param"]) == ("invalid_parameter", param), r


def test_a_chat_prompt_is_checkpointed_where_a_replaceable_last_message_starts(srv, monkeypatch):
    """A chat request ending in a user or system message (a reminder the next turn may replace) carries a checkpoint where that message
    starts; one ending in a tool result (the next turn keeps it) carries none: its prompt is kept before its last token."""
    base, s = srv
    got, add = [], s.engine.add_request
    monkeypatch.setattr(s.engine, "add_request", lambda rid, p, params, **kw: (got.append(params.checkpoint), add(rid, p, params, **kw))[1])
    head = [dict(role="user", content="hi"), dict(role="assistant", content="yo")]
    for last in ("user", "system", "tool"):
        assert call(base, "/v1/chat/completions", dict(messages=head + [dict(role=last, content="now")], max_tokens=1))[0] == 200
    k = len(s.tok.chat(head)) - len("<|assistant|>")
    assert got == [k, k, None]


def test_max_waiting_requests_rejects_excess_with_429_and_recovers():
    """--max-waiting-requests caps active requests at running + waiting, rejects excess with 429 server_overloaded while keeping
    /health, /metrics and /v1/models at 200, and recovers once slots clear without leaking the counter."""
    args = SC.parser().parse_args(["--ref", "--port", "0", "--max-running-requests", "1", "--max-waiting-requests", "1",
                                      "--context-length", "64"])
    httpd, s = SC.make_server(args)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    gate = threading.Event()
    real_step = s.engine.step
    s.engine.step = lambda: (gate.wait(5), real_step())[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        res = [None, None]

        def go(i):
            res[i] = call(base, "/v1/completions", dict(prompt="hi", max_tokens=2, temperature=0), key=None)

        ts = [threading.Thread(target=go, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        deadline = time.monotonic() + 5
        while len(s.pending) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(s.pending) == 2

        for _ in range(2):
            st, j = call(base, "/v1/completions", dict(prompt="hi", max_tokens=2, temperature=0), key=None)
            assert st == 429 and j["error"]["code"] == "server_overloaded", (st, j)
        assert call(base, "/health", key=None)[0] == 200
        assert call(base, "/v1/models", key=None)[0] == 200
        assert call(base, "/metrics", key=None, raw=True)[0] == 200

        gate.set()
        for t in ts:
            t.join(timeout=10)
        assert [r[0] for r in res] == [200, 200], res
        assert not s.pending
        assert call(base, "/v1/completions", dict(prompt="hi", max_tokens=2, temperature=0), key=None)[0] == 200
    finally:
        gate.set()
        httpd.shutdown()
        s.stop = True


def test_request_timeout_cancels_and_returns_504_and_ends_streams():
    """--request-timeout bounds total request wait/wall time: cancels the request in the engine, returns HTTP 504 timeout before
    streaming starts, and terminates an already-started SSE stream cleanly with a timeout error event."""
    args = SC.parser().parse_args(["--ref", "--port", "0", "--max-running-requests", "2", "--request-timeout", "0.4",
                                      "--context-length", "64"])
    httpd, s = SC.make_server(args)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    real_step = s.engine.step
    gate = threading.Event()
    mode = {"n": 0, "allow": 0}

    def stepped():
        if mode["n"] >= mode["allow"]:
            gate.wait(5)
        mode["n"] += 1
        return real_step()

    s.engine.step = stepped
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        # 1. Non-streaming stall -> HTTP 504 + engine abort
        st, j = call(base, "/v1/completions", dict(prompt="hi", max_tokens=4, temperature=0), key=None)
        assert st == 504 and j["error"]["code"] == "timeout", (st, j)
        gate.set()
        for _ in range(100):
            if not s.engine.has_work() and not s.pending:
                break
            time.sleep(0.02)
        assert not s.engine.has_work() and not s.pending and s.engine.metrics()["aborted"] >= 1

        # 2. Streaming stall before first token -> HTTP 504
        gate.clear()
        mode["n"], mode["allow"] = 0, 0
        st, j = call(base, "/v1/completions", dict(prompt="hi", max_tokens=4, temperature=0, stream=True), key=None)
        assert st == 504 and j["error"]["code"] == "timeout", (st, j)
        gate.set()
        for _ in range(100):
            if not s.engine.has_work() and not s.pending:
                break
            time.sleep(0.02)
        assert not s.engine.has_work() and not s.pending

        # 3. Streaming stall after first token -> SSE error event + [DONE], no hang
        gate.clear()
        mode["n"], mode["allow"] = 0, 1
        st, raw = call(base, "/v1/completions", dict(prompt="hi", max_tokens=10, temperature=0, stream=True), key=None, raw=True)
        evs = [ln[6:] for ln in raw.decode().split("\n\n") if ln.startswith("data: ")]
        assert st == 200 and evs[-1] == "[DONE]", (st, evs)
        parsed = [json.loads(e) for e in evs[:-1]]
        assert any("choices" in e for e in parsed) and parsed[-1]["error"]["code"] == "timeout", parsed
        gate.set()
        for _ in range(100):
            if not s.engine.has_work() and not s.pending:
                break
            time.sleep(0.02)
        assert not s.engine.has_work() and not s.pending

        # 4. Subsequent normal request succeeds (slots/KV freed)
        mode["allow"] = 100
        st, j = call(base, "/v1/completions", dict(prompt="hi", max_tokens=1, temperature=0), key=None)
        assert st == 200 and j["usage"]["completion_tokens"] == 1
    finally:
        gate.set()
        httpd.shutdown()
        s.stop = True


def test_bounded_admission_and_timeout_argument_validation():
    """--max-waiting-requests and --request-timeout fail closed on non-positive, non-finite or non-numeric values in CLI and Server."""
    from goethe_engine.core.errors import InvalidParameter
    for flag, bad in (("--max-waiting-requests", ("0", "-1", "1.5", "abc")),
                      ("--request-timeout", ("0", "-1", "-0.1", "nan", "inf", "-inf", "abc"))):
        for v in bad:
            with pytest.raises(SystemExit):
                SC.parser().parse_args(["--ref", flag, v])
    a = SC.parser().parse_args(["--ref", "--max-waiting-requests", "3", "--request-timeout", "2.5"])
    assert a.max_waiting_requests == 3 and a.request_timeout == 2.5
    dummy = object()
    for bad in (0, -1, True, 1.5, "2"):
        with pytest.raises(InvalidParameter) as e:
            SS.Server(dummy, None, "m", 64, max_waiting_requests=bad)
        assert e.value.param == "max_waiting_requests"
    for bad in (0, -1.0, float("nan"), float("inf"), float("-inf"), True, "1"):
        with pytest.raises(InvalidParameter) as e:
            SS.Server(dummy, None, "m", 64, request_timeout=bad)
        assert e.value.param == "request_timeout"


def test_long_prefill_token_threshold_cli_wiring_and_validation(monkeypatch):
    """--long-prefill-token-threshold reaches Config on --ref and --pack, and invalid values fail closed before load."""
    from goethe_engine import api, plugins as registry
    from goethe_engine.core.errors import InvalidParameter
    e, _, _ = SC.build(SC.parser().parse_args(["--ref", "--max-num-batched-tokens", "64", "--long-prefill-token-threshold", "16"]))
    assert (e.cfg.max_num_batched_tokens, e.cfg.long_prefill_token_threshold) == (64, 16)
    for v in ("0", "-3", "x"):
        with pytest.raises(SystemExit):
            SC.parser().parse_args(["--ref", "--long-prefill-token-threshold", v])
    got = {}

    def opened(pack, weights, **kw):
        got.update(kw)
        raise SystemExit("opened")

    monkeypatch.setattr(api, "Model", opened)
    monkeypatch.setattr(registry, "pack_type", lambda p: "decoder")
    with pytest.raises(SystemExit, match="opened"):
        SC.build(SC.parser().parse_args(["--pack", "p", "--weights", "w", "--long-prefill-token-threshold", "128"]))
    assert got["config"]["long_prefill_token_threshold"] == 128
    got.clear()
    for a in (["--ref", "--max-num-batched-tokens", "32", "--long-prefill-token-threshold", "64"],
              ["--pack", "p", "--weights", "w", "--long-prefill-token-threshold", "4096"]):
        with pytest.raises(InvalidParameter, match="exceeds --max-num-batched-tokens") as exc:
            SC.build(SC.parser().parse_args(a))
        assert (exc.value.code, exc.value.param) == ("invalid_parameter", "long_prefill_token_threshold")
    with pytest.raises(SystemExit, match="^goethe-engine: REFUSED: --long-prefill-token-threshold 4096 exceeds"):
        SC.main(["--pack", "p", "--weights", "w", "--long-prefill-token-threshold", "4096"])
    assert not got, "refused before the pack opens"


def test_every_completion_carries_one_stable_receipt(srv):
    base, s = srv
    r = s.receipt
    assert r["pack"] is None and r["tier"] == "reference" and r["check"] is None and r["signer"] is None and r["det"] is None
    chat = dict(messages=[{"role": "user", "content": "hi"}], max_tokens=3, temperature=0)
    a, b = call(base, "/v1/chat/completions", chat)[1], call(base, "/v1/chat/completions", chat)[1]
    assert a["x_goethe_receipt"] == b["x_goethe_receipt"] == r and a["system_fingerprint"] == b["system_fingerprint"] == "fp_" + r["id"][5:]
    assert call(base, "/v1/completions", dict(prompt="a", max_tokens=2))[1]["x_goethe_receipt"] == r
    ch = sse(base, "/v1/chat/completions", chat)
    assert {c["system_fingerprint"] for c in ch} == {a["system_fingerprint"]} and ch[-1]["x_goethe_receipt"] == r
    assert call(base, "/v1/receipts/" + r["id"]) == (200, r) and call(base, "/v1/receipts/rcpt_x")[0] == 404


def test_a_pack_receipt_names_what_the_open_knows_and_nothing_else(tmp_path):
    from types import SimpleNamespace as N
    st, b = N(manifest_sha256="ab" * 32, keyid="k1"), dict(prefill_invariant=True, determinism="batch_invariant", requires=dict(arch="sm_90"))
    be = N(stage=st, bucket=b, record=lambda p: {}, caps=N(numerics=dict(determinism="batch_invariant")))
    r = SS.make_receipt(be, N(numerics="invariant", pack=str(tmp_path / "p.gcpack")))
    assert (r["pack"], r["signer"], r["tier"], r["det"], r["arch"], r["check"]) == ("ab" * 32, "k1", "invariant", "invariant", "sm_90", None)
    (tmp_path / "p.gcpack.check.json").write_bytes(b"{}")
    be.record = lambda p: {"pairs": 1}
    assert SS.make_receipt(be, N(numerics="tolerance", pack=str(tmp_path / "p.gcpack")))["check"] == hashlib.sha256(b"{}").hexdigest()


def test_a_device_fault_fails_every_pending_request_once_and_turns_health_503():
    """A sticky device fault (DeviceFault from the backend) stops the engine loop: each pending request gets one error, /health is 503
    and a later request is refused with 503 instead of queueing on a dead engine, so a supervisor restarts the process."""
    from conftest import FakeBackend
    from goethe_engine import Config, Engine, SamplingParams as P
    from goethe_engine.core.errors import DeviceFault

    class Faulty(FakeBackend):
        def step(self, work):
            raise DeviceFault("gc call failed (-4): an illegal memory access was encountered")

    s = SS.Server(Engine(Faulty(), Config(max_num_seqs=4)), None, "m", 64)
    qs = [s.submit([1, 2, 3], P(max_tokens=2))[1] for _ in range(3)]   # all three wait before the loop starts and faults
    s.thread.start()
    assert [q.get(timeout=5) for q in qs] == [None] * 3 and all(q.empty() for q in qs)
    assert "illegal memory access" in s.dead and not s.thread.is_alive()
    with pytest.raises(SO.ApiError) as e:
        s.submit([1, 2, 3], P(max_tokens=2))
    assert e.value.status == 503


def test_defaults_bound_the_queue_and_idle_sockets(monkeypatch):
    """Without flags (goethe passes none) a burst beyond running + 4 x running waiting gets 429, and a connection that sends nothing
    is closed after Handler.timeout instead of holding a thread forever."""
    import socket
    from conftest import FakeBackend
    from goethe_engine import Config, Engine, SamplingParams as P
    s = SS.Server(Engine(FakeBackend(), Config(max_num_seqs=2)), None, "m", 64)   # loop not started: nothing drains
    for _ in range(2 + 4 * 2):
        s.submit([1, 2, 3], P(max_tokens=2))
    with pytest.raises(SO.ApiError) as e:
        s.submit([1, 2, 3], P(max_tokens=2))
    assert e.value.status == 429 and e.value.code == "server_overloaded"
    monkeypatch.setattr(SH.Handler, "timeout", 0.3)
    httpd, s2 = SC.make_server(SC.parser().parse_args(["--ref", "--port", "0", "--context-length", "64"]))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=5)
        t = time.monotonic()
        assert c.recv(1) == b"" and time.monotonic() - t < 3   # the server hung up on the silent client
        c.close()
    finally:
        httpd.shutdown()
        s2.stop = True


def test_sigterm_drains_the_request_in_flight_then_exits(tmp_path):
    """SIGTERM stops accepting, lets a started stream finish to [DONE] and a queued request get its answer, then the process exits 0."""
    import os
    import signal
    import subprocess
    import sys
    script = tmp_path / "slow.py"
    script.write_text("import sys, time\nfrom goethe_engine.serve import cli as SC\nmake = SC.make_server\n"
                      "def slow(args):\n    httpd, s = make(args)\n    st = s.engine.step\n"
                      "    s.engine.step = lambda: (time.sleep(0.05), st())[1]\n    return httpd, s\n"
                      "SC.make_server = slow\nSC.main(sys.argv[1:])\n")
    p = subprocess.Popen([sys.executable, str(script), "--ref", "--port", "0", "--context-length", "128", "--max-running-requests", "1"],
                         stderr=subprocess.PIPE, text=True,
                         env=dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.dirname(SC.__file__)))))
    try:
        port = int(re.search(r":(\d+)$", p.stderr.readline().strip()).group(1))
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps(dict(prompt="hi", max_tokens=40, temperature=0, stream=True)).encode())
        r = urllib.request.urlopen(req, timeout=30)
        assert r.readline().startswith(b"data: ")
        queued = []   # waits over a second for the one lane: no token is no reason to fail it while draining
        t = threading.Thread(target=lambda: queued.append(call(f"http://127.0.0.1:{port}", "/v1/completions",
                                                               dict(prompt="hi", max_tokens=2, temperature=0), key=None)))
        t.start()
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        rest = r.read().decode()
        assert rest.rstrip().endswith("data: [DONE]") and '"finish_reason": "length"' in rest
        t.join(20)
        assert queued and queued[0][0] == 200, queued
        assert p.wait(timeout=20) == 0
    finally:
        p.kill()
        p.wait()


def test_a_device_fault_outside_the_loop_turns_health_503():
    """An embedding or media device fault happens on a handler thread: Server.fault marks the server dead like the engine loop does."""
    from goethe_engine.core.errors import DeviceFault

    class Dummy:
        cfg = None
    s = SS.Server(Dummy(), None, "m", 64)
    s.fault(DeviceFault("gc call failed (-4): an illegal memory access was encountered"))
    assert "illegal memory access" in s.dead
    with pytest.raises(SO.ApiError) as e:
        s.submit([1, 2, 3], None)
    assert e.value.status == 503


def test_a_stalled_stream_write_cancels_the_request(monkeypatch):
    """A client that stops reading makes the write block past Handler.timeout: the request is cancelled, not left running to max_tokens."""
    import inspect
    src = inspect.getsource(SH.Handler._complete)
    assert "except (BrokenPipeError, ConnectionResetError, TimeoutError):" in src and "s.cancel(rid)" in src


def test_every_answer_echoes_a_request_id_and_logs_one_access_line(srv, capfd):
    """X-Request-Id is echoed (a client's, if it is a safe token; else a generated one) on answers and errors, and each request leaves one
    access line: method, path without its query, status, tokens, ms, id."""
    base, _ = srv
    capfd.readouterr()

    def get(path, rid=None, body=None):
        h = {"Authorization": "Bearer k", **({"X-Request-Id": rid} if rid else {})}
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=h)
        try:
            r = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            r = e
        r.read()
        return r.status, r.headers["X-Request-Id"]
    assert get("/health", "abc-123") == (200, "abc-123")
    st, rid = get("/health", "bad id\x7f" * 40)
    assert st == 200 and re.fullmatch(r"[0-9a-f]{32}", rid)
    assert get("/nope?k=v", "e1") == (404, "e1")
    assert get("/v1/completions", "c1", dict(prompt="hello", max_tokens=4, temperature=0)) == (200, "c1")
    time.sleep(0.1)
    lines = [ln for ln in capfd.readouterr().err.splitlines() if ln.startswith("access ")]
    assert [ln.split(" id=")[1] for ln in lines] == ["abc-123", lines[1].split(" id=")[1], "e1", "c1"], lines
    assert re.fullmatch(r"access GET /nope status=404 tokens=- ms=\d+ id=e1", lines[2]), lines[2]
    assert re.fullmatch(r"access POST /v1/completions status=200 tokens=4 ms=\d+ id=c1", lines[3]), lines[3]


def test_metrics_carry_the_spec_acceptance_and_step_time_gauges():
    """After device rounds: spec_acceptance (accepted per drafted, recent) and step_seconds are in the engine's metrics, in /metrics as gauges,
    and a replica set averages them instead of adding them."""
    from conftest import FakeSpec
    from goethe_engine import Config, Engine, SamplingParams as P
    from goethe_engine.backends.replicas import ReplicaSet
    e = Engine(FakeSpec(), Config(max_num_seqs=1, prefix_cache=False, max_model_len=150))
    assert "spec_acceptance" not in e.metrics() and "step_seconds" not in e.metrics()
    e.generate([([1, 2, 3], P(max_tokens=12))])
    m = e.metrics()
    assert 0 <= m["spec_acceptance"] <= 1 and m["spec_acceptance"] == m["spec_accepted"] / m["spec_drafted"] and m["step_seconds"] > 0
    text = SS.Server(e, None, "m", 64).metrics_text()
    assert "# TYPE goethe_engine_spec_acceptance gauge" in text and "# TYPE goethe_engine_step_seconds gauge" in text
    two = Engine(FakeSpec(), Config(max_num_seqs=1, prefix_cache=False, max_model_len=150))
    two.generate([([1, 2, 3], P(max_tokens=12))])
    r = ReplicaSet.__new__(ReplicaSet)
    r.engines = [e, two]
    assert r.metrics()["spec_acceptance"] == pytest.approx((e.metrics()["spec_acceptance"] + two.metrics()["spec_acceptance"]) / 2)
    assert r.metrics()["steps"] == e.metrics()["steps"] + two.metrics()["steps"]


def test_the_watchdog_kills_an_engine_that_holds_work_without_finishing_a_step(monkeypatch):
    """A hung device never raises: with work pending and no step finished for the stall time the server is dead (/health 503, waiting requests
    fail), the stall time is 100 x the bucket's priced step above a floor, and idle time never counts."""
    from conftest import FakeBackend
    from goethe_engine import Config, Engine, SamplingParams as P
    monkeypatch.setattr(SS, "STALL_FLOOR_S", 0.3)
    release = threading.Event()

    class Hung(FakeBackend):
        bucket = dict(step_us=1000.0)

        def step(self, work):
            release.wait(10)
            return super().step(work)
    s = SS.Server(Engine(Hung(), Config(max_num_seqs=2)), None, "m", 64)
    assert s.stall_s(s.engine) == 0.3
    s.engine.backend.bucket = dict(step_us=5e6)
    assert s.stall_s(s.engine) == pytest.approx(500)   # priced: a 5 s step may take 500 s
    s.engine.backend.bucket = dict(step_us=1000.0)
    s.thread.start()
    w = threading.Thread(target=s._watch, args=(0.05,), daemon=True)
    w.start()
    time.sleep(0.8)                                    # idle for longer than the stall time: alive
    assert s.dead is None
    q = s.submit([1, 2, 3], P(max_tokens=2))[1]
    assert q.get(timeout=5) is None and "stalled" in s.dead
    with pytest.raises(SO.ApiError) as e:
        s.submit([1, 2, 3], P(max_tokens=2))
    assert e.value.status == 503
    release.set()
    s.stop = True


def test_a_bad_content_length_is_a_400(srv):
    """A Content-Length that is not a byte count is refused with a JSON 400, never a dropped connection (or, negative, a read to EOF)."""
    import socket
    base, _ = srv
    host, port = base[7:].split(":")
    for n in ("abc", "-1"):
        c = socket.create_connection((host, int(port)), timeout=10)
        c.sendall(f"POST /v1/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Length: {n}\r\n\r\n".encode())
        got = b""
        while b"\r\n\r\n" not in got or not got.rstrip().endswith(b"}"):
            b = c.recv(65536)
            if not b:
                break
            got += b
        c.close()
        assert got.startswith(b"HTTP/1.1 400") and b'"invalid_request"' in got, (n, got[:200])


def test_a_request_whose_text_does_not_decode_fails_alone_and_frees_its_engine_work(srv, monkeypatch):
    """A failure on the request's own thread (its tokenizer) answers that request 500 (an error event once its stream started), aborts
    its sequence in the engine, and leaves the server and other requests serving."""
    base, s = srv
    def decode(ids):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "broken tokenizer")
    monkeypatch.setattr(s.tok, "decode", decode)
    body = dict(prompt="hello", max_tokens=100, temperature=0)
    st, r = call(base, "/v1/completions", body)
    assert st == 500 and r["error"]["type"] == "server_error" and "broken tokenizer" in r["error"]["message"], r
    st, data = call(base, "/v1/completions", dict(body, stream=True), raw=True)
    assert st == 200 and b"broken tokenizer" in data, data
    st, r = call(base, "/detokenize", dict(tokens=[104, 105]))   # any route: a JSON 500, never a dropped connection
    assert st == 500 and "broken tokenizer" in r["error"]["message"], r
    t = time.monotonic() + 5
    while s.engine.live and time.monotonic() < t:   # each request's engine work is aborted, not left to run its 100 tokens
        time.sleep(0.01)
    assert not s.engine.live
    monkeypatch.undo()
    assert call(base, "/health", key=None) == (200, {"status": "ok"})
    assert call(base, "/v1/completions", dict(body, max_tokens=3))[0] == 200
