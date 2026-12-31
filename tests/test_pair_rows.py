"""A speculative pair serves grammar, logprobs, penalties, logit_bias, min_tokens and allowed_token_ids as plain rows beside the rounds of
other requests, and never sends the runtime a round it refuses (pairfake applies rt.cu's refusals)."""
import json

import pytest

from conftest import FakeBackend, V, run, toks
from goethe_engine import Config, Engine, SamplingParams as P
from pairfake import PairFake

xgr = pytest.importorskip("xgrammar")
from goethe_engine.grammar import XGrammarCompiler  # noqa: E402
from test_grammar import EOS, SCHEMA, VOCAB, text  # noqa: E402

GRAMMAR = XGrammarCompiler(VOCAB, [EOS], V)
PLAIN = [([1, 2, 3, 4], P(max_tokens=14)), ([9, 8, 7], P(max_tokens=14))]
HOSTISH = [
    ("json", [5, 6, 7], P(max_tokens=60, grammar=("json_schema", SCHEMA))),
    ("regex", [5, 6], P(max_tokens=30, grammar=("regex", "[a-z]{3,6}"))),
    ("pen", [3, 1, 4], P(max_tokens=14, repetition_penalty=1.5, presence_penalty=0.3, frequency_penalty=0.2)),
    ("bias", [2, 7], P(max_tokens=10, logit_bias=((11, 40.0),))),
    ("lp", [8, 8, 2], P(max_tokens=9, logprobs=3, prompt_logprobs=2)),
    ("min", [4, 4], P(max_tokens=9, min_tokens=5)),
    ("allow", [6], P(max_tokens=8, allowed_token_ids=(3, 4, 5))),
]


def serve_all(be, reqs, ctx=400, **cfg):
    e = Engine(be, Config(max_model_len=ctx, **cfg), grammar=GRAMMAR, eos_ids=[EOS])
    for rid, p, sp in reqs:
        e.add_request(rid, p, sp)
    outs = run(e)
    return e, outs, {k[0]: v for k, v in toks(outs).items()}


@pytest.mark.parametrize("bitmask", [True, False])
@pytest.mark.parametrize("name,prompt,params", HOSTISH)
def test_a_cobatched_plain_row_is_token_identical_to_it_alone_and_to_a_plain_backend(name, prompt, params, bitmask):
    """Alone on the pair, co-batched with two round rows, and on a backend without rounds: the same tokens (greedy and device-masked or host)."""
    _, _, ref = serve_all(FakeBackend(64, 4), [(name, prompt, params)], max_num_seqs=1)
    _, _, alone = serve_all(PairFake(bitmask=bitmask), [(name, prompt, params)])
    be = PairFake(bitmask=bitmask)
    e, outs, mixed = serve_all(be, [("p0", *PLAIN[0]), ("p1", *PLAIN[1]), (name, prompt, params)])
    assert alone[name] == ref[name] == mixed[name], name
    assert be.rounds > 0 and e.metrics()["spec_rounds"] > 0, "the neighbours ran rounds"
    assert mixed["p0"] == serve_all(PairFake(), [("p0", *PLAIN[0])])[2]["p0"]
    if name == "lp":
        o = [x for x in outs if x.rid == name]
        assert sum(len(x.logprobs or []) for x in o) == len(mixed[name]) and [x for x in o if x.prompt_logprobs]


def test_every_kind_at_once_and_valid_json():
    be = PairFake(lanes=8, blocks=128)
    e, outs, got = serve_all(be, [("p0", *PLAIN[0])] + HOSTISH)
    assert json.loads(text(got["json"])) and set(json.loads(text(got["json"]))) == {"a", "b"}
    assert all(c in "abcdefghijklmnopqrstuvwxyz" for c in text(got["regex"])) and 3 <= len(text(got["regex"])) <= 6
    assert all(x.finish_reason != "error" for x in outs if x.finished) and be.host_steps > 0
    assert e.metrics()["errors"] == 0


def test_a_sampled_grammar_row_is_token_identical_alone_and_cobatched():
    p = P(temperature=1.0, seed=5, max_tokens=60, grammar=("json_schema", SCHEMA))
    _, _, ref = serve_all(FakeBackend(64, 4), [("j", [1, 2], p)], max_num_seqs=1)
    _, _, mixed = serve_all(PairFake(), [("p0", *PLAIN[0]), ("j", [1, 2], p), ("p1", *PLAIN[1])])
    assert mixed["j"] == ref["j"] and json.loads(text(mixed["j"]))


def test_the_fake_refuses_what_the_runtime_refuses():
    """A masked round, and a round in a step that also asks for host logits: UNSUPPORTED, as rt.cu step_ (the engine tests above never trip it)."""
    from dataclasses import replace
    import numpy as np
    from goethe_engine.backend import Work
    rnd = Work(1, [3], 0, [0], 1, spec=True, greedy=True)
    host = Work(2, [4], 0, [1], 1)
    for step in ([replace(rnd, bitmask=np.zeros(2, np.uint32))], [rnd, host]):
        with pytest.raises(RuntimeError, match="UNSUPPORTED"):
            PairFake().step(step)


@pytest.fixture
def mockpair(tmp_path, key, mocklib, monkeypatch):
    """The C mock's pair (rt.cu's refusals in gck_mock.c) with three lanes, sampling rounds and snapshot pages; its pack declares state_restore."""
    from toypack import toy_pack
    from goethe_engine.gc_c import GcBackend
    for k, v in dict(GCK_MOCK_SPEC="sample", GCK_MOCK_SPEC_LANES="3", GCK_MOCK_SPEC_STATE="1").items():
        monkeypatch.setenv(k, v)
    p, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True, mutate=lambda m: m["buckets"][0]["spec_caps"].update(state_restore=True))
    made = []

    def open_():
        made.append(GcBackend(p, w, drafter_weights=dw, sku="mock", trusted=(key.kid,)))
        return made[-1]
    yield open_
    for b in made:
        b.close()


@pytest.mark.parametrize("name,prompt,params", HOSTISH)
def test_on_the_mock_runtime_a_plain_row_beside_rounds_equals_alone_and_the_oracle(mockpair, name, prompt, params):
    """The C mock refuses what rt.cu refuses (a masked round, a round in a host-logits step): the engine's mixed step runs clean."""
    _, _, ref = serve_all(FakeBackend(64, 4), [("p0", *PLAIN[0]), ("p1", *PLAIN[1]), (name, prompt, params)])
    be = mockpair()
    assert be.spec and be.device_bitmask and be.host_rows
    e, outs, mixed = serve_all(be, [("p0", *PLAIN[0]), (name, prompt, params), ("p1", *PLAIN[1])], ctx=150)
    assert mixed[name] == ref[name] and e.metrics()["spec_rounds"] > 0 and e.metrics()["errors"] == 0
    assert mixed == ref


@pytest.mark.parametrize("cache", [True, False])
def test_forks_on_a_pair_rebuild_their_stream(mockpair, cache):
    """n>1 on a pair: the prompt's last row goes to host logits, not a round, and each other output rebuilds the stream its lane lacks."""
    sp = P(n=3, temperature=1.0, seed=4, max_tokens=12)
    want = Engine(FakeBackend(64, 4), Config(max_model_len=150)).generate([(PLAIN[0][0], sp)])
    e = Engine(mockpair(), Config(max_model_len=150, prefix_cache=cache))
    assert e.generate([(PLAIN[0][0], sp)]) == want and len(want[0]) == 3
    assert e.metrics()["errors"] == 0 and e.metrics()["spec_rounds"] > 0


def test_the_mock_refuses_masked_rounds_and_host_rounds_like_the_runtime(mockpair):
    import numpy as np
    from dataclasses import replace
    from goethe_engine.backend import Work
    be = mockpair()
    blk = [0]
    rnd = Work(1, [3], 0, blk, 1, greedy=True, spec=True)
    with pytest.raises(RuntimeError, match="no bitmask"):
        be.step([replace(rnd, greedy=False, sample=True, bitmask=np.full(2, 0xFFFFFFFF, np.uint32))])
    with pytest.raises(RuntimeError, match="device picks"):
        be.step([rnd, Work(2, [4], 0, blk, 1)])
    be.release(1)
    be.release(2)


@pytest.mark.parametrize("pair", [True, False])
def test_a_step_never_runs_more_tokens_than_the_runtimes_max_cols(tmp_path, key, mocklib, monkeypatch, pair):
    """rt.cu refuses a step of more tokens than its layout's max_cols (ARG), and the engine's default budget is 2048: the budget follows the runtime."""
    from toypack import toy_pack
    from goethe_engine.gc_c import GcBackend
    from conftest import fake_greedy
    for k, v in dict(GCK_MOCK_SPEC="sample", GCK_MOCK_MAX_COLS="24").items():
        monkeypatch.setenv(k, v)
    p, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=pair)
    be = GcBackend(p, w, drafter_weights=dw if pair else None, sku="mock", trusted=(key.kid,))
    try:
        e = Engine(be, Config(max_model_len=150 if pair else 200))
        assert be.max_cols == 24 and e.cfg.max_num_batched_tokens == 24
        prompts = [[1 + (i * 5 + j) % 50 for j in range(70)] for i in range(2)]
        got = e.generate([(q, P(max_tokens=6)) for q in prompts])
        assert got == [[fake_greedy(q, 6)] for q in prompts] and e.metrics()["errors"] == 0
    finally:
        be.close()


def test_a_pair_that_declares_state_restore_serves_a_turn_from_its_prefix_bit_equal_to_cold(mockpair):
    """Defaults only: the pack's caps say state_restore, so the cache is on; turn 2 (turn 1's prompt and reply, a new message) restores the
    snapshot turn 1 left, with another conversation between, beside a plain-row neighbour, and samples what a cold run samples (greedy, seeded,
    host-logits row)."""
    be = mockpair()
    warm, cold = Engine(be, Config(max_model_len=150)), Engine(be, Config(max_model_len=150, prefix_cache=False))
    assert warm.cfg.prefix_cache and warm.kv.snaps and not cold.cfg.prefix_cache
    t1 = [1 + i * 7 % 50 for i in range(40)]
    reply = warm.generate([(t1, P(max_tokens=8))])[0][0]
    warm.generate([([5] * 30, P(max_tokens=8))])
    t2 = t1 + reply + [3, 1, 4, 1, 5]
    ps = [P(max_tokens=8), P(max_tokens=8, temperature=0.7, seed=1), P(max_tokens=8, repetition_penalty=1.4)]
    for sp in ps:
        hit0 = warm.metrics()["prefix_hit_tokens"]
        got = warm.generate([(t2, sp)])[0]
        assert warm.metrics()["prefix_hit_tokens"] - hit0 >= len(t1), "turn 2 restored turn 1's state"
        assert got == cold.generate([(t2, sp)])[0]
    warm.check()
