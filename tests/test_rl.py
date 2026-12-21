"""RL rollout mode: one mode over the engine's own primitives (tier gate, logprobs, scoring, weight update, consistency check)."""
from types import SimpleNamespace as N

from goethe_engine import numerics_kw as NK


def test_a_backend_tier_is_its_bucket_s_contract_and_a_packless_one_is_reference():
    be = lambda d: N(stage=N(), bucket=dict(determinism=d))
    assert [NK.tier(be(d)) for d in ("tolerance", "batch_invariant", "exact")] == ["tolerance", "invariant", "reference"]
    assert NK.tier(N()) == "reference" and NK.ORDER.index("invariant") > NK.ORDER.index("tolerance")


import pytest

from goethe_engine import Config, Engine, SamplingParams as SP
from goethe_engine.ref import RefModel, TorchBackend


def ref_engine(**kw):
    mode = kw.pop("mode", None)
    return Engine(TorchBackend(RefModel(seed=kw.pop("seed", 0)), 64, 4), Config(max_model_len=64, **kw), mode=mode) if mode else \
        Engine(TorchBackend(RefModel(seed=kw.pop("seed", 0)), 64, 4), Config(max_model_len=64, **kw))


def run(e, rid, prompt, **sp):
    e.add_request(rid, prompt, SP(**sp))
    got = N(token_ids=[], logprobs=None, prompt_logprobs=None, finish_reason=None, stats={})
    while e.has_work():
        for o in e.step():
            assert o.finish_reason != "error", o.error
            got.token_ids += o.token_ids
            got.logprobs = (got.logprobs or []) + (o.logprobs or []) if o.logprobs else got.logprobs
            got.prompt_logprobs = o.prompt_logprobs or got.prompt_logprobs
            got.finish_reason, got.stats = o.finish_reason or got.finish_reason, o.stats or got.stats
    return got


@pytest.mark.parametrize("budget", [2048, 3])   # one chunk, and chunks that split the prompt and its tail
def test_scoring_a_sequence_runs_its_prefill_and_no_decode_and_matches_the_logprobs_decoding_gave(budget):
    e, prompt = ref_engine(max_num_batched_tokens=budget), [3, 9, 27, 5, 11]
    g = run(e, "g", prompt, max_tokens=6, temperature=1.0, seed=4, logprobs=0)
    s = run(e, "s", prompt + g.token_ids, max_tokens=0, prompt_logprobs=0)
    assert s.token_ids == [] and s.finish_reason == "length" and s.logprobs is None and len(s.prompt_logprobs) == len(prompt) + 6
    assert [x[0] for x in s.prompt_logprobs[len(prompt):]] == [x[0] for x in g.logprobs]   # the same row's log-softmax, bit for bit on the reference
    assert e.metrics()["generation_tokens"] == 6 and e.sched.running == [] and e.sched.waiting == []
    e.check()


@pytest.mark.parametrize("sp,prompt", [(dict(max_tokens=0), [1, 2]), (dict(max_tokens=0, prompt_logprobs=0), [1])])
def test_a_score_needs_prompt_logprobs_and_two_tokens(sp, prompt):
    with pytest.raises(ValueError, match="max_tokens"):
        ref_engine().add_request("x", prompt, SP(**sp))
