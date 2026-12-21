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


def ref_engine(be=TorchBackend, seed=0, mode=None, **kw):
    return Engine(be(RefModel(seed=seed), 64, 4), Config(max_model_len=64, **kw), mode=mode)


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


from goethe_engine.errors import InvalidParameter, Refused, UnsupportedParameter


class Tier(TorchBackend):
    """The reference backend as a pack of the given determinism, with a device that would log-softmax in float32."""
    device_params = ("logprobs", "min_p")

    def __init__(self, *a, det="batch_invariant", **k):
        super().__init__(*a, **k)
        self.stage, self.bucket_ = N(), dict(determinism=det)

    @property
    def bucket(self):
        return self.bucket_


def tier_engine(det):
    return Engine(Tier(RefModel(), 64, 4, det=det), Config(max_model_len=64), mode="rl")


def test_rl_mode_returns_every_sampled_token_s_logprob_and_names_the_policy_on_the_answer():
    e, prompt = ref_engine(mode="rl"), [3, 9, 27, 5, 11]
    g = run(e, "g", prompt, max_tokens=4, temperature=1.0, seed=1)
    assert len(g.logprobs) == 4 and all(x < 0 for x, _ in g.logprobs) and g.stats["policy"] == dict(version=0, sha256=None)
    assert run(e, "h", prompt, max_tokens=4, temperature=1.0, seed=1, logprobs=2).logprobs[0][1] != []   # a request's own top n stays
    off = run(ref_engine(), "g", prompt, max_tokens=4)
    assert off.logprobs is None and "policy" not in off.stats and ref_engine().policy is None and ref_engine().admit is None


def test_rl_mode_accepts_drafts_exactly_and_refuses_what_it_cannot_reproduce():
    e = ref_engine(mode="rl")
    with pytest.raises(UnsupportedParameter) as x:
        e.add_request("r", [1, 2, 3], SP(temperature=1.0, accept="rejection"))
    assert x.value.param == "accept"
    e.add_request("x", [1, 2, 3], SP(accept="exact"))
    assert e.live["x"][0].params.accept == "exact"
    with pytest.raises(InvalidParameter):
        ref_engine(mode="nope")


@pytest.mark.parametrize("det,ok", [("tolerance", False), ("batch_invariant", True), ("exact", True)])
def test_rl_mode_refuses_a_tolerance_backend_typed(det, ok):
    if ok:
        assert tier_engine(det).policy["version"] == 0
    else:
        with pytest.raises(Refused, match="invariant"):
            tier_engine(det)


def test_rl_mode_takes_the_logprobs_row_from_the_host_even_where_the_device_can_make_it():
    assert "logprobs" in ref_engine(Tier)._dev_params and tier_engine("exact")._dev_params == {"min_p"}
