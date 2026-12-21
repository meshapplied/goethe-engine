"""RL rollout mode: one mode over the engine's own primitives (tier gate, logprobs, scoring, weight update, consistency check)."""
from types import SimpleNamespace as N

from goethe_engine import numerics_kw as NK


def test_a_backend_tier_is_its_bucket_s_contract_and_a_packless_one_is_reference():
    be = lambda d: N(stage=N(), bucket=dict(determinism=d))
    assert [NK.tier(be(d)) for d in ("tolerance", "batch_invariant", "exact")] == ["tolerance", "invariant", "reference"]
    assert NK.tier(N()) == "reference" and NK.ORDER.index("invariant") > NK.ORDER.index("tolerance")
