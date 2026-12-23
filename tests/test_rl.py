"""RL rollout mode: one mode over the engine's own primitives (tier gate, logprobs, scoring, weight update, consistency check)."""
from dataclasses import replace
from types import SimpleNamespace as N

from goethe_engine.core import numerics as NK


def test_a_backend_tier_is_its_caps_numerics_and_no_contract_is_the_weakest():
    from goethe_engine.core.backend import Caps
    be = lambda d: N(caps=Caps(numerics=dict(contract="K1", bodies={}, desc=None, determinism=d)))
    assert [NK.tier(be(d)) for d in ("tolerance", "batch_invariant", "exact")] == ["tolerance", "invariant", "reference"]
    assert NK.tier(N()) == NK.tier(be(None)) == NK.tier(be("bitwise?")) == "tolerance" and NK.ORDER.index("invariant") > NK.ORDER.index("tolerance")
    assert NK.tier(N(stage=N(), bucket=dict(determinism="exact"))) == "tolerance"   # attributes outside the port say nothing


def test_rl_refuses_a_backend_whose_caps_numerics_says_tolerance():
    """critic-4 e4 b: a pack-less plugin states its tier only through Caps.numerics."""
    from goethe_engine.core.backend import Caps
    from goethe_engine.core.errors import Refused
    b = TorchBackend(RefModel(seed=0), 64, 4)
    b.caps = Caps(numerics=dict(contract="tolerance", bodies=[], desc="lossy"))
    assert NK.tier(b) == "tolerance"
    with pytest.raises(Refused, match="tier"):
        Engine(b, Config(max_model_len=64), mode=registry.open_mode("rl"))
    assert NK.tier(TorchBackend(RefModel(seed=0), 64, 4)) == "reference"   # the reference model says so in its caps


import pytest

from goethe_engine import Config, Engine, SamplingParams as SP, plugins as registry
from goethe_engine.backends.ref import RefModel, TorchBackend


def ref_engine(be=TorchBackend, seed=0, mode=None, **kw):
    return Engine(be(RefModel(seed=seed), 64, 4), Config(max_model_len=64, **kw), mode=None if mode is None else registry.open_mode(mode))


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


from goethe_engine.core.errors import InvalidParameter, Refused, UnsupportedParameter


class Tier(TorchBackend):
    """The reference backend as a pack of the given determinism, with a device that would log-softmax in float32."""
    def __init__(self, *a, det="batch_invariant", **k):
        super().__init__(*a, **k)
        self.caps = replace(self.caps, device_params=frozenset(("logprobs", "min_p")), numerics=dict(determinism=det))
        self.logprobs_out = {}


def tier_engine(det):
    return Engine(Tier(RefModel(), 64, 4, det=det), Config(max_model_len=64), mode=registry.open_mode("rl"))


def test_rl_mode_returns_every_sampled_token_s_logprob_and_names_the_policy_on_the_answer():
    e, prompt = ref_engine(mode="rl"), [3, 9, 27, 5, 11]
    g = run(e, "g", prompt, max_tokens=4, temperature=1.0, seed=1)
    assert len(g.logprobs) == 4 and all(x < 0 for x, _ in g.logprobs) and g.stats["policy"] == dict(version=0, sha256=None)
    assert run(e, "h", prompt, max_tokens=4, temperature=1.0, seed=1, logprobs=2).logprobs[0][1] != []   # a request's own top n stays
    off = run(ref_engine(), "g", prompt, max_tokens=4)
    assert off.logprobs is None and "policy" not in off.stats and ref_engine().policy is None and ref_engine().hooks is None


def test_rl_mode_accepts_drafts_exactly_and_refuses_what_it_cannot_reproduce():
    e = ref_engine(mode="rl")
    with pytest.raises(UnsupportedParameter) as x:
        e.add_request("r", [1, 2, 3], SP(temperature=1.0, accept="rejection"))
    assert x.value.param == "accept"
    e.add_request("x", [1, 2, 3], SP(temperature=1.0, accept="exact"))
    assert e.live["x"][0].params.accept == "exact"
    with pytest.raises(InvalidParameter):
        ref_engine(mode="nope")
    with pytest.raises(TypeError, match="open_mode"):   # the core takes the hooks; plugins resolve a name
        Engine(TorchBackend(RefModel(), 64, 4), Config(max_model_len=64), mode="rl")


@pytest.mark.parametrize("det,ok", [("tolerance", False), ("batch_invariant", True), ("exact", True)])
def test_rl_mode_refuses_a_tolerance_backend_typed(det, ok):
    if ok:
        assert tier_engine(det).policy["version"] == 0
    else:
        with pytest.raises(Refused, match="invariant"):
            tier_engine(det)


def test_rl_mode_takes_the_logprobs_row_from_the_host_even_where_the_device_can_make_it():
    assert "logprobs" in ref_engine(Tier)._dev_params and tier_engine("exact")._dev_params == {"min_p"}


import torch


def step_until(e, job):
    while not job.done.is_set():
        e.step()
    return job.result()


def weights(seed, vocab=64):
    return {k: t.clone() for k, t in RefModel(vocab=vocab, seed=seed).state().items()}


def test_a_weight_update_drains_what_is_queued_swaps_in_place_and_bumps_the_policy():
    e, prompt = ref_engine(mode="rl"), [3, 9, 27, 5, 11, 2, 7, 13, 4]
    old = run(ref_engine(seed=0), "a", prompt, max_tokens=5, temperature=1.0, seed=3)
    new = run(ref_engine(seed=1), "a", prompt, max_tokens=5, temperature=1.0, seed=3)
    assert old.token_ids != new.token_ids
    first = run(e, "a", prompt, max_tokens=5, temperature=1.0, seed=3)           # leaves cached prefix blocks under the old weights
    assert e.kv.cache.nodes() != [e.kv.cache.root]
    e.add_request("b", prompt, SP(max_tokens=5, temperature=1.0, seed=3))          # in flight when the update arrives: finishes on version 0
    job = e.update_weights(weights(1))
    e.add_request("c", prompt, SP(max_tokens=5, temperature=1.0, seed=3))          # queued behind it: runs on version 1
    seen, p = {}, None
    while e.has_work():
        for o in e.step():
            seen.setdefault(o.rid, []).extend(o.token_ids)
            if o.finished:
                seen[o.rid + "v"] = o.stats["policy"]["version"]
    p = job.result()
    assert first.token_ids == seen["b"] == old.token_ids and seen["c"] == new.token_ids
    assert (seen["bv"], seen["cv"], p["version"], e.policy) == (0, 1, 1, p) and len(p["sha256"]) == 64
    assert e.kv.pool.free and e.kv.cache.nodes() != [e.kv.cache.root]              # c cached its own prefix, under the new weights
    e.check()
    again = step_until(e, e.update_weights(weights(1)))                              # same weights: a new version, the same hash
    assert (again["version"], again["sha256"]) == (2, p["sha256"])
    assert step_until(e, e.update_weights(weights(0)))["sha256"] != p["sha256"] and RefModel(seed=0).state()["emb"].equal(e.backend.m.emb)


def test_a_mismatched_update_is_refused_typed_and_changes_nothing():
    e = ref_engine(mode="rl")
    w = weights(1)
    for bad, what in ((dict(w, extra=torch.zeros(1)), "extra"), ({k: v for k, v in w.items() if k != "emb"}, "emb"),
                      (dict(w, emb=w["emb"][:-1]), "emb"), (dict(w, head=w["head"].half()), "head")):
        job = e.update_weights(bad)
        e.step()
        with pytest.raises(Refused, match=what):
            job.result(1)
    assert e.policy["version"] == 0 and e.backend.m.emb.equal(RefModel(seed=0).emb)


def test_non_finite_weights_are_no_policy_refused_typed_at_update_and_at_open():
    e = ref_engine(mode="rl")
    for v in (float("nan"), float("inf")):
        w = weights(1)
        w["layers.1.dn"][3, 5] = v
        job = e.update_weights(w)
        e.step()
        with pytest.raises(Refused, match="not finite: layers.1.dn"):
            job.result(1)
    assert e.policy["version"] == 0 and e.backend.m.emb.equal(RefModel(seed=0).emb)
    m = RefModel(seed=0)
    m.layers[1]["dn"][3, 5] = float("nan")
    for cache in (True, False):   # the open's own weights, whatever the prefix cache asks the open to check
        with pytest.raises(Refused, match="not finite"):
            Engine(TorchBackend(m, 64, 4), Config(max_model_len=64, prefix_cache=cache), mode=registry.open_mode("rl"))


def test_a_weight_update_needs_the_mode_and_a_backend_that_has_one():
    with pytest.raises(Refused, match="policy"):
        ref_engine().update_weights(weights(1))
    class NoUpdate(TorchBackend):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.caps = replace(self.caps, update_weights=False)
    with pytest.raises(Refused, match="in place"):
        ref_engine(NoUpdate, mode="rl").update_weights(weights(1))


def test_gc_c_refuses_a_weight_update_typed_and_gc_h_holds_no_proposal():
    """gc.h has no weight update (critic-4 R14: an unshipped proposal is not ABI): a gc-c handle's caps never claim one, so the engine
    refuses it typed."""
    import os
    from goethe_engine.backends.gc.backend import GcBackend
    assert not hasattr(GcBackend, "update_weights")
    h = open(os.path.join(os.path.dirname(__file__), "..", "abi", "gc.h")).read()
    assert "PROPOSED" not in h and "gc_update_weights" not in h and "GC_ABI_MINOR 9" in h


from goethe_engine import cli
from goethe_engine.modes import rl


class Leaky(TorchBackend):
    """Rows that depend on what is beside them: leak(work) -> an offset added to every row of the step."""
    leak = staticmethod(lambda work: 0.0)

    def step(self, work):
        out = super().step(work)
        return out + self.leak(work)


def leaky(leak, **kw):
    be = type("L", (Leaky,), dict(leak=staticmethod(leak)))
    return ref_engine(be, **kw)


def test_the_check_passes_bit_for_bit_on_the_reference_with_a_prefix_cache_and_split_chunks():
    for kw in (dict(), dict(max_num_batched_tokens=5), dict(prefix_cache=False)):
        r = rl.check(ref_engine(**kw))
        assert r["ok"] and set(r["max_abs"]) == {"batch", "phase", "score_batch"} and not any(r["max_abs"].values())
    assert r["cached_tokens"] == 0 and rl.check(ref_engine())["cached_tokens"] > 0   # the shared prefix is served from the cache


def test_the_check_names_a_row_that_depends_on_its_neighbours_or_on_its_phase():
    batch = rl.check(leaky(lambda work: 1e-3 * len(work)), tol=1e-9)
    assert not batch["ok"] and batch["max_abs"]["batch"] > 1e-9
    decode = rl.check(leaky(lambda work: 1e-3 * (len(work[0].tokens) == 1)), only=("phase",), tol=1e-9)   # a decode row is not a prefill row
    assert not decode["ok"] and decode["max_abs"]["phase"] > 1e-9 and "batch" not in decode["max_abs"]
    assert rl.check(leaky(lambda work: 1e-3 * len(work)), tol=1.0)["ok"]          # a tolerance is the caller's to give


def test_rl_mode_allows_a_prefix_cache_only_where_a_hit_is_proved_to_change_nothing():
    hit = lambda work: 1e-3 * (work[0].pos > 0 and len(work[0].tokens) > 1)   # a prefill chunk that starts past a cache hit
    with pytest.raises(Refused, match="prefix cache"):
        leaky(hit, mode="rl")
    assert leaky(hit, mode="rl", prefix_cache=False).kv.cache is None
    ok = ref_engine(mode="rl")
    assert ok.kv.cache.nodes() == [ok.kv.cache.root] and ok.metrics()["steps"] == 0 and ok.m["generation_tokens"] == 0   # the proof left no trace


def test_the_cli_checks_the_reference_model(capsys):
    assert cli.main(["rl", "check", "--ref", "--requests", "2", "--tokens", "3"]) == 0
    r = __import__("json").loads(capsys.readouterr().out)
    assert r["ok"] and r["max_abs"] == dict(batch=0.0, phase=0.0, score_batch=0.0) and r["cached_tokens"] > 0


def test_serve_refuses_the_mode_where_it_runs_no_single_decoder_engine():
    from goethe_engine.serve import cli as SC
    for flags in (["--ref", "--mode", "rl", "--ref-type", "embedding"], ["--ref", "--mode", "rl", "--dp", "2"]):
        with pytest.raises(InvalidParameter, match="--mode rl"):
            SC.build(SC.parser().parse_args(flags))
    assert SC.build(SC.parser().parse_args(["--ref", "--mode", "rl"]))[0].mode == "rl"


import threading

from test_serve import call, sse


@pytest.fixture(scope="module")
def wdir(tmp_path_factory):
    return tmp_path_factory.mktemp("weights")


@pytest.fixture(scope="module")
def rl_srv(wdir):
    from goethe_engine.serve import cli as SC
    args = SC.parser().parse_args(["--ref", "--mode", "rl", "--port", "0", "--served-model-name", "ref", "--api-key", "k",
                                      "--max-running-requests", "4", "--context-length", "128", "--rl-weights-dir", str(wdir)])
    httpd, s = SC.make_server(args)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", s
    httpd.shutdown()
    s.stop = True


def test_http_rl_mode_returns_logprobs_unasked_scores_a_prompt_and_names_the_policy(rl_srv):
    base, s = rl_srv
    st, j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=4, temperature=1.0, seed=2))
    lp = j["choices"][0]["logprobs"]
    assert st == 200 and len(lp["token_logprobs"]) == 4 and all(x < 0 for x in lp["token_logprobs"])
    assert j["x_goethe_receipt"]["policy"] == dict(version=0, sha256=None) and j["x_goethe_receipt"] == s.receipt
    st, c = call(base, "/v1/chat/completions", dict(messages=[{"role": "user", "content": "hi"}], max_tokens=3, seed=1))
    assert st == 200 and len(c["choices"][0]["logprobs"]["content"]) == 3
    evs = sse(base, "/v1/completions", dict(prompt="hi", max_tokens=2))   # streamed too
    assert sum(len(e["choices"][0]["logprobs"]["token_logprobs"]) for e in evs if e["choices"][0].get("logprobs")) == 2
    toks = s.tok.encode("hello")
    st, sc = call(base, "/v1/completions", dict(prompt=toks + [5, 6], max_tokens=0, prompt_logprobs=0, temperature=0))
    assert st == 200 and sc["usage"]["completion_tokens"] == 0 and sc["choices"][0]["finish_reason"] == "length" and len(sc["prompt_logprobs"]) == len(toks) + 2
    assert call(base, "/v1/completions", dict(prompt="hello", max_tokens=0))[0] == 400


def test_http_weight_update_swaps_the_policy_and_every_receipt_stays_served(rl_srv, wdir):
    base, s, tmp_path = *rl_srv, wdir
    ask = lambda: call(base, "/v1/completions", dict(prompt="hello", max_tokens=6, temperature=1.0, seed=2))[1]
    before = ask()
    torch.save(weights(1, 257), tmp_path / "w1.pt")
    st, j = call(base, "/v1/rl/weights", dict(weights=str(tmp_path / "w1.pt")))
    assert st == 200 and j["policy"]["version"] == 1 and len(j["policy"]["sha256"]) == 64
    after = ask()
    assert after["x_goethe_receipt"]["policy"] == j["policy"] and after["x_goethe_receipt"]["id"] == j["receipt"]
    assert after["choices"][0]["text"] != before["choices"][0]["text"]
    assert call(base, "/v1/receipts/" + before["x_goethe_receipt"]["id"])[1] == before["x_goethe_receipt"]   # the old one still resolves
    assert call(base, "/v1/receipts/" + j["receipt"])[1] == after["x_goethe_receipt"]
    for body in (dict(weights=7), dict(weights=[]), dict(), dict(weights=str(tmp_path / "missing.pt")), dict(weights="missing.pt")):
        st, e = call(base, "/v1/rl/weights", body)
        assert st == 400 and e["error"]["code"] in ("invalid_parameter", "refused"), e
    torch.save(dict(weights(1, 257), emb=torch.zeros(3)), tmp_path / "bad.pt")
    st, e = call(base, "/v1/rl/weights", dict(weights=str(tmp_path / "bad.pt")))
    assert st == 400 and e["error"]["code"] == "refused" and "emb" in e["error"]["message"] and s.engine.policy["version"] == 1
    assert call(base, "/v1/rl/weights", dict(weights="x"), key="bad")[0] == 401


def test_http_without_the_mode_has_no_weight_route_and_no_unasked_logprobs():
    from goethe_engine.serve import cli as SC
    httpd, s = SC.make_server(SC.parser().parse_args(["--ref", "--port", "0", "--context-length", "128"]))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert call(base, "/v1/rl/weights", dict(weights="x"), key=None)[0] == 404
        j = call(base, "/v1/completions", dict(prompt="hi", max_tokens=2), key=None)[1]
        assert "logprobs" not in j["choices"][0] and "policy" not in j["x_goethe_receipt"] and not s.rl
    finally:
        httpd.shutdown()
        s.stop = True


def test_rl_mode_with_a_host_drafter_keeps_every_logprob_and_exact_acceptance():
    """Speculation in rl mode: drafts verified by tree rows, accepted exactly; the check passes bit for bit and the drafter did work."""
    from goethe_engine.backends.ref import DraftLM
    from goethe_engine.models.drafters import TreeDrafter
    m = RefModel()
    e = Engine(TorchBackend(m, 64, 4), Config(max_model_len=64, spec_k=4, prefix_cache=False), drafter=TreeDrafter(DraftLM(m), "chain"), mode=registry.open_mode("rl"))
    r = rl.check(e, tokens=8)
    assert r["ok"] and not any(r["max_abs"].values()), r
    e.add_request("x", [1, 2, 3, 4], SP(max_tokens=8, temperature=1.0, seed=5))
    while e.has_work():
        e.step()
    assert e.m["spec_drafted"] > 0 and e.m["spec_accepted"] > 0
    with pytest.raises(UnsupportedParameter):
        e.add_request("y", [1, 2, 3], SP(temperature=1.0, accept="rejection"))


from goethe_engine.core.errors import DeviceFault


def test_an_abort_queued_behind_a_weight_update_is_honoured_at_once():
    """critic 1.1: the update's barrier holds new work, not aborts (a client gone, a request timeout)."""
    e = ref_engine(mode="rl")
    e.add_request("long", [3, 9, 27], SP(max_tokens=50, temperature=1.0, seed=1, ignore_eos=True))
    e.step()
    job = e.update_weights(weights(0))
    e.abort("long")
    n = 0
    while e.has_work():
        n += sum(len(o.token_ids) for o in e.step())
    assert n <= 2 and job.result(0)["version"] == 1 and e.metrics()["aborted"] == 1


def test_a_device_fault_during_an_update_is_the_job_s_error_never_a_null_policy():
    """critic 1.2: the engine stops on the fault, and whoever waits on the job sees it, not success with policy None."""
    class Boom(TorchBackend):
        def update_weights(self, w):
            raise DeviceFault("xid 79")
    e = ref_engine(Boom, mode="rl")
    job = e.update_weights({})
    with pytest.raises(DeviceFault):
        e.step()
    with pytest.raises(DeviceFault, match="xid 79"):
        job.result(0)
    assert e.policy["version"] == 0


def test_a_score_refuses_n_above_one_typed():
    """critic 1.4: a score has one answer; n=2 waited forever for a second."""
    with pytest.raises(InvalidParameter) as x:
        ref_engine().add_request("s", [3, 9, 27, 5], SP(max_tokens=0, prompt_logprobs=0, n=2, temperature=1.0))
    assert x.value.param == "n"


def test_serve_bounds_every_request_by_default():
    from goethe_engine.serve import cli as SC
    assert 0 < SC.parser().parse_args(["--ref"]).request_timeout < float("inf")


def test_http_a_score_with_n_two_answers_400_at_once(rl_srv):
    base, _ = rl_srv
    st, e = call(base, "/v1/completions", dict(prompt="hello", max_tokens=0, prompt_logprobs=0, n=2, temperature=1))
    assert st == 400 and e["error"]["param"] == "n", e


def test_rl_mode_open_turns_off_a_prefix_cache_its_check_never_hit():
    """critic 1.3: block_size 64 = max_model_len, so no prompt of the check shares a block; the check passed with cached_tokens 0 and the
    cache stayed on, unproved."""
    e = Engine(TorchBackend(RefModel(seed=0), 16, 64), Config(max_model_len=64), mode=registry.open_mode("rl"))
    assert e.kv.cache is None and e.kv.snaps is None and e.cfg.prefix_cache is False
    assert ref_engine(mode="rl").kv.cache is not None   # where the check hit, the cache stays


@pytest.mark.parametrize("kw", [dict(requests=1), dict(requests=0), dict(tokens=0), dict(tol=float("nan")), dict(tol=-1.0)])
def test_the_check_refuses_sizes_that_prove_nothing_typed(kw):
    """critic 1.3 / 1.8: one request has no neighbour and no cache hit, no token compares nothing; a NaN tolerance passes everything."""
    with pytest.raises(InvalidParameter):
        rl.check(ref_engine(), **kw)


def test_the_cli_refuses_a_vacuous_check(capsys):
    assert cli.main(["rl", "check", "--ref", "--requests", "1", "--tokens", "1"]) == 1


@pytest.mark.parametrize("kw", [dict(logit_bias=((5, 100.0),)), dict(top_k=1), dict(top_p=0.5), dict(min_p=0.1), dict(temperature=2.0),
                                dict(temperature=0.0), dict(repetition_penalty=1.2), dict(presence_penalty=1.0), dict(frequency_penalty=1.0),
                                dict(allowed_token_ids=(1, 2)), dict(min_tokens=2), dict(grammar=("regex", "a+"))])
def test_rl_mode_refuses_a_parameter_that_reshapes_the_sampling_distribution(kw):
    """critic 1.7: the returned logprob is the model's own log-softmax; a request sampled from another distribution would carry a logprob that
    is not its behaviour probability."""
    k = next(iter(kw))
    with pytest.raises(UnsupportedParameter) as x:
        ref_engine(mode="rl").add_request("r", [1, 2, 3], SP(**dict(dict(temperature=1.0), **kw)))
    assert x.value.param == k
    if k != "grammar":   # the bare engine has no grammar compiler
        ref_engine(mode="rl").add_request("s", [1, 2, 3], SP(**dict(dict(max_tokens=0, prompt_logprobs=0), **kw)))   # a score samples nothing
        ref_engine().add_request("r", [1, 2, 3], SP(**dict(dict(temperature=1.0), **kw)))


def test_http_rl_mode_refuses_logit_bias_400(rl_srv):
    base, _ = rl_srv
    st, e = call(base, "/v1/completions", dict(prompt="hello", max_tokens=2, seed=1, logit_bias={"65": 100}))
    assert st == 400 and e["error"]["code"] == "unsupported_parameter" and e["error"]["param"] == "logit_bias", e


def test_parallel_updates_leave_the_newest_policy_s_receipt_served_and_keep_a_bounded_few():
    """critic 1.6: updates answered in any wake-up order swapped the receipt in that order, so the served one could be a policy behind;
    and every replaced receipt was kept forever."""
    from goethe_engine.serve import server as SS
    def job(v):
        j = rl.Update(None, None)
        j.policy = dict(version=v, sha256=str(v))
        j.done.set()
        return j
    jobs = []
    s = SS.Server(N(mode="rl", update_weights=lambda w: jobs.pop(0)), None, "m", 64)
    s.receipt = SS.make_receipt(None, None, dict(version=0, sha256=None))
    jobs += [job(2), job(1)]          # version 2 ran last on the engine, but its waiter woke first
    s.update(["a"]), s.update(["b"])
    assert s.receipt["policy"]["version"] == 2 and {r["policy"]["version"] for r in s.old} == {0, 1}
    jobs += [job(v) for v in range(3, 400)]
    for _ in range(3, 400):
        s.update(["c"])
    assert s.receipt["policy"]["version"] == 399 and len(s.old) == SS.OLD_RECEIPTS and s.old[-1]["policy"]["version"] == 398


def test_http_a_completion_s_receipt_names_the_policy_it_ran_on_not_the_server_s_latest(rl_srv):
    """critic 1.6: the receipt was the server's current one, which a concurrent update may already have moved."""
    base, s = rl_srv
    cur = s.receipt
    s.receipt = dict(cur, policy=dict(version=999, sha256="x"))   # the server's receipt ahead of the engine, as mid-update
    try:
        j = call(base, "/v1/completions", dict(prompt="hello", max_tokens=2, seed=1))[1]
        evs = sse(base, "/v1/completions", dict(prompt="hello", max_tokens=2, seed=1))
    finally:
        s.receipt = cur
    r = j["x_goethe_receipt"]
    assert r["policy"] == s.engine.policy and r["id"] == serve_receipt_id(r) and j["system_fingerprint"] == "fp_" + r["id"][5:]
    assert [e["x_goethe_receipt"]["policy"] for e in evs if "x_goethe_receipt" in e] == [s.engine.policy]


def serve_receipt_id(r):
    from goethe_engine.serve import server as SS
    return SS.receipt_id(r)


@pytest.mark.parametrize("f", ["list.pt", "floats.pt", "tensor.pt"])
def test_http_weights_that_are_no_tensor_mapping_are_refused_typed(rl_srv, wdir, f):
    """critic 1.5: torch.save([1, 2, 3]), {name: 1.0} or a bare tensor dropped the connection (TypeError, AttributeError in the handler)."""
    base, s = rl_srv
    w = s.engine.backend.m.state()
    torch.save({"list.pt": [1, 2, 3], "floats.pt": {k: 1.0 for k in w}, "tensor.pt": torch.zeros(3)}[f], wdir / f)
    st, e = call(base, "/v1/rl/weights", dict(weights=f))
    assert st == 400 and e["error"]["code"] == "refused", e


def test_http_weights_come_only_from_the_configured_directory(rl_srv, wdir, tmp_path):
    """critic 1.5: any server path for any key holder, the loader's error echoed (/etc/passwd)."""
    base, s = rl_srv
    torch.save(weights(1, 257), tmp_path / "w.pt")
    for p in ("/etc/passwd", str(tmp_path / "w.pt"), "../" + tmp_path.name + "/w.pt"):
        st, e = call(base, "/v1/rl/weights", dict(weights=p))
        assert st == 400 and e["error"]["code"] == "refused" and "passwd" not in e["error"]["message"].replace(p, ""), e
        assert "Weights only load" not in e["error"]["message"]
    from goethe_engine.serve import cli as SC
    httpd, s2 = SC.make_server(SC.parser().parse_args(["--ref", "--mode", "rl", "--port", "0", "--context-length", "128"]))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:   # no directory configured: no file is read
        st, e = call(f"http://127.0.0.1:{httpd.server_address[1]}", "/v1/rl/weights", dict(weights=str(tmp_path / "w.pt")), key=None)
        assert st == 400 and e["error"]["code"] == "refused" and "--rl-weights-dir" in e["error"]["message"] and s2.engine.policy["version"] == 0
    finally:
        httpd.shutdown()
        s2.stop = True


def test_an_abort_removes_its_own_add_queued_behind_a_weight_update():
    """critic-3 1.1 (repro e1): a request added and aborted behind the barrier never runs: it emits nothing, holds no block, and the update
    and the next request after it complete."""
    e = ref_engine(mode="rl")
    e.add_request("a", [1, 2, 3], SP(max_tokens=6, temperature=1.0, seed=1))
    e.step()
    job = e.update_weights(weights(0))
    e.add_request("b", [4, 5, 6], SP(max_tokens=30, temperature=1.0, seed=2, ignore_eos=True))
    e.abort("b")   # the client went away while the update waits
    outs = []
    for _ in range(500):
        if not e.has_work():
            break
        outs += e.step()
    b = [o for o in outs if o.rid == "b"]
    assert sum(len(o.token_ids) for o in b) == 0 and [o.finish_reason for o in b if o.finished] == ["abort"]
    assert job.result(0)["version"] == 1 and not e.has_work() and len(e.kv.pool.free) == e.backend.geometry.num_blocks
    e.check()
    job2 = e.update_weights(weights(0))
    e.add_request("c", [7, 8, 9], SP(max_tokens=2, temperature=1.0, seed=3))
    got = []
    for _ in range(500):
        if not e.has_work():
            break
        got += e.step()
    assert job2.result(0)["version"] == 2 and [o.finish_reason for o in got if o.rid == "c" and o.finished] == ["length"]


def test_an_abort_applied_behind_the_barrier_leaves_the_inbox_so_a_retry_under_its_id_runs():
    """critic-4 e1: the barrier's abort scan applied a queued abort on every step and left it queued, so a request re-added under the
    aborted id died too."""
    e = ref_engine(mode="rl")
    e.add_request("a", [1, 2, 3], SP(max_tokens=40, temperature=1.0, seed=1, ignore_eos=True))
    e.step()
    job = e.update_weights(weights(0))
    e.add_request("b", [4, 5, 6], SP(max_tokens=3, temperature=1.0, seed=2))
    e.abort("b")
    assert [(o.rid, o.finish_reason) for o in e.step() if o.rid == "b"] == [("b", "abort")] and "abort" not in [op for op, _ in e.inbox]
    e.add_request("b", [4, 5, 6], SP(max_tokens=3, temperature=1.0, seed=2, ignore_eos=True))   # the client retries under the same id: b is not live
    outs = []
    for _ in range(500):
        if not e.has_work():
            break
        outs += e.step()
    assert job.result(0)["version"] == 1 and [o.finish_reason for o in outs if o.rid == "b" and o.finished] == ["length"]
    assert sum(len(o.token_ids) for o in outs if o.rid == "b") == 3
    e.check()
    e.kv.flush()
    assert len(e.kv.pool.free) == e.backend.geometry.num_blocks   # what the retry cached is the prefix cache's, nothing leaked


def test_a_mode_is_a_declared_hook_object_and_writes_no_engine_private(monkeypatch):
    """critic-3 R11: rl changes the engine only through the Mode hooks; a mode plugin is a Mode subclass the engine calls, nothing more."""
    import os
    import re
    from goethe_engine import plugins as registry
    from goethe_engine.core.engine import Mode
    src = open(os.path.join(os.path.dirname(rl.__file__), "rl.py")).read()
    assert not re.search(r"\be\._", src) and not re.search(r"\be\.(admit|policy|cfg|kv\.cache|kv\.snaps)\s*=", src)

    class Short(Mode):
        host_params = frozenset({"logprobs"})

        def open(self, engine):
            return False   # turns the prefix cache off

        def admit(self, p):
            return replace(p, max_tokens=2)

        def stats(self):
            return {"short": True}
    monkeypatch.setitem(registry.MODES, "short", Short)
    e = ref_engine(mode="short")
    assert not e.cfg.prefix_cache and e.kv.cache is None and e.policy is None
    g = run(e, "a", [3, 9, 27], max_tokens=9, temperature=1.0, seed=1)
    assert len(g.token_ids) == 2 and g.stats["short"]
    with pytest.raises(Refused):
        e.update_weights({})
    monkeypatch.setitem(registry.MODES, "bare", lambda: object())
    with pytest.raises(TypeError, match="Mode"):
        ref_engine(mode="bare")
