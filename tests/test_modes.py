import pytest

from conftest import FakeBackend, FakeSpec, FakeTokens, alone, fake_greedy, fold, row, run, toks
from goethe_engine import Config, Engine, SamplingParams as P
from goethe_engine.core.sampling import sample


def prompt(n, base=1):
    return [(base + i) % 50 + 1 for i in range(n)]


def test_device_argmax_tokens_equal_logits_path_and_sampled_rows_still_use_logits():
    reqs = [(prompt(9, i), P(max_tokens=7)) for i in range(5)] + [(prompt(6), P(temperature=1.0, seed=3, max_tokens=6))]
    a = Engine(FakeTokens(14, 2), Config(max_num_seqs=4, max_num_batched_tokens=10))
    b = Engine(FakeBackend(14, 2), Config(max_num_seqs=4, max_num_batched_tokens=10))
    for e in (a, b):
        for i, (p, sp) in enumerate(reqs):
            e.add_request(i, p, sp)
    assert toks(run(a)) == toks(run(b))
    assert a.metrics()["preemptions"] > 0


def test_verify_rows_in_token_mode_accept_like_logits_mode():
    from goethe_engine.models.drafters import NgramDrafter
    p = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2]
    a = Engine(FakeTokens(40, 2), Config(spec_k=3), drafter=NgramDrafter())
    a.add_request("a", p, P(max_tokens=10))
    assert toks(run(a))[("a", 0)] == alone(p, P(max_tokens=10))[("r", 0)]


@pytest.mark.parametrize("width", [2, 4, 8])
def test_spec_round_backend_tokens_equal_greedy_and_truncate_at_stops(width):
    be = FakeSpec(width)
    e = Engine(be, Config(max_num_seqs=1, prefix_cache=False, max_num_batched_tokens=7, max_model_len=150))
    ps = [prompt(5), prompt(20, 9), prompt(3, 30)]
    for i, p in enumerate(ps):
        e.add_request(i, p, P(max_tokens=23))
    got = toks(run(e))
    for i, p in enumerate(ps):
        assert got[(i, 0)] == fake_greedy(p, 23)
    m = e.metrics()
    assert m["spec_drafted"] > 0 and 0 < m["spec_accepted"] <= m["spec_drafted"] and m["steps"] < 3 * 23
    g = fake_greedy(ps[0], 8)
    e.eos = {g[2]}
    e.add_request("s", ps[0], P(max_tokens=23))
    out = [o for o in run(e) if o.finished][0]
    assert out.stats["completion_tokens"] == 3 and out.finish_reason == "stop"
    e.eos = set()
    e.add_request("l", ps[0], P(max_tokens=5))
    assert len(toks(run(e))[("l", 0)]) == 5


class SnapSpec(FakeSpec):
    """A pair whose stream state is lost on release and comes back from a snapshot page (a pack declaring state_restore)."""

    extra = dict(bounded=True, state_pages=2, state_restore=True)

    def __init__(self):
        super().__init__(4)
        self.saved, self.restores = {}, 0

    def save_state(self, sid, snap):
        self.saved[snap] = list(self.buf)

    def restore_state(self, snap, sid):
        self.buf, self.restores = list(self.saved[snap]), self.restores + 1

    def release(self, sid):
        self.buf = []


def test_a_pair_that_restores_snapshots_serves_the_next_turn_from_its_prefix():
    e = Engine(SnapSpec(), Config(max_model_len=150))
    t1, t2 = prompt(20), prompt(20) + prompt(8, 33)
    for rid, p in (("t1", t1), ("t2", t2)):
        e.add_request(rid, p, P(max_tokens=6))
        assert toks(run(e))[(rid, 0)] == fake_greedy(p, 6)
    assert e.backend.restores == 1 and e.metrics()["prefix_hit_tokens"] == len(t1) - 1


def test_linear_stream_backend_config_is_checked():
    for cfg in (Config(max_num_seqs=2, prefix_cache=False, max_model_len=100), Config(max_num_seqs=1, prefix_cache=True, max_model_len=100)):
        with pytest.raises(ValueError):
            Engine(FakeSpec(), cfg)
    e = Engine(FakeSpec(), Config(max_model_len=150))   # unset knobs follow the backend: one stream, no prefix cache
    assert (e.cfg.max_num_seqs, e.cfg.prefix_cache) == (1, False)
    with pytest.raises(ValueError):
        Engine(FakeSpec(), Config(max_num_seqs=1, prefix_cache=False, max_model_len=500))


@pytest.mark.parametrize("backend", [FakeBackend, FakeTokens])
def test_a_drafted_walk_stops_at_an_opened_gate_where_the_device_sampled_its_tokens(backend):
    """A gated grammar opened mid-walk: the round's tokens after the closing one are kept only where the host sampled them under the
    grammar (logits); device tokens (sampled without it) are dropped and the grammar holds from the next round."""
    import numpy as np
    from conftest import V

    class Oracle:   # drafts the greedy continuation: every round accepts all spec_k
        needs = dict(tree=False, taps=())

        def propose(self, seqs, k):
            return [fake_greedy(s.tokens, k) for s in seqs]

    only5 = type("M", (), {"mask": lambda _: np.arange(V) == 5, "accept": lambda _, t: t == 5, "done": lambda _: False})
    grammar = type("G", (), {"compile": lambda self, kind, spec: type("C", (), {"new_matcher": lambda _: only5()})()})()
    p, free = prompt(6, 0), fake_greedy(prompt(6, 0), 12)
    e = Engine(backend(64, 4), Config(spec_k=3), drafter=Oracle(), grammar=grammar)
    e.add_request("a", p, P(max_tokens=12, grammar=("x", ""), grammar_after=free[3]))   # free[1:5] is one round: the gate opens inside it
    assert free[3] not in free[:3] and toks(run(e))[("a", 0)] == free[:4] + [5] * 8


def test_bad_token_reply_fails_the_step_not_the_engine():
    class Bad(FakeTokens):
        def step(self, work):
            return [[1, 2, 3] for _ in work]

    e = Engine(Bad(16, 4), Config())
    e.add_request("a", prompt(4), P(max_tokens=3))
    assert e.step()[0].finish_reason == "error"


def test_host_sampler_parameters_take_logits_on_a_device_token_backend():
    """A request with min_p, a penalty, logit_bias or logprobs has its rows returned as logits (the device applies none of them): its
    tokens equal the logits backend's, a forcing bias wins over the device argmax, and its logprobs cover every token. The other
    requests of the batch keep their tokens."""
    reqs = [(prompt(9, i), P(max_tokens=7)) for i in range(3)] + [
        (prompt(6), P(max_tokens=6, logit_bias=((11, 100.0),), logprobs=2)), (prompt(7, 4), P(max_tokens=6, repetition_penalty=1.5)),
        (prompt(8, 2), P(temperature=0.9, seed=4, max_tokens=6, min_p=0.2, frequency_penalty=1.0))]
    a = Engine(FakeTokens(40, 2), Config(max_num_seqs=4, max_num_batched_tokens=10))
    b = Engine(FakeBackend(40, 2), Config(max_num_seqs=4, max_num_batched_tokens=10))
    outs = {}
    for e in (a, b):
        for i, (p, sp) in enumerate(reqs):
            e.add_request(i, p, sp)
        outs[e] = run(e)
    assert toks(outs[a]) == toks(outs[b]) and toks(outs[a])[(3, 0)] == [11] * 6
    for i in (4, 5):     # each row edited with the sequence's own history (prompt, then output)
        p, sp, ref = *reqs[i], list(reqs[i][0])
        for j in range(sp.max_tokens):
            h = 7
            for at, t in enumerate(ref):
                h = fold(h, t, at)
            ref.append(sample(row(h)[None], [sp], [sp.seed], [j], [None], [(ref, len(p))])[0])
        assert toks(outs[a])[(i, 0)] == ref[len(p):]
    lps = [x for o in outs[a] if o.rid == 3 for x in (o.logprobs or [])]
    assert len(lps) == 6 and all(len(top) == 2 and top[0][1] >= top[1][1] for _, top in lps)
    assert not any(o.logprobs for o in outs[a] if o.rid != 3)
