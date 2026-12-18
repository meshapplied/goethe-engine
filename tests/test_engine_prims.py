"""Conformance of the engine's scheduling and speculation primitives (counts of target steps, drafter calls and rows per step; no
timing), after Magnitude's stated guarantees: G1 prefill pays nothing for drafting, G2 verification costs one decode step,
G3 drafting costs only drafter reads, G4 decode-first scheduling with a prefill debt."""
import math

import pytest

from conftest import FakeBackend, alone, fake_greedy, run, toks
from goethe_engine import Config, Engine, SamplingParams as P


def prompt(n, base=1):
    return [(base + i) % 50 + 1 for i in range(n)]


class Oracle:
    """A perfect chain drafter that records who it was asked for (sid, pending rows) per propose call."""

    needs = dict(tree=False, taps=())

    def __init__(self, right=True):
        self.calls, self.right = [], right

    def propose(self, seqs, k):
        self.calls.append([(s.sid, len(s.tokens) - s.computed) for s in seqs])
        return [fake_greedy(s.tokens, k) if self.right else [0] * k for s in seqs]


class FeatOracle(Oracle):
    """Reads the target's tap features of every row it is fed, like EAGLE."""

    needs = dict(tree=False, taps=("result_norm",))

    def __init__(self):
        super().__init__()
        self.fed = []

    def feed(self, seq, pos, rows):
        self.fed.append((seq.sid, pos, len(rows)))


def engine(drafter=None, k=0, blocks=256, **cfg):
    be = FakeBackend(blocks, 4)
    return Engine(be, Config(spec_k=k, prefix_cache=False, **cfg), drafter=drafter), be


def stepwise(eng):
    """Yield (outputs, target steps run by this engine step) until idle."""
    be = eng.backend
    while eng.has_work():
        n = len(be.steps)
        out = eng.step()
        eng.check()
        yield out, be.steps[n:]


# --- G1: prefill pays nothing for drafting -------------------------------------------------------------------------

def shape(w):
    return (w.sid, w.pos, tuple(w.tokens), w.want, w.feats, w.parents)


def test_g1_prefill_steps_equal_plain_and_the_drafter_is_not_asked():
    """The same prompt with and without a drafter: every step up to the first token has the same work, and the drafter
    is asked only for a sequence whose one pending row is the next to decode, never for a prompt chunk."""
    p, d = prompt(23), Oracle()
    plain, _ = engine(max_num_batched_tokens=6)
    spec, _ = engine(d, k=4, max_num_batched_tokens=6)
    got = []
    for e in (plain, spec):
        e.add_request("a", p, P(max_tokens=9))
        st = []
        for out, steps in stepwise(e):
            st += [[shape(w) for w in s] for s in steps]
            if any(o.token_ids for o in out):
                break
        got.append(st)
    assert got[0] == got[1] and len(got[0]) == 4      # 6 + 6 + 6 + 5 rows: first token with the last chunk
    assert not d.calls                                  # the drafter has not been asked before the first token


def test_g1_a_one_row_final_chunk_is_a_decode_not_prefill_work():
    """A prompt whose last chunk is one row emits its first token at the same step as plain; drafts ride on that row only."""
    p, d = prompt(13), Oracle()
    plain, _ = engine(max_num_batched_tokens=6)
    spec, _ = engine(d, k=4, max_num_batched_tokens=6)
    first = []
    for e in (plain, spec):
        e.add_request("a", p, P(max_tokens=9))
        first.append(next(i for i, (out, _) in enumerate(stepwise(e)) if any(o.token_ids for o in out)))
    assert first[0] == first[1]
    assert all(pend == 1 for call in d.calls for _, pend in call)


def test_g1_target_rows_per_prefill_step_do_not_grow_with_the_drafter():
    """No work in a step that is only prompt rows carries a tree or asks features, for a drafter that needs none."""
    d = Oracle()
    eng, be = engine(d, k=8, max_num_batched_tokens=16)
    for i in range(3):
        eng.add_request(i, prompt(40, 5 * i), P(max_tokens=1))
    for _, steps in stepwise(eng):
        for s in steps:
            for w in s:
                assert not w.feats and w.parents is None
    assert not d.calls                                  # max_tokens=1: nothing left to draft


def test_g1_a_feature_drafter_is_fed_prompt_rows_but_never_asked_to_draft_in_prefill():
    """Pins what a feature-reading drafter (EAGLE) costs in prefill: the target returns tap features for prompt rows,
    which are the drafter's state writes; drafting itself starts after the prompt."""
    d = FeatOracle()
    eng, be = engine(d, k=4, max_num_batched_tokens=6)
    eng.add_request("a", prompt(20), P(max_tokens=9))
    for _, steps in stepwise(eng):
        pass
    assert sum(n for _, pos, n in d.fed if pos < 20) == 20
    assert all(pend == 1 for call in d.calls for _, pend in call)


# --- G2: verification costs one decode step ------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_g2_a_round_is_one_target_step_for_any_k(k):
    n = 33
    eng, be = engine(Oracle(), k=k)
    eng.add_request("a", prompt(6), P(max_tokens=n))
    out = run(eng)
    assert len(toks(out)[("a", 0)]) == n
    decode = be.steps[1:]
    assert len(be.steps) == 1 + math.ceil((n - 1) / (k + 1))     # perfect drafts: one step per k + 1 tokens, whatever k
    assert all(len(s) == 1 and 1 <= len(s[0].tokens) <= k + 1 for s in decode)
    assert eng.metrics()["steps"] == len(be.steps)


def test_g2_a_batch_of_rounds_is_still_one_step_and_a_wrong_drafter_never_costs_more_than_plain():
    reqs = [(prompt(5, 3 * i), P(max_tokens=17)) for i in range(4)]
    steps = {}
    for name, d, k in (("plain", None, 0), ("right", Oracle(), 8), ("wrong", Oracle(right=False), 8)):
        eng, be = engine(d, k=k)
        for i, (pr, sp) in enumerate(reqs):
            eng.add_request(i, pr, sp)
        got = toks(run(eng))
        assert all(got[(i, 0)] == alone(*r)[("r", 0)] for i, r in enumerate(reqs))
        steps[name] = len(be.steps)
        assert all(len({w.sid for w in s}) == len(s) for s in be.steps)   # one item per sequence per step
    assert steps["plain"] == 17 and steps["right"] == 1 + math.ceil(16 / 9) and steps["wrong"] == steps["plain"]


# --- G3: drafting costs only drafter reads -------------------------------------------------------------------------

@pytest.mark.parametrize("budget", [2048, pytest.param(8, marks=pytest.mark.xfail(strict=True, reason="drafts asked for sequences the budget never runs"))])
def test_g3_the_drafter_is_asked_one_batch_per_step_only_for_rows_that_are_then_verified(budget):
    """No target step is spent drafting (G2 counts them), the drafter is called at most once per step with the decoding
    sequences only, and every sequence it drafts for runs with drafts in that very step, however tight the token budget."""
    d = Oracle()
    eng, be = engine(d, k=4, max_num_batched_tokens=budget, max_num_seqs=6)
    for i in range(6):
        eng.add_request(i, prompt(3, 4 * i), P(max_tokens=20))
    c = 0
    for out, steps in stepwise(eng):
        calls, c = d.calls[c:], len(d.calls)
        assert len(calls) <= 1
        asked = {sid for call in calls for sid, pend in call}
        assert all(pend == 1 for call in calls for _, pend in call)
        assert asked <= {w.sid for s in steps for w in s if len(w.tokens) > 1}
        assert sum(len(w.tokens) for s in steps for w in s) <= budget
    assert eng.metrics()["spec_accepted"] > 0


def test_g3_no_drafter_work_without_room_for_a_draft():
    d = Oracle()
    eng, be = engine(d, k=4)
    eng.add_request("a", prompt(5), P(max_tokens=2))       # one token after the first: nothing left to verify a draft against
    run(eng)
    assert not d.calls
    eng, be = engine(d, k=0)
    eng.add_request("a", prompt(5), P(max_tokens=9))
    run(eng)
    assert not d.calls


# --- G4: decode-first scheduling with a prefill debt ----------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="engine does not yet satisfy this")
def test_g4_a_decode_is_never_held_back_by_an_older_or_higher_priority_prefill():
    """A decodes; B (better priority, a long prompt) joins. B's chunks leave A its row every step and B still advances
    every step; the token budget is the only limit, there is no batch count."""
    eng, be = engine(max_num_batched_tokens=8)
    eng.add_request("a", prompt(3), P(max_tokens=30))
    eng.step()
    eng.add_request("b", prompt(60, 7), P(priority=-1, max_tokens=3))
    a_alive, b_started, out = True, False, []
    for o, steps in stepwise(eng):
        out += o
        for s in steps:
            have = {w.sid: w for w in s}
            assert not a_alive or (1 in have and len(have[1].tokens) == 1), "decode held back by prefill"
            assert b_started or 2 in have, "prefill starved"
        a_alive = not any(x.rid == "a" and x.finished for x in out)
        b_started = any(x.rid == "b" and x.token_ids for x in out)
    assert toks(out)[("b", 0)] == alone(prompt(60, 7), P(max_tokens=3))[("r", 0)]


@pytest.mark.xfail(strict=True, reason="engine does not yet satisfy this")
def test_g4_prefill_under_saturating_decode_waits_at_most_one_step_and_every_decode_waits_at_most_one():
    """Three decodes fill a budget of three rows. A waiting prompt is owed a row every other step (the fairness bound),
    taken from the lowest-priority decode, which therefore misses at most one step in a row."""
    eng, be = engine(max_num_batched_tokens=3, max_num_seqs=8)
    for i in range(3):
        eng.add_request(i, prompt(2, 5 * i), P(max_tokens=40))
    for _ in range(3):
        eng.step()
    eng.add_request("p", prompt(10, 9), P(max_tokens=2))
    miss, gap, rows, done = {1: 0, 2: 0, 3: 0}, 0, 0, False
    for o, steps in stepwise(eng):
        for s in steps:
            have = {w.sid: w for w in s}
            assert sum(len(w.tokens) for w in s) <= 3
            if not done:
                gap = 0 if 4 in have else gap + 1
                assert gap <= 1, "prefill starved by decode"
            rows += len(have[4].tokens) if 4 in have else 0
            for sid in miss:
                miss[sid] = 0 if sid in have else miss[sid] + 1
                assert miss[sid] <= 1, "decode starved"
        done = done or any(x.rid == "p" and x.token_ids for x in o)
    assert rows >= 10 and not eng.sched.debt
