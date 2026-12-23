"""Per-request isolation: a request whose own work fails (its grammar, its logits rows, the backend's reply for it, a step fault the
backend attributes to it) finishes with "error" alone; the requests beside it in the step run on and produce what they produce alone."""
from dataclasses import replace
import numpy as np
import pytest

from conftest import FakeBackend, FakeTokens, V, alone, run, toks
from goethe_engine import Config, Engine, SamplingParams as P
from goethe_engine.core.errors import RequestFault

def prompt(n, base=1):
    return [(base + i) % 50 + 1 for i in range(n)]


GOOD = [("a", prompt(5, 1), P(max_tokens=6)), ("c", prompt(7, 3), P(max_tokens=6, temperature=0.8, seed=4))]


class Matcher:
    """A grammar that allows every token and raises in `where` once it has accepted `after` tokens."""

    def __init__(self, where, after):
        self.where, self.after, self.n = where, after, 0
        self.bm = np.full((V + 31) // 32, 0xFFFFFFFF, np.uint32)

    def _go(self, name):
        if name == self.where and self.n >= self.after:
            raise RuntimeError(f"grammar {name} broke")

    def mask(self):
        self._go("mask")
        return np.ones(V, bool)

    def bitmask(self):
        self._go("bitmask")
        return self.bm

    def accept(self, t):
        self._go("accept")
        self.n += 1
        return True

    def done(self):
        return False


def grammar(where, after=2):
    new = lambda _: Matcher(where, after)
    return type("G", (), {"compile": lambda self, kind, spec: type("C", (), {"new_matcher": new})()})()


def check_alone(eng, bad, why):
    outs = run(eng)
    fin = {o.rid: o for o in outs if o.finished}
    assert fin[bad].finish_reason == "error" and why in fin[bad].error, fin[bad]
    got = toks(outs)
    for rid, p, sp in GOOD:
        assert fin[rid].finish_reason == "length" and got[(rid, 0)] == alone(p, sp)[("r", 0)], rid
    assert not eng.live


@pytest.mark.parametrize("where", ["mask", "accept"])
def test_a_request_whose_grammar_raises_fails_alone(where):
    e = Engine(FakeBackend(64, 4), Config(max_num_seqs=4), grammar=grammar(where))
    e.add_request("b", prompt(6, 2), P(max_tokens=6, grammar=("x", "")))
    for rid, p, sp in GOOD:
        e.add_request(rid, p, sp)
    check_alone(e, "b", f"grammar {where} broke")


def test_a_request_whose_device_bitmask_raises_fails_alone():
    be = FakeBackend(64, 4)
    be.caps = replace(be.caps, device_bitmask=True)   # the bitmask is built for the device when the work is: before the step runs
    e = Engine(be, Config(max_num_seqs=4), grammar=grammar("bitmask"))
    e.add_request("b", prompt(6, 2), P(max_tokens=6, grammar=("x", "")))
    for rid, p, sp in GOOD:
        e.add_request(rid, p, sp)
    check_alone(e, "b", "grammar bitmask broke")


class NaNFor(FakeBackend):
    """Every logits row of sequence `bad` from position `at` on is NaN."""

    bad, at = None, 0

    def step(self, work):
        out = super().step(work)
        i = 0
        for w in work:
            if w.sid == self.bad and w.pos >= self.at:
                out[i:i + w.want] = float("nan")
            i += w.want
        return out


class Zeros:
    needs = dict(tree=False, taps=())

    def propose(self, seqs, k):
        return [[0] * k for _ in seqs]


def test_nan_rows_fail_only_their_request_under_rejection_sampling():
    """A NaN row has no finite choice: sampling it (here by multi-step speculative sampling over drafts) is that request's error."""
    def eng(bad):
        be = NaNFor(64, 4)
        be.bad, be.at = bad, 9   # past its prompt: the rows of its verify steps, which carry drafts
        return Engine(be, Config(max_num_seqs=4, spec_k=2), drafter=Zeros())
    rej = lambda i: P(max_tokens=6, temperature=0.9, seed=i, accept="rejection")
    ref = eng(None)
    for i in range(2):
        ref.add_request(i, prompt(5 + i, i), rej(i))
    want = toks(run(ref))
    e = eng(1)
    e.add_request("bad", prompt(9, 7), rej(9))   # sid 1
    for i in range(2):
        e.add_request(i, prompt(5 + i, i), rej(i))
    outs = run(e)
    fin = {o.rid: o for o in outs if o.finished}
    assert fin["bad"].finish_reason == "error" and [fin[i].finish_reason for i in range(2)] == ["length"] * 2
    assert {k: v for k, v in toks(outs).items() if k[0] != "bad"} == want


class BadReply(FakeTokens):
    """Device tokens, but sequence `bad` gets three where one was asked for."""

    bad = 1

    def step(self, work):
        out = super().step(work)
        if isinstance(out, list):
            out = [t + [1, 2] if w.sid == self.bad and t else t for w, t in zip(work, out)]
        return out


def test_a_malformed_reply_for_one_sequence_fails_only_it():
    e = Engine(BadReply(64, 4), Config(max_num_seqs=4))
    e.add_request("b", prompt(6, 2), P(max_tokens=6))
    greedy = [(rid, p, P(max_tokens=6)) for rid, p, _ in GOOD]
    for rid, p, sp in greedy:
        e.add_request(rid, p, sp)
    outs = run(e)
    fin = {o.rid: o for o in outs if o.finished}
    assert fin["b"].finish_reason == "error" and "do not match the work" in fin["b"].error
    assert all(toks(outs)[(rid, 0)] == alone(p, sp)[("r", 0)] for rid, p, sp in greedy)


class FaultFor(FakeBackend):
    """A step holding sequence `bad` refuses before it runs anything, naming that sequence (a backend's attributable fault)."""

    bad = 1

    def step(self, work):
        if any(w.sid == self.bad for w in work):
            raise RequestFault("its audio does not encode", [self.bad])
        return super().step(work)


def test_a_fault_the_backend_attributes_fails_that_request_and_the_rest_run_again():
    e = Engine(FaultFor(64, 4), Config(max_num_seqs=4))
    e.add_request("b", prompt(6, 2), P(max_tokens=6))
    for rid, p, sp in GOOD:
        e.add_request(rid, p, sp)
    check_alone(e, "b", "its audio does not encode")


def test_an_unattributed_backend_error_fails_its_step_and_the_engine_serves_on():
    """No one to blame (out of memory, a refused launch): every sequence of the step fails, the engine serves the next request."""
    be = FakeBackend(64, 4)
    e = Engine(be, Config(max_num_seqs=4))
    for rid, p, sp in GOOD:
        e.add_request(rid, p, sp)
    be.fail = True
    assert sorted((o.rid, o.finish_reason) for o in e.step()) == [("a", "error"), ("c", "error")]
    be.fail = False
    e.add_request("d", prompt(4), P(max_tokens=3))
    assert toks(run(e))[("d", 0)] == alone(prompt(4), P(max_tokens=3))[("r", 0)]


def test_nan_rows_on_the_plain_sampler_stay_one_requests_error():
    be = NaNFor(64, 4)
    be.bad = 1
    e = Engine(be, Config(max_num_seqs=4))
    e.add_request("b", prompt(6, 2), P(max_tokens=6, temperature=0.7, seed=1))
    for rid, p, sp in GOOD:
        e.add_request(rid, p, sp)
    check_alone(e, "b", "no valid token")


def test_a_device_fault_on_the_queued_step_stops_the_engine_after_an_unattributed_failure():
    """The step before fails for no one request, so _fail drains the chained step behind it: that one's DeviceFault is the handle's."""
    from test_spec_chain import AsyncSpec, MML
    from goethe_engine.core.errors import DeviceFault

    class B(AsyncSpec):
        n = 0

        def step_wait(self, h=None):
            self.n += 1
            if self.n == 3:
                raise RuntimeError("a host bug in this step's reply")
            if self.n == 4:
                raise DeviceFault("xid 79 on the queued step")
            return super().step_wait(h)

    e = Engine(B(), Config(max_model_len=MML, max_num_seqs=2))
    e.add_request("a", [1, 2, 3], P(max_tokens=40))
    with pytest.raises(DeviceFault, match="xid 79"):
        for _ in range(12):
            e.step()


def test_steps_that_keep_failing_for_no_one_request_stop_the_engine():
    """An error that names nobody fails its step; FAULT_STEPS of them in a row is a broken device or binding: the engine stops
    (serve: /health 503) instead of failing every request while it looks healthy. One step that runs resets the count."""
    from goethe_engine.core.engine import FAULT_STEPS
    from goethe_engine.core.errors import DeviceFault

    be = FakeBackend(64, 4)
    e = Engine(be, Config(max_num_seqs=4))
    for k in range(2):   # FAULT_STEPS - 1 failures, then one good step: the count starts again
        be.fail = True
        for i in range(FAULT_STEPS - 1):
            e.add_request((k, i), [1, 2, 3], P(max_tokens=4))
            assert [o.finish_reason for o in e.step()] == ["error"]
        be.fail = False
        e.add_request((k, "ok"), [1, 2, 3], P(max_tokens=2))
        assert [o.finish_reason for o in run(e) if o.finished] == ["length"]
    be.fail = True
    for i in range(FAULT_STEPS - 1):
        e.add_request(i, [1, 2, 3], P(max_tokens=4))
        e.step()
    e.add_request("last", [1, 2, 3], P(max_tokens=4))
    with pytest.raises(DeviceFault, match=f"{FAULT_STEPS} steps in a row"):
        e.step()
