"""What any backend owes the engine, checked through the engine on a backend factory: a plugin runs it on its own backend.

    from goethe_engine import conformance
    conformance.check(lambda: MyBackend(...))          # {property: "pass" | "skip: why"}; Nonconformant on the first failure
    python -m goethe_engine.conformance pkg.module:factory [--ctx N] [--lanes N] [--trials N]

factory() returns a backend; it is called once per engine the check builds and may hand back the same idle backend each time. Properties:
the same request gives the same tokens alone and across the lanes, with a pair's speculative rounds on and off, prefilled whole and in
chunks, from the prefix cache and cold, and over trials among random neighbours, budgets and arrival times; an abort gives every block
back; a rollout's logprobs equal what scoring the sequence gives (tier invariant or stricter, with host logits). One the backend cannot
show (no pair, no prefix cache, a tolerance tier) is skipped with the reason, never passed."""
import random

from .core import numerics as NK
from .core.engine import Engine
from .core.errors import Refused
from .core.sampling import SamplingParams as SP
from .core.scheduler import Config
from .core.spec import caps_of
from .plugins import open_mode


class Nonconformant(AssertionError):
    """A property failed: .prop names it."""

    def __init__(self, prop, msg):
        super().__init__(f"{prop}: {msg}")
        self.prop = prop


class Skip(Exception):
    pass


class _Subject:
    def __init__(self, factory, ctx, lanes):
        be = factory()
        c = caps_of(be)
        self.factory, self.ctx = factory, min(ctx, c.max_len or ctx)
        self.lanes, self.pair, self.vocab, self.max_cols = min(lanes, be.max_seqs), bool(c.spec_width), be.vocab_size, c.max_cols or 2048

    def runner(self, mode=None, **cfg):
        return Engine(self.factory(), Config(max_model_len=self.ctx, **cfg), mode=None if mode is None else open_mode(mode))

    def prompt(self, i, n):
        return [1 + (i * 7 + j * 3) % (self.vocab - 3) for j in range(n)]

    def mix(self, n=None, new=12):
        """Requests of different lengths, half greedy and half seeded: [(rid, prompt, SamplingParams)]."""
        n = n or self.lanes
        return [(i, self.prompt(i, 5 + (i * 17) % (self.ctx // 3)), SP(max_tokens=new, temperature=0.0 if i % 2 == 0 else 0.8, seed=100 + i))
                for i in range(n)]


def drive(e, reqs, stagger=None):
    """Add reqs [(rid, prompt, params)] (those named in stagger, after that many steps) and step to the end: {rid: tokens}."""
    got, later, steps = {}, dict(stagger or {}), 0
    for r in reqs:
        if r[0] not in later:
            e.add_request(*r)
    while e.has_work() or later:
        for r in [r for r in reqs if later.get(r[0], -1) <= steps and r[0] in later]:
            e.add_request(*r)
            del later[r[0]]
        for o in e.step():
            if o.finish_reason == "error":
                raise AssertionError(f"request {o.rid} failed: {o.error}")
            got.setdefault(o.rid, []).extend(o.token_ids)
        steps += 1
    return got


def batch(s, trials):
    """Each request alone and all of them together give the same tokens."""
    reqs = s.mix()
    alone = {r[0]: drive(s.runner(max_num_seqs=1), [r])[r[0]] for r in reqs}
    assert drive(s.runner(), reqs) == alone, "batched tokens differ from alone"


def speculation(s, trials):
    """Exact acceptance: a pair's tokens with rounds equal its tokens with rounds off at every batch size."""
    if not s.pair:
        raise Skip("no speculative pair")
    reqs = s.mix()
    assert drive(s.runner(spec_off=frozenset()), reqs) == drive(s.runner(spec_off=frozenset(range(1, s.lanes + 1))), reqs), \
        "rounds on and off differ"
    e = s.runner(spec_off=frozenset())
    drive(e, reqs)
    assert e.metrics()["spec_rounds"] > 0, "no round ran"


def chunks(s, trials):
    """A long prompt run in steps of 16 and of 7 tokens continues as the same prompt run in one step."""
    reqs = [(i, s.prompt(i, s.ctx // 2 + i), SP(max_tokens=10, temperature=0.0 if i % 2 == 0 else 0.8, seed=7 + i)) for i in range(2)]
    whole = drive(s.runner(max_num_batched_tokens=s.max_cols), reqs)
    for budget in (16, 7):
        assert drive(s.runner(max_num_batched_tokens=budget), reqs) == whole, f"chunks of {budget} differ from the whole prompt"


def cache(s, trials):
    """Turn 2 (turn 1's prompt, reply and a new message) reads turn 1's cached prefix, with another conversation between, and continues
    as a run with no cache does, greedy and seeded; it did hit."""
    e = s.runner()
    if not e.cfg.prefix_cache:
        raise Skip("no prefix cache (a pair without state_restore, or no paged KV and no snapshot pages)")
    t1 = s.prompt(1, s.ctx // 3)
    reply = drive(e, [("t1", t1, SP(max_tokens=8))])["t1"]
    drive(e, [("other", s.prompt(2, s.ctx // 4), SP(max_tokens=8))])
    t2 = t1 + reply + s.prompt(3, 5)
    for i, sp in enumerate((SP(max_tokens=8), SP(max_tokens=8, temperature=0.7, seed=3))):
        hit = e.metrics()["prefix_hit_tokens"]
        got = drive(e, [(f"t2{i}", t2, sp)])[f"t2{i}"]
        assert e.metrics()["prefix_hit_tokens"] - hit >= len(t1) // 2, "turn 2 did not hit the cache"
        assert got == drive(s.runner(prefix_cache=False), [("c", t2, sp)])["c"], "the cached turn differs from a cold one"
    e.check()


def unique(s, trials):
    """A greedy and a seeded request, run among random neighbours, step budgets and arrival times (and a warm cache), give one output."""
    rng, outs = random.Random(0), {"greedy": set(), "seeded": set()}
    probes = {"greedy": SP(max_tokens=14), "seeded": SP(max_tokens=14, temperature=0.9, top_p=0.95, seed=42)}
    prompt = s.prompt(9, s.ctx // 4)
    for t in range(trials):
        kind = "greedy" if t % 2 == 0 else "seeded"
        others = [(f"n{j}", s.prompt(j + 20 * t, rng.randint(2, s.ctx // 2)),
                   SP(max_tokens=rng.randint(1, 12), temperature=rng.choice([0.0, 0.7]), seed=rng.randrange(1 << 30)))
                  for j in range(rng.randint(0, s.lanes - 1))]
        e = s.runner(max_num_batched_tokens=rng.choice([16, 24, 64, s.max_cols]))
        outs[kind].add(tuple(drive(e, others + [("p", prompt, probes[kind])], stagger={"p": rng.randint(0, 3)} if others else None)["p"]))
        e.check()
    assert all(len(v) <= 1 for v in outs.values()), f"one request gave {[len(v) for v in outs.values()]} outputs"


def abort(s, trials):
    """Requests aborted while waiting, mid-prefill and mid-decode leave every block free or cached."""
    for on in (False, True):
        e = s.runner(prefix_cache=on and s.runner().cfg.prefix_cache, max_num_batched_tokens=16)
        total = e.metrics()["kv_blocks_total"]
        drive(e, [("w", s.prompt(0, 20), SP(max_tokens=4))])
        reqs = s.mix(s.lanes + 2, new=40)
        for r in reqs:
            e.add_request(*r)
        for r in reqs:   # one more aborted after each of the first steps
            e.step()
            e.abort(r[0])
        while e.has_work():
            e.step()
        m = e.metrics()
        assert m["kv_blocks_free"] + m["kv_tree_blocks"] == total and m["running"] == m["waiting"] == 0, f"blocks left held: {m}"
        e.check()
        assert not e.live, "a request outlived its abort"


def logprobs(s, trials):
    """A rollout's logprob of each sampled token is the same alone and batched and equals scoring's (rl.check, in rl mode)."""
    from .modes import rl
    be = s.factory()
    if NK.ORDER.index(NK.tier(be)) < NK.ORDER.index("invariant"):
        raise Skip("a tolerance tier owes no bitwise logprobs")
    if not caps_of(be).logits:
        raise Skip("device tokens only: no host logits to score")
    try:
        e = s.runner(mode="rl")
    except Refused as x:
        raise Nonconformant("logprobs", f"rl mode refused an invariant backend: {x}")
    r = rl.check(e, requests=min(4, s.lanes), tokens=6)
    assert r["ok"], f"logprobs differ: {r}"


PROPERTIES = (batch, speculation, chunks, cache, unique, abort, logprobs)


def check(factory, *, ctx=200, lanes=8, trials=10, only=None):
    """Run each property (only: a subset of names) on engines over factory(): {name: "pass" | "skip: why"}; Nonconformant on a failure."""
    s, out = _Subject(factory, ctx, lanes), {}
    for p in PROPERTIES:
        if only is not None and p.__name__ not in only:
            continue
        try:
            p(s, trials)
            out[p.__name__] = "pass"
        except Skip as x:
            out[p.__name__] = f"skip: {x}"
        except Nonconformant:
            raise
        except AssertionError as x:
            raise Nonconformant(p.__name__, str(x)) from x
    return out


def main(argv=None):
    import argparse
    import importlib
    import json
    import sys
    ap = argparse.ArgumentParser(prog="python -m goethe_engine.conformance", description="check a backend factory against the engine")
    ap.add_argument("factory", help="module:callable returning a backend")
    ap.add_argument("--ctx", type=int, default=200)
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args(argv)
    mod, _, name = a.factory.partition(":")
    try:
        print(json.dumps(check(getattr(importlib.import_module(mod), name), ctx=a.ctx, lanes=a.lanes, trials=a.trials)))
    except Nonconformant as x:
        print(f"nonconformant: {x}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
