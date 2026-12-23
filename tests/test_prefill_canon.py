"""Reproducible prefill: a pack without batch-invariant prefill runs a sequence's prompt in chunks that end at multiples of the prefill
bucket's rows from the grid start, each alone in its step, and whole decode and prefill steps alternate."""
from dataclasses import replace

from conftest import FakeBackend, fake_greedy, toks
from goethe_engine import Config, Engine, SamplingParams as P

W = 4


class Canon(FakeBackend):
    caps = replace(FakeBackend.caps, prefill_invariant=False, prefill_rows=W)


class Mixed(FakeBackend):
    caps = replace(FakeBackend.caps, prefill_invariant=True, prefill_rows=W)


def prompt(n, b):
    return [1 + (b * 7 + j * 3) % 40 for j in range(n)]


def drive(be, reqs, late=(), watch=None, **cfg):
    """Run reqs {rid: (prompt, max_tokens)}; rids in late join after 3 steps. Returns tokens, the watched rid's chunks [(pos, n)] and
    the kinds of the steps ("p": a prefill chunk, alone or not; "d": decodes only)."""
    e = Engine(be, Config(max_num_seqs=cfg.pop("seqs", 4), prefix_cache=False, **cfg))
    add = lambda r: e.add_request(r, reqs[r][0], P(max_tokens=reqs[r][1]))
    for r in reqs:
        if r not in late:
            add(r)
    out, k, kinds, mine, sid = [], 0, [], [], None
    while e.has_work() or k < 3:
        if k == 3:
            for r in late:
                add(r)
        if watch in e.live:
            sid = e.live[watch][0].sid
        n0 = len(be.steps)
        out += e.step()
        e.check()
        k += 1
        for w in be.steps[n0:]:
            kinds.append("p" if any(len(x.tokens) > 1 for x in w) else "d")
            if any(len(x.tokens) > 1 for x in w):
                assert len(w) == 1 or be.caps.prefill_invariant, "a prefill chunk shares its step"
            mine += [(x.pos, len(x.tokens)) for x in w if x.sid == sid and len(x.tokens) > 1]
    return toks(out), mine, "".join(kinds)


def test_chunks_are_on_the_grid_and_tokens_are_the_alone_tokens():
    p = prompt(23, 9)
    ref = None
    for load in (0, 1, 3):
        for rev in (False, True):
            reqs = {"t": (p, 8), **{i: (prompt(7 + 5 * i, i), 12) for i in range(load)}}
            reqs = dict(reversed(list(reqs.items()))) if rev else reqs
            for late in ((), tuple(r for r in reqs if r != "t")):
                out, mine, _ = drive(Canon(128, 4), reqs, late=late, watch="t")
                assert out[("t", 0)] == fake_greedy(p, 8)
                assert [x for x, _ in mine] == [0, 4, 8, 12, 16, 20] and [n for _, n in mine[:-1]] == [W] * 5 and mine[-1][0] + mine[-1][1] >= 22, mine
                ref = ref or mine
                assert mine == ref, (load, rev, late)


def test_a_prefix_end_starts_the_grid():
    be = Canon(128, 4)
    e = Engine(be, Config(max_num_seqs=2, prefix_cache=True))
    base = prompt(8, 3)
    e.add_request("a", base, P(max_tokens=2))
    while e.has_work():
        e.step()
    be.steps.clear()
    e.add_request("b", base + prompt(11, 4), P(max_tokens=2))
    while e.has_work():
        e.step()
    pos = [(w.pos, len(w.tokens)) for st in be.steps for w in st if len(w.tokens) > 1]
    assert pos and pos[0][0] == 8 and all((q - 8) % W == 0 for q, _ in pos), pos


def test_whole_steps_alternate_and_both_sides_wait_one_step_at_most():
    reqs = {"d": (prompt(3, 1), 60), **{i: (prompt(40, i + 2), 3) for i in range(3)}}
    out, _, kinds = drive(Canon(256, 4), reqs, late=(0, 1, 2))
    first, last = kinds.index("p", 4), kinds.rindex("p")   # the late prompts arrive after step 3
    assert "dd" not in kinds[first:last + 1] and "pp" not in kinds[first:last + 1], kinds
    assert out[("d", 0)] == fake_greedy(reqs["d"][0], 60)


def test_decode_only_batches_are_unchanged_and_a_row_invariant_pack_keeps_mixed_steps():
    reqs = {i: (prompt(1, i), 20) for i in range(4)}
    sizes = {}
    for cls in (Canon, Mixed):
        be = cls(64, 4)
        drive(be, reqs)
        sizes[cls] = [len(w) for w in be.steps if all(len(x.tokens) == 1 for x in w)]
    assert sum(sizes[Canon]) == sum(sizes[Mixed]) and sizes[Canon].count(4) >= 15   # full batches once the prompts are in
    be = Mixed(128, 4)
    drive(be, {i: (prompt(13 + i, i), 6) for i in range(3)})
    assert any(len(w) > 1 and any(len(x.tokens) > 1 for x in w) for w in be.steps)


def test_a_prefill_with_no_seat_does_not_starve_the_decodes():
    be = Canon(64, 4)
    out, _, _ = drive(be, {i: (prompt(5, i), 10) for i in range(3)}, seqs=2)
    assert all(out[(i, 0)] == fake_greedy(prompt(5, i), 10) for i in range(3))
