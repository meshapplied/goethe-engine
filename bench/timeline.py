"""Per-step timeline of the engine on a fixed workload: each step's host wall time booked to the kernel library or to the engine.
  lib      the library's step calls (gc_step, or gc_step_begin + gc_step_wait): on a sync runtime the device's time and its launches
  marshal  the backend's Python around them (packing work, unpacking rows)
  sched    scheduling and building the step's work
  post     the rest of the step: acceptance, sampling, stop rules, outputs
  gap      host time between the end of one step and the start of the next (the caller's loop)
A backend without a library (--nop) books its whole call to lib. One JSON summary per step kind (prefill: a step with a prompt chunk,
else decode), with --rows one JSON line per step first.
  python bench/timeline.py --nop [--device-us N] [--batch B --prompt P --tokens T] [--rows]
  python bench/timeline.py --ref [--mode rl] [--batch B --prompt P --tokens T]     the CPU reference model; --mode rl: the rl mode's host cost
  python bench/timeline.py --pack F --weights W [W ...] [--device D] [--batch B --prompt P --tokens T] [--rows]
O(steps) rows; the wrappers add two clock reads per wrapped call."""
import argparse
import json
import time

import numpy as np

from goethe_engine import Config, Engine, SamplingParams
from goethe_engine.core.backend import Caps, KVGeometry
from goethe_engine.plugins import open_mode

ns = time.perf_counter_ns
PHASES = ("lib", "marshal", "sched", "post", "gap")


class Nop:
    """A CPU backend that returns zero logits (or, sampling on the device, token 1 per wanted row) after device_us of sleep (a stand-in
    device): the engine's own cost, alone."""
    def __init__(self, ctx, vocab=1024, bs=16, seqs=8, device_us=0, device_sample=False):
        self.geometry, self.vocab_size, self.max_seqs = KVGeometry(bs, seqs * (ctx // bs + 2)), vocab, seqs
        self.device_us, self.device_sample = device_us, device_sample
        self.caps = Caps(max_len=ctx, device_sample=device_sample, prefill_invariant=True)   # no rows to disturb: the timeline keeps mixed steps

    def step(self, work):
        if self.device_us:
            time.sleep(self.device_us * 1e-6)
        if self.device_sample:
            return [[1] * w.want for w in work]
        return np.zeros((sum(w.want for w in work), self.vocab_size), np.float32)

    def release(self, sid):
        pass

    def copy_blocks(self, s, d):
        pass


def wrap(obj, name, acc, key):
    """obj.name, timed into acc[key] on every call (nested calls book to each of their keys). Returns an undo that leaves obj as found
    (a method its class gives comes back from the class)."""
    f, own = getattr(obj, name), name in vars(obj)

    def timed(*a, **k):
        t = ns()
        try:
            return f(*a, **k)
        finally:
            acc[key] += ns() - t
    setattr(obj, name, timed)
    return lambda: setattr(obj, name, f) if own else delattr(obj, name)


def timeline(eng):
    """Runs eng until it has no work; per step {step, kind, seqs, tokens, wall_us, lib_us, marshal_us, sched_us, post_us, gap_us}."""
    acc, work, undo = dict.fromkeys(("lib", "backend", "sched"), 0), [], []
    be, lib = eng.backend, getattr(eng.backend, "L", None)
    undo += [wrap(eng.sched, "schedule", acc, "sched"), wrap(eng, "_build_work", acc, "sched")]
    build = eng._build_work
    eng._build_work = lambda items: (work.extend((it.seq.computed < it.seq.nprompt, it.n) for it in items), build(items))[1]   # before the step moves them
    undo.append(lambda: setattr(eng, "_build_work", build))
    for n in ("step", "step_begin", "step_wait"):
        if hasattr(be, n):
            undo.append(wrap(be, n, acc, "backend"))
        if lib is not None and hasattr(lib, f"gc_{n}"):
            undo.append(wrap(lib, f"gc_{n}", acc, "lib"))
    rows, end = [], None
    try:
        while eng.has_work():
            for k in acc:
                acc[k] = 0
            work.clear()
            t0 = ns()
            eng.step()
            t1 = ns()
            libt = acc["lib"] if lib is not None else acc["backend"]
            rows.append(dict(step=len(rows), kind="prefill" if any(p for p, _ in work) else "decode",
                             seqs=len(work), tokens=sum(n for _, n in work), wall_us=(t1 - t0) / 1e3, lib_us=libt / 1e3,
                             marshal_us=(acc["backend"] - libt) / 1e3, sched_us=acc["sched"] / 1e3,
                             post_us=(t1 - t0 - acc["backend"] - acc["sched"]) / 1e3, gap_us=0.0 if end is None else (t0 - end) / 1e3))
            end = t1
    finally:
        for u in reversed(undo):
            u()
    return rows


def summary(rows):
    """Per step kind: steps, tokens, wall (steps and gaps), each phase's us and share of it, and the shares booked to kernels and engine."""
    out = {}
    for kind in ("prefill", "decode"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        tot = {p: sum(r[f"{p}_us"] for r in rs) for p in PHASES}
        wall = sum(tot.values())
        out[kind] = dict(steps=len(rs), tokens=sum(r["tokens"] for r in rs), wall_us=round(wall, 1),
                         **{f"{p}_us": round(v, 1) for p, v in tot.items()}, **{f"{p}_share": round(v / wall, 4) for p, v in tot.items()},
                         kernels_share=round(tot["lib"] / wall, 4), engine_share=round(1 - tot["lib"] / wall, 4))
    return out


def engine(args):
    mode = {"mode": open_mode(args.mode)} if args.mode else {}
    if args.nop:
        be = Nop(args.prompt + args.tokens + 64, vocab=args.vocab, seqs=args.batch, device_us=args.device_us,
                 device_sample=args.device_sample)
        return Engine(be, Config(max_model_len=be.caps.max_len, max_num_seqs=args.batch), **mode), be.vocab_size
    if args.ref:
        from goethe_engine.backends.ref import RefModel, TorchBackend
        ctx = args.prompt + args.tokens + 64
        be = TorchBackend(RefModel(vocab=args.vocab), num_blocks=args.batch * (ctx // 16 + 2), block_size=16, max_seqs=args.batch)
        return Engine(be, Config(max_model_len=ctx, max_num_seqs=args.batch), **mode), be.vocab_size
    from goethe_engine import api
    mo = api.Model(args.pack, args.weights[0] if len(args.weights) == 1 else args.weights, B=args.batch, device=args.device,
                   numerics=args.numerics, config=dict(max_num_seqs=args.batch))
    return mo.runner, mo.backend.vocab_size


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bench/timeline.py")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--nop", action="store_true", help="a CPU backend returning zero logits: the engine alone")
    src.add_argument("--ref", action="store_true", help="the CPU reference model (torch)")
    src.add_argument("--pack", help="signed pack (.gcpack, signature in FILE.sig)")
    ap.add_argument("--weights", nargs="+", default=[])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--numerics", default="tolerance")
    ap.add_argument("--device-us", type=int, default=0, help="--nop: a stand-in device time per step")
    ap.add_argument("--device-sample", action="store_true", help="--nop: the device samples every row (no logits come back)")
    ap.add_argument("--batch", type=int, default=4, help="requests, all admitted at once")
    ap.add_argument("--prompt", type=int, default=512, help="prompt tokens per request")
    ap.add_argument("--tokens", type=int, default=64, help="tokens per request")
    ap.add_argument("--vocab", type=int, default=1024, help="--nop, --ref: logits per row (the host sampler's width)")
    ap.add_argument("--temperature", type=float, help="0: greedy; above 0: sampled, seed = request index (default 0; 1 in --mode rl, the only one it samples)")
    ap.add_argument("--mode", choices=("rl",), help="the engine's mode (rl: logprobs of every sampled token, host-scored)")
    ap.add_argument("--rows", action="store_true", help="one JSON line per step before the summary")
    args = ap.parse_args(argv)
    args.temperature = float(args.mode == "rl") if args.temperature is None else args.temperature
    eng, vocab = engine(args)
    for i in range(args.batch):   # distinct prompts (no prefix hits), ids inside the vocabulary
        sp = SamplingParams(max_tokens=args.tokens, temperature=args.temperature, seed=i if args.temperature else None)
        eng.add_request(i, [1 + (i * 7919 + j * 131) % (vocab - 2) for j in range(args.prompt)], sp)
    rows = timeline(eng)
    if args.rows:
        for r in rows:
            print(json.dumps(r))
    print(json.dumps(dict(workload=dict(batch=args.batch, prompt=args.prompt, tokens=args.tokens, vocab=vocab, temperature=args.temperature,
                                        backend="nop" if args.nop else "ref" if args.ref else args.pack, mode=args.mode, device_us=args.device_us if args.nop else None),
                          **summary(rows))))
    return rows


if __name__ == "__main__":
    main()
