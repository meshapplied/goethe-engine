"""goethe-engine serve: its flags, the engine and tokenizer they open, the HTTP server and its shutdown."""
import argparse
import math
import os
import signal
import sys
import threading
import time
from http.server import ThreadingHTTPServer

from ..pack import manifest as PM
from ..core import numerics as NK
from .. import plugins as registry
from ..core.errors import EngineError, InvalidParameter, Refused
from ..backends.replicas import ReplicaSet
from ..core.spec import caps_of
from ..text.tokenizer import ByteTokenizer, HFTokenizer
from . import handler as SH
from . import server as SS


def build(args):
    """(engine, tokenizer, ctx) from the CLI args: a pack backend, or the CPU reference model with --ref."""
    from ..core.scheduler import Config
    mode = getattr(args, "mode", None)   # a mode is a decoder engine's: not embedding, speech or data parallel
    if mode and (args.dp > 1 or (args.ref and args.ref_type != "decoder")):
        raise InvalidParameter(f"--mode {mode} runs one decoder engine: no --dp, no embedding or speech model", "mode")
    pool = args.kv_pool_tokens   # a pack's KV pool, checked before anything loads: it holds one request at the served context
    if pool is not None and args.ref:
        raise InvalidParameter("--kv-pool-tokens sizes a pack's KV pool; the reference model's is fixed", "kv_pool_tokens")
    if pool is not None and not (args.context_length and pool >= args.context_length):
        raise InvalidParameter(f"--kv-pool-tokens {pool} needs a --context-length of at most {pool}: the pool holds one request at the served context",
                               "kv_pool_tokens")
    budget = args.max_num_batched_tokens if args.max_num_batched_tokens is not None else Config.max_num_batched_tokens
    if args.long_prefill_token_threshold is not None and args.long_prefill_token_threshold > budget:
        raise InvalidParameter(f"--long-prefill-token-threshold {args.long_prefill_token_threshold} exceeds --max-num-batched-tokens {budget}",
                               "long_prefill_token_threshold")
    if args.ref and args.ref_type == "encoder-decoder":
        from ..backends.ref_seq2seq import RefSeq2Seq, RefSeq2SeqBackend
        tok, ctx = ByteTokenizer(), args.context_length or 64
        seqs = args.max_running_requests or 4
        be = RefSeq2SeqBackend(RefSeq2Seq(vocab=257, seed=0), num_blocks=seqs * (-(-ctx // 4)) + 8, block_size=4, max_seqs=seqs)
        return registry.runner(be, Config(max_num_seqs=seqs, max_model_len=ctx), eos_ids=tok.eos_ids), tok, ctx
    if args.ref and args.ref_type == "embedding":
        from ..models.embed import RefEmbed
        from ..backends.ref import RefModel
        tok, ctx = ByteTokenizer(), args.context_length or 64
        be = RefEmbed(RefModel(vocab=257, seed=0), max_cols=4 * ctx, max_seqs=args.max_running_requests or 8, max_len=ctx)
        return registry.runner(be, None), tok, ctx
    if args.ref:
        from ..backends.ref import RefModel, TorchBackend
        tok = ByteTokenizer()
        ctx = args.context_length or 512
        bs, seqs = 16, args.max_running_requests or 8
        be = TorchBackend(RefModel(vocab=tok.vocab_size, seed=0), num_blocks=seqs * (-(-ctx // bs)) + 8, block_size=bs,
                          max_seqs=seqs)
    else:
        if not (args.pack and args.weights):
            raise SystemExit("serve needs --pack FILE and --weights PATH... (or --ref for the CPU reference model)")
        if len(args.weights) > 2 and registry.pack_type(args.pack) != "media":
            raise SystemExit("--weights takes the target model (a GGUF file, or a checkpoint directory) and optionally a drafter file (speculative pair)")
        from .. import api
        media = registry.pack_type(args.pack) == "media"         # a media model's weights are its projector and its text model
        def open_one(replica):
            return api.Model([args.pack] + list(args.overlay or []), args.weights if media else args.weights[0],
                           drafter=args.weights[1] if len(args.weights) > 1 and not media else None,
                           mesh=mesh_of({a: getattr(args, a) for a in RANK_AXES}, args.dp, args.device, replica), store=args.store, B=args.max_running_requests or 8, numerics=args.numerics, act=args.act, index=args.index,
                           kv=args.kv, pool_tokens=pool, mode=mode, config=dict(max_num_seqs=args.max_running_requests, max_model_len=args.context_length,
                                                                     max_num_batched_tokens=args.max_num_batched_tokens,
                                                                     long_prefill_token_threshold=args.long_prefill_token_threshold,
                                                                     kv_dtype=None if args.kv == "auto" else args.kv))
        mos = [open_one(i) for i in range(args.dp)]
        mo = mos[0]
        if len(mos) > 1 and mo.type != "decoder":
            raise SystemExit(f"--dp {args.dp}: only decoder packs run data parallel, not {mo.type}")
        if mo.type == "media":                   # the library tokenizes; the text model GGUF carries the template and the pieces
            return mo.runner, None, args.context_length or mo.backend.bucket["maxctx"]
        tdir = args.tokenizer or os.path.dirname(os.path.abspath(args.weights[0]))
        if not os.path.exists(os.path.join(tdir, "tokenizer.json")) and not args.tokenizer:
            raise SystemExit("no tokenizer: pass --tokenizer DIR (a Hugging Face tokenizer directory)")
        tok = HFTokenizer(tdir)
        if mo.type == "decoder":
            mo.runner = ReplicaSet([m.runner for m in mos]) if len(mos) > 1 else mo.runner
            mo.runner.eos = set(tok.eos_ids)        # the pack opens (and is verified) before the tokenizer is read
        ctx = mo.cfg.max_model_len if mo.cfg else args.context_length or mo.backend.max_len   # clamped to the handle's limit
        return mo.runner, tok, ctx
    seqs = min(args.max_running_requests or be.max_seqs, be.max_seqs)
    eng = registry.runner(be, Config(max_num_seqs=seqs, max_model_len=ctx, kv_dtype="f16" if args.kv == "auto" else args.kv, prefix_cache=caps_of(be).prefix_cache,
                                     long_prefill_token_threshold=args.long_prefill_token_threshold,
                                     **({"max_num_batched_tokens": args.max_num_batched_tokens} if args.max_num_batched_tokens is not None else {})),
                 eos_ids=tok.eos_ids, **({"mode": mode} if mode else {}))
    return eng, tok, ctx


RANK_AXES = tuple(a for a in PM.MESH_AXES if a != "dp")   # a flag each: the axes of one replica's lockstep group


def mesh_of(axes, dp, device, replica=0):
    """The mesh of dp replica `replica` over {axis: size} (RANK_AXES): one device (--device) alone; else its prod(sizes) devices of the
    ordinals 0 .. dp*prod(sizes)-1."""
    r = math.prod(axes.values())
    if r == dp == 1:
        return registry.Mesh.single(device)
    return registry.Mesh(tuple(range(replica * r, (replica + 1) * r)), axes)


def positive(v):
    """An integer flag that must be at least 1."""
    if not v.isdigit() or int(v) < 1:
        raise argparse.ArgumentTypeError(f"{v!r} is not an integer >= 1")
    return int(v)


def positive_float(v):
    """A finite float flag that must be strictly above 0."""
    try:
        x = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not a positive number")
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError(f"{v!r} must be a finite number > 0")
    return x


def parser():
    ap = argparse.ArgumentParser(prog="goethe-engine serve")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--context-length", type=int)
    ap.add_argument("--max-running-requests", type=int)
    ap.add_argument("--max-waiting-requests", type=positive, metavar="N",
                    help="maximum requests waiting beyond running capacity before rejecting with HTTP 429 (default: 4 x running)")
    ap.add_argument("--request-timeout", type=positive_float, metavar="S", default=3600.0,
                    help="per-request wall timeout in seconds before cancelling and returning HTTP 504 (default 3600: no handler waits forever)")
    ap.add_argument("--max-num-batched-tokens", type=positive, help="tokens one engine step runs at most (prefill chunks and decodes; default 2048)")
    ap.add_argument("--long-prefill-token-threshold", type=positive,
                    help="cap one long prompt's prefill chunk per step so decodes and short prompts share the step (default: uncapped)")
    ap.add_argument("--served-model-name")
    ap.add_argument("--api-key", default=os.environ.get("GOETHE_ENGINE_API_KEY"))
    ap.add_argument("--pack", metavar="FILE", help="signed kernel pack (.gcpack, signature in FILE.sig)")
    ap.add_argument("--weights", nargs="+", metavar="PATH", help="target weights, then a drafter's for a speculative pair (a media model: "
                                                                 "its projector, then its text model)")
    ap.add_argument("--instruction", help="media models: the transcription instruction when the pack's bucket declares none (io.instruction)")
    ap.add_argument("--tokenizer", metavar="DIR", help="Hugging Face tokenizer dir (default: the weights' dir)")
    ap.add_argument("--numerics", choices=NK.KEYWORDS, default=NK.DEFAULT,
                    help="the least a request accepts; the fastest bucket meeting it runs. tolerance (default): KL-bounded, an invariant bucket "
                         "meets it; invariant: independent of the batch (invariant-hp: 16-bit activations); reference: bitwise llama.cpp, one stream")
    ap.add_argument("--act", choices=("auto", "a8", "a16"), default="auto", help="activation precision of deterministic buckets")
    ap.add_argument("--kv", choices=("auto", *PM.KV_AXIS), default="auto", help="KV cache dtype (auto: f16 when the pack has it, else its fp8 or fp4)")
    ap.add_argument("--kv-pool-tokens", type=int, metavar="N", help="KV pool size in tokens instead of all free device memory (a pack's "
                                                                    "paged pool; at least --context-length, which it needs)")
    ap.add_argument("--mode", choices=sorted(registry.MODES), help="run the decoder engine in a mode (rl: rollouts whose logprobs a trainer reproduces; "
                                                                   "needs --numerics invariant or reference, no --dp)")
    ap.add_argument("--rl-weights-dir", metavar="DIR", help="--mode rl: the one directory POST /v1/rl/weights reads files from (unset: none)")
    ap.add_argument("--ref", action="store_true", help="CPU reference model (dev, tests)")
    ap.add_argument("--ref-type", choices=("decoder", "embedding", "encoder-decoder"), default="decoder", help="model type of the --ref model")
    ap.add_argument("--overlay", action="append", metavar="FILE", help="signed overlay of the pack (more arches, formats): repeatable")
    ap.add_argument("--store", metavar="DIR", help="pack 4 blob store directory (default $GOETHE_BLOB_STORE)")
    ap.add_argument("--index", metavar="DIR", help="the signed pack index (index.json, index.sig) whose entry's spec cell chooses a pair or "
                                                   "its target alone where the pack has no pack check record")
    ap.add_argument("--dp", type=positive, default=1, metavar="N", help="data parallel: N replicas of the pack on devices 0 .. N-1 (decoder packs), "
                                                                        "routed by cached prefix then load; --device is ignored")
    for a in RANK_AXES:
        ap.add_argument(f"--{a}", type=positive, default=1, metavar="N", help=f"{a} parallel: each replica's lockstep group spans N times the devices "
                        f"(a decoder pack with rank programs of that mesh, a platform that runs the axis); devices 0 .. dp*group-1, --device is ignored")
    ap.add_argument("--device", type=int, default=-1, help="device ordinal (default: the current device)")
    return ap


def make_server(args):
    eng, tok, ctx = build(args)   # an HFTokenizer compiled its chat template as it loaded (tool_history), not in the first request
    s = SS.Server(eng, tok, args.served_model_name or "goethe-engine", ctx, args.api_key,
               max_waiting_requests=getattr(args, "max_waiting_requests", None),
               request_timeout=getattr(args, "request_timeout", None))
    s.instruction = getattr(args, "instruction", None)
    s.weights_dir = getattr(args, "rl_weights_dir", None) and os.path.realpath(args.rl_weights_dir)
    s.receipt = SS.make_receipt(getattr(eng, "backend", None), args, getattr(eng, "policy", None))
    s.thread.start()
    s.watchdog.start()
    h = type("H", (SH.Handler,), {"srv": s})
    httpd = ThreadingHTTPServer((args.host, args.port), h)
    httpd.daemon_threads = True
    return httpd, s


DRAIN_S = 30   # longest a shutdown waits for requests in flight (goethe's supervisor kills after its own grace)


def main(argv):
    args = parser().parse_args(argv)
    try:
        httpd, s = make_server(args)
    except EngineError as e:   # the pack, the device or a flag refuses: one line, never a traceback
        sys.exit(f"goethe-engine: {'pack ' if isinstance(e, Refused) else ''}REFUSED: {e}")
    print(f"goethe-engine serving {s.name} on http://{args.host}:{httpd.server_address[1]}", file=sys.stderr, flush=True)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=httpd.shutdown, daemon=True).start())   # shutdown waits for this thread
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:   # drain: no new connections, new requests and /health get 503, requests in flight finish (at most DRAIN_S)
        httpd.server_close()
        with s.lock:
            s.dead = s.dead or "shutting down"
        end = time.monotonic() + DRAIN_S
        while s.active and time.monotonic() < end:
            time.sleep(0.05)
        s.stop = True
