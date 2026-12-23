#!/usr/bin/env python3
r"""Kernel pack reader and writer (pack ABI 3 and 4). A pack is ONE file, NAME.gcpack, for one model; its buckets may target several GPU
architectures (3.1 arches). write() is the one way to make a pack: it validates the manifest and frames it. Layout (stdlib framing):

  b"GCPACK3\n"  u64le N  header (N bytes of JSON {"manifest": [off, len], "blobs": {sha256: [off, len] or [off, len, "xz"]}})  payload
  offsets count from the end of the header; manifest = manifest.json, blobs = every bucket file, named by the sha256 of its raw bytes;
  len = stored bytes, "xz" = the blob is one xz stream (the only codec; read with a 64 MiB decoder memory limit and a raw size cap)

The signature (gc-sig-1, detached, PACK.sig, or the index entry's) is ECDSA over sha256(b"gc-pack-3\n" + manifest bytes): the manifest
names every blob by its sha256, and a blob is hash-checked when it is extracted, so a file with holes is as safe as a whole one for
the blobs actually used. Weights are not in the pack: a manifest "variant" names the structure of the model files its buckets were
compiled for (structure.py: tensor table and metadata keys, no weight bytes); the loader checks the files it is given against it.

Manifest: model.weights (informational: the files the gates ran on), variants {id: {structure, weights: [model.weights indices]}},
buckets[] each with variant, role, sku, contract, ncol, maxctx, files, lib, requires, numerics axes, step_us.

Axes (3.1, additive; derived when absent, so a 3.0 manifest reads unchanged): bucket "platform" (cuda), "kind" (decode: a batch
ladder bucket | stream: one sequence a token a launch | prefill: a prompt chunk a launch | verify: a speculative verify), "mesh"
({axis: size} over dp tp pp ep sp; absent or {} = one device); manifest "arches" {arch: {...}}, model "type" (decoder).
Overlay: a container of the same framing whose manifest has schema "gc-pack-overlay" and "base" = sha256 of the base manifest bytes;
signed on its own (sha256(b"gc-overlay-3\n" + overlay manifest bytes)), it adds buckets, variants, weights, hw, blob_raw, spec and
arches (a new GPU arch or quant format) without touching or re-signing the base. merge() joins them fail-closed.

Pack 4 (b"GCPACK4\n", manifest abi 4.x, signed over sha256(b"gc-pack-4\n" + manifest bytes)): the same container with the blobs outside
it, in a content-addressed store (Store: open(sha256) -> the stored bytes as a file and their entry; DirStore: a directory of <sha256>.xz
or <sha256>, a download cache; a network transport is another Store). Every blob a v4 bucket names has its raw
size pinned in the signed manifest; a store blob is checked exactly as an embedded one (pin, xz limits, hash). The magic fixes the major:
a v4 file with an abi 3 manifest, or the reverse, is refused, so a signature never carries across.

  python -m goethe_engine.pack verify FILE [--sig F] [--arch sm_XX] [--partial [--model-dir D] [--sku S]]   check, discard
  python -m goethe_engine.pack show FILE [--sig F]                   one line per bucket
  python -m goethe_engine.pack need PREFIX --model-dir D [--arch A --sku S --numerics ..]  the byte ranges a download must fetch
"""
import hashlib, json, os, subprocess, sys

from ..core import numerics as NK
from . import fit as PF
from . import manifest as PM
from . import select as PS
from . import verify as PV


def parser():
    import argparse
    ap = argparse.ArgumentParser(prog="goethe-engine pack", formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__ + """
verify prints {"ok": true, "manifest_sha256", "keyid", "abi", "arch", "runtime": {"kind", "version"}, "buckets", "variants": [ids]}, and with
--partial "weights": the names of the model files of --model-dir the branch matched (the --weights of serve).
Without --partial every blob of every bucket is extracted and hash-checked; with --partial only the manifest signature and the blobs of the
branch --model-dir chooses (a variant by structure, --sku else every SKU, the numerics flags). --sig defaults to FILE.sig.
need reads a PREFIX file (the first bytes of a pack: 16 bytes, the header, the manifest) and prints {"manifest_sha256", "prefix": {off, len},
"ranges": [{off, len, sha256}]}: the byte ranges of exactly the blobs the branch needs; the manifest's signature is checked by `verify`
once the ranges are fetched, and the caller compares manifest_sha256 with the index entry's.
Exit 0 ok; 1 refused (signature missing or bad, key id not pinned, container malformed, a needed blob missing or not hashing to its name,
ABI major not 3, runtime not run here, --arch differs, no variant has the model's structure), reason on stderr.
runs (signature and manifest only: no blob, no weights, no model load) asks whether the visible device runs one of the pack's SKUs and
prints {"runs": true|false, "sku": the SKU it would run or null, "device": name, "sms": N, "why": the reason or null}: exit 0 runs, 3 not.
build reads a pack SPEC (JSON, data only; goethe_engine/pack/build.py) and writes the pack to --out, signed with --key when given; it prints
{"manifest_sha256", "out", "variants", "buckets"}.
check runs the signed pack's target alone with --weights TARGET (and every speculative pair this device serves, each opened by its target
bucket, with --weights TARGET DRAFTER) and records in PACK.check.json, per arch, the targets and pairs it checked and their failures: the runtime serves at least each
batch bucket's lanes, at invariant numerics a batch samples what each sequence alone samples, at tolerance numerics each lane of a
greedy batch stays within build.TOL_KL nats mean KL of its sequence alone (tol {bucket: the worst lane's}), and a prefill in 16-token chunks, split
before its last token and split at its last block boundary continues as a whole one, and on a handle with a prefix cache a request
that hits a cached prefix continues as it cold (greedy and each seed, at B=1 and B = min(8, lanes)) (and, with --cells only, measured and never a failure, B new prompts in one step against B single prefills: ttft {bucket: {lanes, gain, serial_ms, batch_ms}},
and B requests decoding together against one, on that bucket's handle and on a pair's with lanes B > 1: decode {bucket: {lanes, gain,
one_tok_s, batch_tok_s}}, and where that handle keeps a prefix cache B prompts behind one cached prefix against the same prompts without
it: prefix {bucket: {lanes, gain, cold_ms, hit_ms, shared}}; and on each pair that serves exact acceptance the decode tokens/s at each batch
size b with its rounds and without: spec {bucket: {b, on_tok_s, off_tok_s}}; the decode without rounds is proved equal to its target alone's
with or without --cells; the record says cells true or false, and one without cells carries none of ttft, decode, prefix, spec; --cells beside a passing record writes it after each handle's cells and --cell-buckets limits them to those target buckets, keeping the other cells it has; the engine opens a pair's target alone at a concurrency its cell measured faster without rounds, and an opened pair runs no round at the
batch sizes it measured faster without); an encoder-decoder pack instead
proves a transcription sampled on the device equal to the host sampler's (greedy and each seed), sampled [bucket] in a passing record,
the buckets serve takes a transcription temperature on;
the runtime serves exactly each pair's lanes, each pair's greedy equals its target alone's (one sequence and a batch), and each samples at
temperature 1 what its target alone samples, with every acceptance rule its handle serves per request (rejection: sampling stays in the vocabulary and live, and its
tokens 2-3 over 4096 seeds pass a chi-square test against the target alone's, recorded as chi2 {pair: {n, p}}); from minor 5 each checked
target's invariant_over values are proved on its own handle (proved: per bucket the values that passed) and a declared max_beam above 1
or checkpoints block, or turn without a restore proof, fails; index build lists a pack's paired targets (from minor 5 any target) only on arches it passed (a paired variant: having run each of its pairs there),
and no variant of an arch whose record failed; exit 0 passed, 1 failed.
plan reads a PREFIX file and prints {"manifest_sha256", "variants": [{id, role, quant, source, files [{name, bytes}], max_ctx, lanes, state, resident, runs, why}]}:
what each variant downloads, its device/host state and resident bytes, and whether the visible device and host memory run it (runs null without a visible device); no weights needed.
""")
    ap.add_argument("cmd", choices=("verify", "show", "need", "runs", "plan", "build", "sign", "check"))
    ap.add_argument("--weights", nargs="+", help="check: the target model, then its drafter (a pack with speculative pairs; omitted: the files the pack's drafter names in the target's folder)")
    ap.add_argument("--cells", action=argparse.BooleanOptionalAction, default=False, help="check: also measure the cells (ttft, decode, prefix, spec); beside this engine's passing record of the pack: the cells only; default --no-cells: the proofs only")
    ap.add_argument("--cell-buckets", nargs="+", help="check --cells beside a passing record: only these target buckets' cells run (a pair's: its target's id); the record keeps the other cells it has")
    ap.add_argument("--prior", help="check: a prior passing PACK.check.json whose unchanged buckets carry their proofs (default: existing FILE.check.json)")
    ap.add_argument("file")
    ap.add_argument("--sig")
    ap.add_argument("--store", help="pack 4 blob store directory (default $GOETHE_BLOB_STORE)")
    ap.add_argument("--overlay", action="append", default=[], help="a signed overlay merged into the pack (repeatable)")
    ap.add_argument("--arch")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--model-dir")
    ap.add_argument("--sku")
    ap.add_argument("--numerics", default=NK.DEFAULT, choices=NK.KEYWORDS)
    ap.add_argument("--act", default="auto")
    ap.add_argument("--kv", default="auto")
    ap.add_argument("--out", help="build: the pack file to write")
    ap.add_argument("--key", help="build, sign: the private key PEM to sign it with")
    return ap


def main(a):
    o = parser().parse_args(a)

    def files_of(d):
        from .index import model_sets
        sets = model_sets(d)
        PM.need(sets, f"{d}: no model files (*.safetensors, *.gguf)")
        for fs in sets:
            bs = []
            for s in [o.sku] if o.sku else sorted({b["sku"] for b in m["buckets"]}):   # no --sku: every SKU's branch (no device here)
                try:
                    bs += PS.branch(m, fs, sku=s, numerics=o.numerics, act=o.act, kv=o.kv)[1]
                except PM.PackError as e:
                    last = e
            if bs:
                chosen[:] = [os.path.basename(f) for f in fs]
                dfs, dbs = PS.drafter_branch(m, sets, set(fs), {b["sku"] for b in bs}, numerics=o.numerics, act=o.act, kv=o.kv)
                drafter[:] = [os.path.basename(f) for f in dfs]
                return bs + dbs
        raise last
    chosen, drafter = [], []
    try:
        if o.cmd == "build":
            from .build import build
            PM.need(o.out, "build takes --out")
            raw = build(o.file, o.out, o.key, store=o.store)
            m = json.loads(raw)
            print(json.dumps(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), out=o.out, variants=sorted(m["variants"]), buckets=len(m["buckets"]))))
            return
        if o.cmd == "check":
            from ..check import check
            with open(o.file, "rb") as f:
                raw = PV.read_container_v(f, os.path.getsize(o.file))[3]
            from .. import __version__
            m, w = json.loads(raw), o.weights or []
            d = w[1] if len(w) == 2 else PS.drafter_in(m, w[0]) if len(w) == 1 and m.get("spec") else None
            PM.need(len(w) in (1, 2) and bool(d) == bool(m.get("spec")), "check takes --weights TARGET DRAFTER for a pack with speculative pairs "
                 "(TARGET alone where its folder holds the files the pack's drafter names), else --weights TARGET")
            rec, old, arch = PV.checks(o.file, hashlib.sha256(raw).hexdigest()), None, None
            if o.cells and rec:   # cells beside this device's passing proofs of this pack by this engine: they alone run
                sk = o.sku or PS.pick_sku(m, PS.device())
                arch = next(b["requires"]["arch"] for b in m["buckets"] if b["sku"] == sk)
                old = rec.get(arch) if (rec.get(arch) or {}).get("engine") == __version__ else None
                bad = old["failures"] if old else []
                PM.need(not bad, f"--cells: this engine's pack check of this pack failed on {arch} ({bad[:1]}): a failing pack gets no cells; "
                     "fix it and run pack check again")
            PM.need(not o.cell_buckets or old, "--cell-buckets: with --cells beside this engine's passing record of the pack (the cells only)")
            def put(r):   # r as its arch's record in PACK.check.json; the cells only: after each handle too (a stopped check keeps them)
                r = dict(r)
                a = r.pop("arch") or arch
                rec[a] = dict(r, engine=__version__)
                PV._atomic(o.file + ".check.json", [(json.dumps(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), arches=rec), indent=1, sort_keys=True) + "\n").encode()])
                return r
            prior = None if old else (o.prior or (o.file + ".check.json" if os.path.lexists(o.file + ".check.json") else None))
            r = put(check(o.file, w[0], d, sku=o.sku, cells=o.cells, proofs=old, only=o.cell_buckets, save=put, prior=prior))
            print(json.dumps(r))
            sys.exit(1 if r["failures"] else 0)
        if o.cmd == "sign":
            PM.need(o.key, "sign takes --key")
            print(json.dumps(dict(sig=o.file + ".sig", keyid=PV.sign_pack(o.file, o.key))))
            return
        if o.cmd == "plan":
            with open(o.file, "rb") as f:
                v, _, _, raw, _ = PV.read_container_v(f, os.fstat(f.fileno()).st_size + (1 << 40))   # a prefix: sections are not range-checked
            m = PV.check_manifest(raw, PM.ABI4 if v == 4 else PM.ABI, o.arch)
            try:
                dev = PS.device()
            except (OSError, subprocess.CalledProcessError, PM.PackError):
                dev = None
            print(json.dumps(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                                  variants=PS.plan(m, dev, host_free=PF.host_free() if dev is not None else None))))
            return
        if o.cmd == "need":
            with open(o.file, "rb") as f:
                v, blobs, base, raw, end = PV.read_container_v(f, os.fstat(f.fileno()).st_size + (1 << 40))   # a prefix: sections are not range-checked
            m = PV.check_manifest(raw, PM.ABI4 if v == 4 else PM.ABI, o.arch)
            PM.need(o.model_dir, "need takes --model-dir")
            bs = files_of(o.model_dir)
            hs = PV.blob_hashes(bs)
            PM.need(v == 4 or all(h in blobs for h in hs), "a needed blob is missing from the container header")
            print(json.dumps(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), prefix=dict(off=0, len=end),
                                  ranges=[dict(off=base + PV.blob_entry(blobs[h], h)[0], len=PV.blob_entry(blobs[h], h)[1], sha256=h,
                                               **({"codec": "xz"} if PV.blob_entry(blobs[h], h)[2] else {})) for h in hs if h in blobs],
                                  **({"store": [h for h in hs if h not in blobs]} if v == 4 else {}))))   # pack 4: fetch these by hash
            return
        st = PV.stage(o.file, o.sig, arch=o.arch, defer=True, overlays=o.overlay, store=o.store)
        if o.cmd == "runs":
            m = st.manifest
            st.close()
            dev = PS.device()
    except (PM.PackError, OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"pack: REFUSED: {e}")
    if o.cmd == "runs":
        try:
            sku, why = PS.pick_sku(m, dev, o.sku), None
            tb = [b for b in m["buckets"] if b["sku"] == sku and b["role"] == "target"] or [b for b in m["buckets"] if b["sku"] == sku]
            if tb:
                PF.host_fit([min(tb, key=lambda b: PF.host_need([b]))], PF.host_free(), sku)
        except PM.PackError as e:
            sku, why = None, str(e)
        print(json.dumps(dict(runs=sku is not None, sku=sku, device=dev["name"], sms=dev["sms"], why=why)))
        sys.exit(0 if sku else 3)
    try:
        m = st.manifest
        if o.cmd == "verify":
            if o.partial:
                PM.need(o.model_dir, "--partial takes --model-dir")
                st.ensure(files_of(o.model_dir))
            else:
                st.ensure(None)
            print(json.dumps(dict(ok=True, manifest_sha256=st.manifest_sha256, keyid=st.keyid, abi=m["abi"], arch=m["arch"], runtime=m["runtime"],
                                  **({"overlays": st.overlays, "arches": sorted(PM.arches(m))} if st.overlays else {}),
                                  buckets=len(m["buckets"]), variants=sorted(m["variants"]), **({"weights": chosen} if chosen else {}),
                                  **({"drafter": drafter} if drafter else {}))))
        else:
            for b in m["buckets"]:
                print(f"{b['id']:40s} {b['variant']:10s} {b['contract']:4s} ncol {b['ncol']:3d} maxctx {b['maxctx']:6d} {len(b['files'])} files")
    except PM.PackError as e:
        sys.exit(f"pack: REFUSED: {e}")
    finally:
        st.close()


if __name__ == "__main__":
    main(sys.argv[1:])
