"""Pack builder: one declarative pack spec (JSON, data only) -> the manifest and blobs pack.write makes a pack of.

spec  {abi, model {name, type, ...}, runtime {kind, version}, contracts [..],
       skus [{sku, arch, cc, lib, requires {sms, smem_block, name}, tune}],          one row per built library
       variants [{id, quant, source {hf_repo, revision}, files [paths], keys [..]}],  structure computed from the files
       plans {name: path},                                                            bucket plan blobs
       buckets [{suffix, role, variant, contract, ncol, maxctx, plan, ...}],          per SKU: id role.sku.contract.suffix
       spec [{name, target: name, drafter: name, policy}],                            per SKU; a template's name is contract.suffix
       measured {sku: {device {...}, step_us {name: us}}}}                            bench rows only
Paths are relative to the spec file. Values a build can read are read, never typed: structure from the model files, weight sizes from
the files, weight sizes and sha256 from the files, cuda from nvcc, blob sizes by write; step_us and the hw record hash exist only where
measured has them."""
import hashlib
import json
import os
import re
import subprocess

from . import __version__, pack as P, structure

TEMPLATE_KEYS = ("suffix", "plan")      # bucket template fields the builder turns into id, files and plan


def file_sha256(path):
    """sha256 of a model file, streamed in 16 MiB reads. O(bytes) time, O(1) space."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def nvcc_version():
    """The CUDA version of the nvcc on PATH (what the libraries were built with); refused without nvcc."""
    try:
        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise P.PackError(f"nvcc: {e} (the pack's cuda is read from the toolchain that built its libraries)")
    m = re.search(r"release (\d+\.\d+)", out)
    P.need(m, "nvcc --version: no release number")
    return m[1]


def manifest(spec, base, cuda=None):
    """(manifest dict, [blob bytes]) of spec; base is the directory its paths are relative to. O(files + skus x buckets)."""
    path = lambda p: os.path.join(base, p)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    blobs, plans = {}, {}
    for name, p in spec.get("plans", {}).items():
        b = open(path(p), "rb").read()
        blobs[sha(b)], plans[name] = b, sha(b)
    weights, variants = [], {}
    for v in spec["variants"]:
        files = [path(f) for f in v["files"]]
        idx = list(range(len(weights), len(weights) + len(files)))
        weights += [dict(file=os.path.basename(f), bytes=os.path.getsize(f), sha256=file_sha256(f)) for f in files]
        variants[v["id"]] = dict(structure=structure.describe(files, v.get("keys", [])), weights=idx, desc=dict(quant=v["quant"]),
                                 source=v["source"])
    windex = {v: variants[v]["weights"][0] for v in variants}
    names = [f"{t['contract']}.{t['suffix']}" for t in spec["buckets"]]
    P.need(len(set(names)) == len(names), f"bucket templates named twice (contract.suffix): {sorted({n for n in names if names.count(n) > 1})}")
    buckets, spec_out, hw = [], [], {}
    for s in spec["skus"]:
        P.need(os.path.isfile(path(s["lib"])), f"sku {s['sku']}: library {s['lib']} is not built")
        lib = open(path(s["lib"]), "rb").read()
        blobs[sha(lib)] = lib
        libname = os.path.basename(s["lib"])
        measured = spec.get("measured", {}).get(s["sku"])
        if measured:
            hw[s["sku"]] = sha(json.dumps(measured["device"], sort_keys=True).encode())
        bid = lambda t: f"{t['role']}.{s['sku']}.{t['contract']}.{t['suffix']}"
        by_name = {}
        for t in spec["buckets"]:
            b = {k: v for k, v in t.items() if k not in TEMPLATE_KEYS}
            b.update(id=bid(t), sku=s["sku"], weights=windex[t["variant"]], lib=libname, requires=dict(arch=s["arch"], cc=s["cc"], **s["requires"]),
                     files={libname: sha(lib), **({"plan.json": plans[t["plan"]]} if t.get("plan") else {})}, tune={**s.get("tune", {}), **t.get("tune", {})})
            if t.get("plan"):
                b["plan"] = "plan.json"
            us = (measured or {}).get("step_us", {}).get(f"{t['contract']}.{t['suffix']}")
            if us is not None:
                b["step_us"] = us
            buckets.append(b)
            by_name[f"{t['contract']}.{t['suffix']}"] = b["id"]
        for x in spec.get("spec", []):
            P.need(x["target"] in by_name and x["drafter"] in by_name, f"spec {x.get('name')}: {x['target']} / {x['drafter']} name no bucket template")
            spec_out.append(dict(x, target=by_name[x["target"]], drafter=by_name[x["drafter"]]))
    m = dict(schema=P.SCHEMA, abi=spec["abi"], compiler=dict(name="goethe-engine pack build", version=__version__), model=dict(spec["model"], weights=weights),
             arch=spec["skus"][0]["arch"], arches={s["arch"]: dict(platform="cuda", cc=s["cc"]) for s in spec["skus"]}, cuda=cuda or nvcc_version(), hw=hw, runtime=spec["runtime"], contracts=spec["contracts"],
             variants=variants, buckets=buckets, spec=spec_out)
    return m, list(blobs.values())


SEEDS = (1, 2, 3)


def check(pack, weights, drafter, trusted=None, n=32, sku=None):
    """{arch, pairs, failures} on this device, each a claim the pack makes proved by running it: a speculative pair the loader serves (per
    numerics) samples at temperature 1 what its target alone samples, seed by seed, and the seeds differ (and for a batched pair with
    lanes > 1, a concurrent multi-sequence sampled batch matches each sequence's target-alone output); at invariant numerics a prompt
    continues the same whole and chunked, and a pair that declares state_restore continues a restored turn as a cold one. O(pairs x seeds x n) steps."""
    from .api import Model
    # ponytail: the pairs the loader picks per numerics, not every pair of the arch; check each when a pack serves a pair by policy
    pairs, failures, arch = [], [], None
    model = lambda d, numerics, B=1, **cfg: Model(pack, weights, drafter=d, B=B, numerics=numerics, trusted=trusted, sku=sku, config=cfg or None)
    def runs(mo, prompt, seeds=SEEDS):
        return [mo.generate([prompt], n, temperature=1.0 if s else 0.0, seed=s)[0] for s in seeds]
    def batch_items(vocab, nb):
        m = max(2, min(16, vocab - 2))
        return [([1 + (i * 7 + j) % m for j in range(6 + i)], i + 1) for i in range(nb)]
    def batch_run(mo, items):
        r, out = mo.runner, {}
        for i, (p, s) in enumerate(items):
            r.add_request(i, list(p), mo.sampling(max_tokens=n, temperature=1.0, seed=s))
        while r.has_work():
            for o in r.step():
                if o.finish_reason == "error":
                    raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
                out.setdefault(o.rid, []).extend(o.token_ids)
        return [out.get(i, []) for i in range(len(items))]
    def prompt(mo, k):   # k varied ids inside the vocabulary and the handle's room for n more tokens
        return [1 + (i * 131 + 7) % (mo.backend.vocab_size - 2) for i in range(min(k, (mo.backend.max_len - 2 * n) // 2))]
    for numerics in ("invariant", "tolerance"):
        spec_runs, ref, ref_batch, ref_id = [], None, {}, None
        bs, bi = [1], 0
        while bi < len(bs):
            B = bs[bi]
            bi += 1
            try:
                with model(drafter, numerics, B=B) as mo:
                    if not mo.backend.spec:
                        break
                    b = mo.backend.bucket
                    arch = b["requires"]["arch"]
                    if B == 1:
                        wide = sorted({P.lanes(t) for t, *_ in P.spec_pairs(mo.backend.m, sku=b["sku"], want=P.wanted(numerics, single=False))
                                       if P.lanes(t) > 1 and t["id"] != b["id"] and t["id"] not in pairs})
                        bs.extend(wide)
                    if b["id"] in pairs or any(r[0] == b["id"] for r in spec_runs):
                        continue
                    try:
                        got = runs(mo, list(range(1, 9)))
                    except RuntimeError as e:
                        got = e
                    bgot, bitems = None, None
                    nb = min(P.lanes(b), 4)
                    if nb > 1:
                        bitems = batch_items(mo.backend.vocab_size, nb)
                        if mo.backend.max_seqs < nb:
                            bgot = RuntimeError(f"pair advertises {P.lanes(b)} lanes but runtime reports max_seqs={mo.backend.max_seqs}")
                        else:
                            try:
                                bgot = batch_run(mo, bitems)
                            except RuntimeError as e:
                                bgot = e
                    restored = None
                    if numerics == "invariant" and mo.backend.caps["state_restore"]:   # exact only where prefill is chunk invariant
                        t1 = prompt(mo, 512)
                        t2 = t1 + t1[:16]
                        try:
                            mo.generate([t1], 2 * n, temperature=0.0)   # turn 1 runs on past its snapshot
                            restored = (t2, runs(mo, t2, (None, 1)))
                        except RuntimeError as e:
                            restored = (t2, e)
                    spec_runs.append((b["id"], got, bitems, bgot))
                if restored:                     # the cold turn on a handle of its own, once the warm one is closed (one model on the device at a time)
                    with model(drafter, numerics, B=B, prefix_cache=False) as cold:
                        if restored[1] != runs(cold, restored[0], (None, 1)):
                            failures.append(f"{b['id']}: a turn restored from its snapshot continues unlike a cold one (state_restore)"
                                            + (f": {restored[1]}" if isinstance(restored[1], Exception) else ""))
            except P.PackError:
                if B == 1:
                    break                    # the pack serves nothing at these numerics on this device
        if spec_runs:
            try:
                with model(None, numerics) as mo:
                    ref_id = mo.backend.bucket["id"]
                    ref = runs(mo, list(range(1, 9)))
                    for _, _, bitems, _ in spec_runs:
                        if bitems:
                            for p_i, s_i in bitems:
                                k = (tuple(p_i), s_i)
                                if k not in ref_batch:
                                    ref_batch[k] = mo.generate([p_i], n, temperature=1.0, seed=s_i)[0]
            except P.PackError:
                ref = None
        if numerics == "invariant" and ref is not None:
            with model(None, numerics, prefix_cache=False, max_num_batched_tokens=4096) as whole:
                long = prompt(whole, 600)
                wref = runs(whole, long, (None, 1))
            with model(None, numerics, prefix_cache=False, max_num_batched_tokens=16) as chunked:
                if runs(chunked, long, (None, 1)) != wref:
                    failures.append(f"{ref_id}: a prompt continues differently whole and in 16-token chunks (invariant numerics)")
        if ref is None:
            continue
        for t, got, bitems, bgot in spec_runs:
            if t in pairs:
                continue
            pairs.append(t)
            if isinstance(got, Exception):
                failures.append(f"{t}: a sampled request fails: {got}")
            elif len({tuple(x) for x in got}) < len(SEEDS):
                failures.append(f"{t}: seeds {SEEDS} give the same tokens: the round ignores sampling")
            elif got != ref:
                failures.append(f"{t}: a seeded sample differs from its target alone's (seed {SEEDS[[g == r for g, r in zip(got, ref)].index(False)]})")
            if bitems is not None:
                bref = [ref_batch[(tuple(p_i), s_i)] for p_i, s_i in bitems]
                if isinstance(bgot, Exception):
                    failures.append(f"{t}: a batched sampled request (B={len(bitems)}) fails: {bgot}")
                elif bgot != bref:
                    bad_i = [g == r for g, r in zip(bgot, bref)].index(False)
                    failures.append(f"{t}: batched sample differs from target alone (B={len(bitems)}, item {bad_i}, seed {bitems[bad_i][1]})")
    P.need(pairs, "this device serves none of the pack's speculative pairs: nothing to check")
    return dict(arch=arch, pairs=pairs, failures=failures)


def build(spec_path, out, key=None, cuda=None, store=None):
    """Build the pack of the spec at spec_path into out (signed with key when given); returns the manifest bytes."""
    spec = json.load(open(spec_path))
    m, blobs = manifest(spec, os.path.dirname(os.path.abspath(spec_path)), cuda)
    raw = P.write(out, m, blobs, store=store)
    if key:
        P.sign_pack(out, key)
    return raw
