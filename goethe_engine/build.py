"""Pack builder: one declarative pack spec (JSON, data only) -> the manifest and blobs pack.write makes a pack of.

spec  {abi, model {name, type, ...}, runtime {kind, version}, contracts [..],
       requires [..],                                                                 engine features the pack needs (pack.FEATURES)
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
import math
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace

from . import __version__, pack as P, sign, structure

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
             variants=variants, buckets=buckets, spec=spec_out, **({"requires": spec["requires"]} if "requires" in spec else {}))
    return m, list(blobs.values())


SEEDS = (1, 2, 3)
DRAWS = 4096     # seeded continuations per side of a rejection pair's distribution test
TTFT_REPS = 8    # timed single prefills and timed steps of B; each side keeps its fastest
DECODE = (16, 3)   # decode cell: tokens per request after its first, runs per side; each side keeps its fastest
DECODE_BY = ((0.7, 8), (1.0, 8), (0.0, 2048))   # the decode cell's other classes, timed as it is: (temperature, prompt tokens), a long
                                                # one cut to the pool
HIT = 8          # tokens per request of the prefix-hit proof: B = 8 of them fit beside their shared prefix in a small pool at once
TOL = (8, 20)    # the tolerance batch proof: greedy tokens per lane, top log-probabilities per token (the most a request may ask)
TOL_KL = 0.1     # nats: the most a lane's mean KL from its sequence alone may be (tol_kl): measured on one 8-lane tolerance bucket,
                 # correct lanes 0.049 at most, lanes that read another row's state up to 0.834 (5 of 7 above 0.1); 2x the correct maximum


def chi2_sf(x, k):
    """P(X >= x) for X chi-square with k degrees of freedom: the regularized upper gamma Q(k/2, x/2) as its finite series. O(k)."""
    if k < 1 or x <= 0:
        return 1.0
    y, a = x / 2, (k % 2) / 2
    return min(1.0, (math.erfc(math.sqrt(y)) if k % 2 else 0.0)
               + sum(math.exp((a + i) * math.log(y) - y - math.lgamma(a + i + 1)) for i in range(k // 2)))


def chi2_two_sample(a, b):
    """p of a two-sample chi-square test that the paths (token tuples) a and b come from one distribution. A path whose expected count in
    either sample is under 5 counts as its first token, and that too under 5 as one "other" bin. O(len(a) + len(b))."""
    from collections import Counter
    na, nb, both = len(a), len(b), list(a) + list(b)
    low = lambda c: min(na, nb) * c / (na + nb) < 5
    whole = Counter(both)
    first = Counter(x[:1] for x in both if low(whole[x]))
    cat = lambda x: x if not low(whole[x]) else x[:1] if not low(first[x[:1]]) else ()
    ca, cb = Counter(map(cat, a)), Counter(map(cat, b))
    x = 0.0
    for k in set(ca) | set(cb):
        for o, n in ((ca[k], na), (cb[k], nb)):
            e = n * (ca[k] + cb[k]) / (na + nb)
            x += (o - e) ** 2 / e
    return chi2_sf(x, len(set(ca) | set(cb)) - 1)


def tol_kl(a, b):
    """KL(a || b) of two top-n log-probability maps {token: log-probability} over the tokens both list plus one bin for the rest: a lower
    bound of the full KL (merging tokens never raises it); infinite when either side's most likely token is not in the other's list
    (no near tie). O(n)."""
    if not a or not b or max(a, key=a.get) not in b or max(b, key=b.get) not in a:
        return math.inf
    both = a.keys() & b.keys()
    po, qo = 1 - sum(math.exp(a[x]) for x in both), 1 - sum(math.exp(b[x]) for x in both)
    rest = po * (math.log(po) - math.log(max(qo, 1e-300))) if po > 1e-9 else 0.0
    return sum(math.exp(a[x]) * (a[x] - b[x]) for x in both) + rest


def tol_scored(mo, prompts):
    """TOL[0] greedy tokens of each prompt, all admitted at once on mo: per prompt [(token, {token: log-probability})]. O(prompts x TOL)."""
    r, out = mo.runner, {}
    for i, p in enumerate(prompts):
        r.add_request(i, list(p), replace(mo.sampling(max_tokens=TOL[0], temperature=0.0), logprobs=TOL[1]))
    while r.has_work():
        for o in r.step():
            if o.finish_reason == "error":
                raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
            out.setdefault(o.rid, []).extend((t, dict(top)) for t, (_, top) in zip(o.token_ids, o.logprobs or []))
    return [out.get(i, []) for i in range(len(prompts))]


def tol_lane(alone, got):
    """The mean tol_kl of a lane against its sequence alone (tol_scored runs) over each step whose context both share: up to and
    including the first token that differs. O(TOL)."""
    kl = []
    for (a, la), (g, lg) in zip(alone, got):
        kl.append(tol_kl(la, lg))
        if a != g:
            break
    return sum(kl) / len(kl) if kl else math.inf


@contextmanager
def stage(name):
    """pack check's wall seconds of one stage on stderr (an open, a handle's proofs, a cell): a check stopped at its cap names where its
    time went, and the next is sized from these. O(1)."""
    t = time.perf_counter()
    try:
        yield
    finally:
        print(f"goethe-engine: pack check stage {name}: {time.perf_counter() - t:.1f} s", file=sys.stderr, flush=True)


def _bucket_companions(m, b, specs):
    """Buckets opened beside b: drafter buckets for a pair, else same-variant ladder and prefill buckets. O(buckets + spec)."""
    by = {x["id"]: x for x in m["buckets"]}
    if specs:
        return [by[s["drafter"]] for s in specs if s.get("drafter") in by]
    if b.get("role") != "target":
        return []
    vid = b.get("variant")
    lad = [x for x in P.ladder(m, b) if x["id"] != b["id"] and x.get("variant") == vid]
    pf = P.prefill(m, b)
    if pf and pf["id"] != b["id"] and pf.get("variant") == vid and pf not in lad:
        lad.append(pf)
    return lad


def bucket_proof_key(m, bid, engine=__version__):
    """Deterministic sha256 digest of bucket bid's proof inputs: bucket files' sha256s, manifest bucket entry, engine version, arch,
    companions (ladder/prefill or drafter buckets), and pair spec entries if paired. O(buckets + spec) time, O(buckets) space."""
    by = {x["id"]: x for x in m["buckets"]}
    b = by[bid]
    specs = sorted(
        (s for s in m.get("spec", []) if s.get("target") == bid),
        key=lambda s: (s.get("name") or "", s.get("drafter") or "", json.dumps(s, sort_keys=True)),
    )
    comps = _bucket_companions(m, b, specs)
    vmap = m.get("variants") or {}
    variants = {vid: vmap[vid] for vid in sorted({x.get("variant") for x in [b, *comps] if x.get("variant") in vmap})}
    payload = dict(
        schema="gc-bucket-proof-key-1",
        engine=engine,
        abi=m.get("abi"),
        runtime=m.get("runtime"),
        arch=b["requires"]["arch"],
        bucket=b,
        files=b.get("files", {}),
        companions=comps,
        spec=specs,
        variants=variants,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _prior_arch(prior, arch, engine=__version__, trusted=None):
    """Passing prior arch record for arch and engine from a CHECK_JSON path (verified if PATH.sig exists) or dict; None on any mismatch. O(bytes)."""
    if prior is None:
        return None
    if isinstance(prior, (str, os.PathLike)):
        p = os.fspath(prior)
        try:
            raw = P.read_capped(p)
            if os.path.lexists(p + ".sig"):
                sign.verify(raw, P.read_capped(p + ".sig", sign.MAX_SIG), trusted=trusted)
            doc = json.loads(raw)
        except (OSError, ValueError, P.PackError, sign.SignatureError):
            return None
    elif isinstance(prior, dict):
        doc = prior
    else:
        return None
    if not isinstance(doc, dict):
        return None
    if "arches" in doc:
        arches = doc.get("arches")
        rec = arches.get(arch) if isinstance(arches, dict) else None
    else:
        rec = doc if doc.get("arch") == arch else None
    if not isinstance(rec, dict) or rec.get("engine") != engine:
        return None
    if not (isinstance(rec.get("failures"), list) and len(rec["failures"]) == 0):
        return None
    if not (isinstance(rec.get("bucket_proof_keys"), dict) and isinstance(rec.get("targets"), list) and isinstance(rec.get("pairs"), list)):
        return None
    if "proved" in rec and not isinstance(rec["proved"], dict):
        return None
    if "tol" in rec and not isinstance(rec["tol"], dict):
        return None
    return rec


def _carryable(prior_rec, m, arch, engine=__version__):
    """{bid: proof_key} of target buckets in m on arch with an exact valid bucket_proof_key match in prior_rec. O(buckets x spec)."""
    if not prior_rec:
        return {}
    pkeys = prior_rec["bucket_proof_keys"]
    proved = prior_rec.get("proved") or {}
    tol = prior_rec.get("tol") if isinstance(prior_rec.get("tol"), dict) else {}
    paired = {s["target"] for s in m.get("spec", [])}
    checked = set(prior_rec["targets"]) | set(prior_rec["pairs"])
    out = {}
    for b in m["buckets"]:
        bid = b["id"]
        if b.get("role") != "target" or (b.get("requires") or {}).get("arch") != arch or bid not in checked:
            continue
        pk = pkeys.get(bid)
        if not (isinstance(pk, str) and P.HEX.match(pk)):
            continue
        req = {x for x in b.get("invariant_over", ()) if x in P.INVARIANT_OVER}
        if req and not (isinstance(proved.get(bid), list) and req <= set(proved[bid])):
            continue
        sc = b.get("spec_caps") or {}
        ck = sc.get("checkpoints", "none")
        if sc.get("max_beam", 1) > 1 or ck == "block" or (ck == "turn" and "restore" not in (proved.get(bid) or ())):
            continue
        if b.get("batch") and P.lanes(b) > 1 and bid not in paired and P.feature(b, "determinism") == "tolerance":
            tv = tol.get(bid)
            if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not tv <= TOL_KL:
                continue
        cur = bucket_proof_key(m, bid, engine=engine)
        if pk == cur:
            out[bid] = cur
    return out


def _ref_candidates(m, sku, numerics):
    """Target-alone B=1 bucket ids open_ctx can pick on sku at numerics (one per maxctx, largest first). O(buckets)."""
    want, out = P.wanted(numerics, single=True), []
    for cx in sorted({b["maxctx"] for b in m["buckets"] if b["role"] == "target" and b["sku"] == sku}, reverse=True):
        try:
            b = P.single_stream(m, sku=sku, ctx=cx, want=want) or P.select(m, sku=sku, B=2, ctx=cx, want=want)
            bid = P.with_prefill(m, b, sku=sku, ctx=cx, want=want)["id"]
            if bid not in out:
                out.append(bid)
        except P.PackError:
            continue
    return out


def _prepare_carry(pack, weights, drafter, trusted, sku, prior):
    """Verify pack signature, weights and carried buckets' blobs, returning {keys, rec, m, sku, arch} or None. O(blobs + buckets x spec)."""
    if prior is None:
        return None
    from .api import files as api_files
    st = P.stage(pack, trusted=trusted, defer=True)
    try:
        m0 = st.manifest
        wfiles = api_files(weights)
        dfiles = api_files(drafter) if drafter else None
        mv = P.restrict(P.for_variant(m0, P.pick_variant(m0, wfiles), P.pick_variant(m0, dfiles, "drafter") if dfiles else None))
        sk = sku or P.pick_sku(mv, P.device())
        P.need(any(b["sku"] == sk for b in mv["buckets"]), f"sku {sk} is not in this pack")
        arch = next(b["requires"]["arch"] for b in mv["buckets"] if b["sku"] == sk)
        P.check_weights(mv, wfiles, dfiles)
        rec = _prior_arch(prior, arch, __version__, trusted=trusted)
        keys = _carryable(rec, m0, arch, __version__)
        if keys:
            by = {x["id"]: x for x in m0["buckets"]}
            need_bs = []
            for bid in keys:
                b = by[bid]
                specs = [s for s in m0.get("spec", []) if s.get("target") == bid]
                need_bs += [b, *_bucket_companions(m0, b, specs)]
            st.ensure(need_bs)   # fail closed: verify carried buckets' container/store blob hashes before skipping device proofs
        return dict(keys=keys, rec=rec, m=mv, m0=m0, sku=sk, arch=arch) if keys else None
    finally:
        st.close()


def check(pack, weights, drafter=None, trusted=None, n=32, sku=None, draws=DRAWS, cells=False, proofs=None, only=None, save=None, prior=None):
    """{arch, pairs, targets, failures, proved, cells} on this device, each a claim the pack makes proved by running it. Any pack (drafter None: one
    without pairs): its target alone runs on a runtime that serves at least each batch bucket's lanes (max_seqs), and at invariant numerics
    a concurrent seeded batch of a bucket's lanes samples what each sequence alone samples and a prompt continues the same whole and
    chunked; at tolerance numerics each lane of a greedy batch of a bucket's lanes stays within TOL_KL of its sequence alone (tol_lane;
    tol records per bucket the worst lane's mean KL); targets lists the target buckets so checked. Every speculative pair of the device's SKU at each numerics (the one the loader
    picks, then each other spec entry opened by its target bucket and name, since a client's loader may pick any; entries sharing a
    target, e.g. one per draft count, are each proved, a failure naming its entry) runs on a runtime that serves
    exactly its target's lanes (max_seqs), samples at temperature 1 what its target alone samples, seed by seed, and the seeds differ (and
    for a batched pair with lanes > 1, a concurrent multi-sequence sampled batch matches each sequence's target-alone output); at
    greedy (T=0) every pair, one sequence and a batch, matches its target alone bit for bit; a pair that declares state_restore continues
    a restored turn, after another conversation ran on the handle, as a cold one (greedy and each seed), and fails when that turn hit no
    snapshot. At invariant numerics, on every such handle (a target alone, each batch width, each pair) that keeps a prefix cache, a
    request that hits a cached prefix of whole blocks continues as the same request cold, greedy and each seed, at B=1 and at B =
    min(8, lanes) sharing that prefix. A target alone whose runtime applies sampling parameters on the device (gc.h 1.5: min_p, the
    penalties, logit bias, logprobs; allowed ids by its bitmask) samples with them, greedy and seeded in one batch, the tokens the host
    sampler samples from its logits, with logprobs within EDIT_TOL. Each acceptance rule the handle serves per request (backend.accepts, its default first; one where its runtime predates gc ABI
    1.4) is checked on that one handle. Rejection samples from the target's distribution rather than its transcript, so its sampled
    rounds are checked for staying in vocabulary and for live, non-degenerate sampling instead of an exact seeded match, and its sampled tokens 2 and 3 (the first the pair verifies: token 1 is the target's own) over `draws` seeds are
    tested against the target alone's over as many other seeds by a two-sample chi-square (refused below p 0.01; chi2 records N and p per
    pair). The cells below run only with cells (cells records whether they ran; without them the record has no ttft, decode, prefix or
    spec, and every proof above and below still runs). Each target bucket alone with lanes B > 1 has a TTFT cell, a measurement and never a failure: B new prompts admitted together
    (one step) against B single prefills (ttft records per bucket lanes B, serial_ms for the B singles, batch_ms for the step, and gain
    serial_ms / batch_ms: about 1 where the runtime serializes prefill, up to B where it batches). Each of those, and each pair bucket with
    lanes B > 1, also has a decode cell, a measurement and never a failure: the aggregate greedy decode tokens/s of B requests against one
    request's on the same handle (decode records per bucket lanes B, one_tok_s, batch_tok_s and gain batch_tok_s / one_tok_s: about 1
    where the runtime decodes its lanes in a serial loop, up to B where it batches; by: the same at each DECODE_BY class, sampled at
    temperature 0.7 and 1.0 and greedy behind a long prompt cut to what B requests fit in the pool). Each of those whose handle keeps a prefix cache
    also has a shared-prefix cell, a measurement and never a failure: B prompts behind one cached prefix (up to 256 tokens) admitted
    together against the same prompts on a runner without the cache (prefix records per bucket lanes B, cold_ms, hit_ms, gain cold_ms /
    hit_ms, and shared: the fewest cached tokens any of the B hit, 0 where nothing was reused). Each pair handle that serves exact acceptance
    has a spec cell, a measurement: greedy decode tokens/s at each batch size b (powers of two up to lanes, and lanes) with its rounds and
    without them on the same handle (spec records per bucket b, on_tok_s and off_tok_s; its decode cell comes from the same runs), and the
    decode without rounds must equal its target alone's, greedy and each seed (a failure: serving takes that path where the cell says).
    From minor 5 every checked target bucket's declarations are claims too: each invariant_over value has its proof on a handle of
    that bucket (batch: the batch above; chunk: a prefill in 16-token chunks, split before its last token and split at its last block boundary each continues as the target alone's whole one; restore: the
    restored-turn proof, for a target alone through its prefix cache; chained_rounds: the pair's seed check), and a declared max_beam
    above 1, checkpoints block, or checkpoints turn without a restore proof fails (no engine path exercises them); proved lists per
    bucket the values whose proof passed. proofs: this device's passing record of this pack and engine (pack check without cells): only
    the cells run, on the handles it checked (only: of those target buckets, by id; a pair's target is its bucket), the result is that
    record with them, each bucket's cell in place of its own and every other cell it has kept, and save(record) gets that record after
    each handle's cells (a check stopped at its cap keeps every finished cell). prior: a prior passing check record (path or dict) whose
    unchanged buckets (matching bucket_proof_key, engine, arch, no prior failures) carry their proofs without re-running them. O(pairs x
    (seeds x n + draws) + lanes x (n + TTFT_REPS)) steps. An encoder-decoder pack: _check_transcribe."""
    from .registry import _manifest, pack_type
    carry = None if proofs else _prepare_carry(pack, weights, drafter, trusted, sku, prior)
    m_full = carry["m0"] if carry else _manifest(pack)
    with handles(pack, weights, trusted, sku) as model:
        return _check_transcribe(model, n, carry, m_full) if pack_type(pack) == "encoder-decoder" else _check(model, drafter, n, draws, cells, proofs and dict(proofs, m=m_full), only, save, carry, m_full)


@contextmanager
def handles(pack, weights, trusted, sku):
    """model(drafter, numerics, B, bucket, spec, **config): a context of the pack opened as a Model (bucket: the pair of that target, spec:
    the spec entry of that name, None: the loader's pick) with a fresh runner of config. The open (device seconds each) is kept while the next proof asks for the same (drafter,
    numerics, B, bucket), one handle on the device at a time, and is closed
    when a proof leaves a request in flight; the open count is logged on stderr. O(1) per proof."""
    from .api import Model
    held, opens = [], []
    def drop():
        while held:
            held.pop()[1].__exit__(None, None, None)
    @contextmanager
    def model(d, numerics, B=1, bucket=None, spec=None, **cfg):
        if not held or held[0][0] != (d, numerics, B, bucket, spec):
            drop()
            opens.append(("pair" if d else "alone", numerics, B) + ((bucket,) if bucket else ()) + ((spec,) if spec else ()))
            with stage(f"open {opens[-1]}"):
                held.append(((d, numerics, B, bucket, spec), Model(pack, weights, drafter=d, B=B, numerics=numerics, trusted=trusted, sku=sku, cells=False,
                                                                   **({"bucket": bucket} if bucket else {}), **({"spec": spec} if spec else {}))))   # a recorded cell never steers a proof
        mo = held[0][1].with_config(cfg or None)
        try:
            yield mo
        finally:
            if mo.runner.has_work():
                drop()
    try:
        yield model
    finally:
        drop()
        print(f"goethe-engine: pack check opened the pack {len(opens)} times: {opens}", file=sys.stderr, flush=True)


def _check_transcribe(model, n, carry=None, m_full=None):
    """An encoder-decoder pack, at each numerics it opens: a transcription of fixed frames sampled on the device, greedy and at temperature
    1 with each seed, equals the same request sampled by the engine's host sampler over the handle's logits (sampling.py, the contract
    gc.h names). A passing record lists its buckets as sampled, and serve accepts a transcription temperature only on those.
    O(numerics x seeds x n) steps."""
    import numpy as np
    from .sampling import SamplingParams
    targets, failures, arch, bs, carried = [], [], carry["arch"] if carry else None, (), set()
    m_ref = m_full or (carry["m"] if carry else None)
    c_targets = (set(carry["rec"]["targets"]) & set(carry["keys"]) & set(carry["rec"].get("sampled") or ())) if carry else set()
    def run(mo, frames, seed):
        r, out = mo.runner, []
        r.add_request(0, [1, 2], SamplingParams(max_tokens=n, temperature=1.0 if seed else 0.0, seed=seed), frames=frames)
        while r.has_work():
            for o in r.step():
                if o.finish_reason == "error":
                    raise RuntimeError(o.error or "error")
                out += o.token_ids
        return out
    for numerics in ("invariant", "tolerance"):
        if bs and all(P.wanted("tolerance", single=s)(x) == P.wanted("invariant", single=s)(x) for x in bs for s in (False, True)):
            break   # tolerance admits exactly the buckets invariant does
        if carry:
            bs = carry["m"]["buckets"]
            cands = _ref_candidates(carry["m"], carry["sku"], numerics)
            if cands and cands[0] in c_targets:
                if cands[0] not in targets:
                    targets.append(cands[0])
                carried.add(cands[0])
                continue
        try:
            with model(None, numerics) as mo:
                be, bid, bs = mo.backend, mo.backend.bucket["id"], mo.backend.m["buckets"]
                m_ref = m_ref or mo.backend.m
                if bid in targets:
                    continue
                arch = mo.backend.bucket["requires"]["arch"]
                targets.append(bid)
                frames = np.array([[(i * 7 + j * 3) % 11 / 11 for j in range(be.enc_feat)] for i in range(min(8, be.enc_frames))], np.float32)
                ds, be.sampled, be.device_sample = be.device_sample, True, False   # the proof samples; a runner made now draws on the host
                try:
                    host = mo.with_config(None)
                finally:
                    be.device_sample = ds
                dev = mo.with_config(None)
                for s in (None,) + SEEDS:
                    try:
                        if run(dev, frames, s) != run(host, frames, s):
                            failures.append(f"{bid}: a transcription sampled on the device differs from the host sampler's ({f'seed {s}' if s else 'greedy'})")
                            break
                    except RuntimeError as e:
                        failures.append(f"{bid}: a transcription request fails: {e}")
                        break
        except P.PackError:
            continue
    P.need(targets, "this device serves none of the pack's buckets: nothing to check")
    bkeys = {bid: bucket_proof_key(m_ref, bid) for bid in sorted(set(targets))} if m_ref else {}
    return dict(arch=arch, pairs=[], targets=targets, failures=failures, proved={}, engine=__version__,
                bucket_proof_keys=bkeys, carried_buckets=sorted(carried), **({} if failures else {"sampled": targets}))


EDITS = (dict(logit_bias=((5, 3.0),), repetition_penalty=1.3, logprobs=3),   # the device-edits proof's requests (temperature, seed and
          dict(temperature=1.0, seed=7, min_p=0.2, presence_penalty=0.5, frequency_penalty=0.3, logprobs=2),   # top-k/p with them)
          dict(temperature=0.8, seed=3, top_k=10, allowed_token_ids=(3, 5, 7, 9, 11), logit_bias=((7, -2.0),)),
          dict(temperature=1.2, seed=11, top_p=0.9, min_p=0.05, repetition_penalty=0.8, logit_bias=((2, 1.5), (9, -1.0))))
EDIT_TOL = 1e-3   # logprobs on a device (float32 log-softmax) against the host's float64 ones


def _check(model, drafter, n, draws, cells, old=None, only=None, save=None, carry=None, m_full=None):
    pairs, targets, failures, arch, chi2, ttft, decode, prefix, spec, tol = [], [], [], carry["arch"] if carry else None, {}, {}, {}, {}, {}, {}
    done = set()   # (target bucket id, spec entry name) of every pair whose rounds ran
    proof, chunked, by = {}, {}, {}   # bucket id -> {invariant_over value: passed}; -> (prompt, {split: its continuation}); -> bucket
    carried = set()
    m_ref = m_full or (old["m"] if old else carry["m"] if carry else None)
    c_rec = carry["rec"] if carry else None
    c_keys = carry["keys"] if carry else {}
    c_targets = set(c_rec["targets"]) & set(c_keys) if c_rec else set()
    c_pairs = set(c_rec["pairs"]) & set(c_keys) if c_rec else set()
    def adopt(bid, is_pair=False):   # carry a verified bucket verdict from c_rec into targets/pairs, proved and chi2
        carried.add(bid)
        if is_pair:
            if bid not in pairs:
                pairs.append(bid)
            if bid in (c_rec.get("chi2") or {}):
                chi2[bid] = c_rec["chi2"][bid]
        elif bid not in targets:
            targets.append(bid)
        if bid in (c_rec.get("proved") or {}):
            proof[bid] = {x: True for x in c_rec["proved"][bid]}
        if bid in (c_rec.get("tol") or {}):
            tol[bid] = c_rec["tol"][bid]
    def runs(mo, prompt, seeds=SEEDS, accept=None):
        return [batch_run(mo, [(prompt, s)], 1.0 if s else 0.0, accept=accept)[0] for s in seeds]
    def batch_items(vocab, nb):
        m = max(2, min(16, vocab - 2))
        return [([1 + (i * 7 + j) % m for j in range(6 + i)], i + 1) for i in range(nb)]
    def batch_run(mo, items, temperature=1.0, max_tokens=n, accept=None):   # accept: the request's acceptance rule (None: the handle's default)
        r, out = mo.runner, {}
        for i, (p, s) in enumerate(items):
            sp = mo.sampling(max_tokens=max_tokens, temperature=temperature, seed=s)
            r.add_request(i, list(p), sp if accept is None else replace(sp, accept=accept))
        while r.has_work():
            for o in r.step():
                if o.finish_reason == "error":
                    raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
                out.setdefault(o.rid, []).extend(o.token_ids)
        return [out.get(i, []) for i in range(len(items))]
    def paths(mo, seeds, accept=None):   # tokens 2 and 3 of each seeded T=1 continuation, queued a few lane widths at a time (a bounded queue)
        c, seeds = 4 * max(1, mo.backend.max_seqs), list(seeds)
        return [tuple(x[1:3]) for i in range(0, len(seeds), c)
                for x in batch_run(mo, [(list(range(1, 9)), s) for s in seeds[i:i + c]], max_tokens=3, accept=accept)]
    def first_tokens(mo, prompts):   # (wall seconds until each prompt has its first token, all admitted at once; fewest cached tokens)
        r, t, hit = mo.runner, time.perf_counter(), []
        for i, p in enumerate(prompts):
            r.add_request(i, p, mo.sampling(max_tokens=1, temperature=0.0))
        while r.has_work():
            for o in r.step():
                if o.finish_reason == "error":
                    raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
                hit += [o.stats["cached_tokens"]] if o.finished else []
        return time.perf_counter() - t, min(hit)
    def gain(mo, lanes):   # (B x the fastest single prefill, the fastest step of B), TTFT_REPS each; every prompt new to the prefix cache
        v, c, g = mo.backend.vocab_size - 2, iter(range(1 << 30)), mo.backend.geometry
        k = max(2, min(32, mo.runner.cfg.max_num_batched_tokens // lanes, (g.num_blocks // lanes - 1) * g.block_size))   # B fit one step and the pool
        new = lambda: (lambda i: [1 + i % v, 1 + i // v % v] + [1 + (i * 7 + j * 13) % v for j in range(k - 2)])(next(c))
        one = lanes * min(first_tokens(mo, [new()])[0] for _ in range(TTFT_REPS))
        return one, min(first_tokens(mo, [new() for _ in range(lanes)])[0] for _ in range(TTFT_REPS))
    def memory(mo, bid):   # minor 6: the runtime's KV pool is what state_groups price (pack.pool_price), its per-sequence state within theirs (host: at open)
        be, lo = mo.backend, getattr(mo.backend, "layout", None)
        if lo is None or P.semver(be.m["abi"])[1] < 6:
            return
        dev = [P.state_bytes(x, "device") for x in {x["variant"]: x for x in be.loaded}.values()]
        (per, k), tok = P.pool_price(be.loaded), lo.num_blocks * lo.block_size
        if not 0 <= per * tok - lo.kv_bytes < max(k * tok, 1):   # each of k rows may round up under a byte a token; a missing one is >= 1
            failures.append(f"{bid}: the runtime's KV pool is {lo.kv_bytes} bytes, state_groups price its {tok} tokens at {per * tok} "
                            f"with {k} rounded rows (a paged row the runtime does not hold, or one the rows leave out)")
        if lo.state_bytes > sum(d["per_request"] for d in dev):
            failures.append(f"{bid}: the runtime keeps {lo.state_bytes} bytes of state per sequence, state_groups price "
                            f"{sum(d['per_request'] for d in dev)} (a request or ring state the groups leave out)")
    def edits(mo, bid):   # gc.h 1.5: requests with the parameters the handle applies on the device sample as the host sampler does
        be = mo.backend
        if not getattr(be, "device_params", None):
            return
        saved = be.device_params, be.device_bitmask
        be.device_params, be.device_bitmask = frozenset(), False   # a runner made now samples them on the host
        try:
            host = mo.with_config(None)
        finally:
            be.device_params, be.device_bitmask = saved
        def go(m):
            r, out = m.runner, {}
            for i, e in enumerate(EDITS):
                r.add_request(i, list(range(1, 9)), replace(m.sampling(max_tokens=n), **e))
            while r.has_work():
                for o in r.step():
                    if o.finish_reason == "error":
                        raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
                    t, lp = out.setdefault(o.rid, ([], []))
                    t += o.token_ids
                    lp += [(x, [i for i, _ in top], [v for _, v in top]) for x, top in o.logprobs or []]
            return [out.get(i, ([], [])) for i in range(len(EDITS))]
        try:
            for e, (dt, dl), (ht, hl) in zip(EDITS, go(mo.with_config(None)), go(host)):
                close = all(d[1] == h[1] and all(abs(a - b) <= EDIT_TOL for a, b in zip([d[0]] + d[2], [h[0]] + h[2])) for d, h in zip(dl, hl))
                if dt != ht or len(dl) != len(hl) or not close:
                    failures.append(f"{bid}: sampling parameters applied on the device differ from the host sampler's ({e})")
        except RuntimeError as e:
            failures.append(f"{bid}: a request with sampling parameters applied on the device fails: {e}")
    def share(mo, bid, lanes):   # the shared-prefix cell of a handle with a prefix cache: lanes prompts behind one cached prefix in one
        if not cells or not mo.runner.cfg.prefix_cache:   # step, against the same prompts on a fresh runner without the cache, TTFT_REPS each
            return
        v, g, c = mo.backend.vocab_size - 2, mo.backend.geometry, iter(range(1 << 30))
        k = max(2, min(256, mo.backend.caps.max_len // 2, (g.num_blocks // lanes - 1) * g.block_size))
        shared = [1 + (i * 131 + 7) % v for i in range(k)]
        tails = lambda: [shared + (lambda i: [1 + i % v, 1 + i // v % v])(next(c)) for _ in range(lanes)]
        try:
            first_tokens(mo, tails()[:1])   # caches the prefix
            hit = min(first_tokens(mo, tails()) for _ in range(TTFT_REPS))
            cold = min(first_tokens(mo.with_config(dict(prefix_cache=False)), tails())[0] for _ in range(TTFT_REPS))
        except RuntimeError as e:
            failures.append(f"{bid}: a shared-prefix request fails: {e}")
        else:
            prefix[bid] = dict(lanes=lanes, gain=round(cold / hit[0], 3), cold_ms=round(cold * 1e3, 3), hit_ms=round(hit[0] * 1e3, 3), shared=hit[1])
    def hit(mo, bid, lanes):   # at B=1 and B=min(8, lanes), prompts behind one cached prefix continue as they do cold (greedy, each seed)
        v, bs, seeds = mo.backend.vocab_size - 2, mo.backend.geometry.block_size, (None,) + SEEDS
        k = min(64, mo.backend.geometry.num_blocks * bs // 8, (mo.runner.cfg.max_model_len - HIT - 2) // 2) // bs * bs   # whole blocks only
        if not mo.runner.cfg.prefix_cache or not k:   # no block a prompt can share (a snapshot is restored at a turn's end: the turn proof)
            return
        shared = [1 + (i * 131 + 7) % v for i in range(k)]
        for b in dict.fromkeys((1, min(8, lanes))):
            items = [shared + [1 + (i * 7 + 3) % v, 1 + (i * 11 + 5) % v] for i in range(b)]
            run = lambda m, s: batch_run(m, [(p, s) for p in items], 1.0 if s else 0.0, max_tokens=HIT)
            try:
                warm = mo.with_config(None)
                batch_run(warm, [(shared, None)], 0.0, max_tokens=1)   # caches the prefix
                got = [run(warm, s) for s in seeds]
                want = [run(mo.with_config(dict(prefix_cache=False)), s) for s in seeds]
            except RuntimeError as e:
                failures.append(f"{bid}: a request behind a cached prefix fails (B={b}): {e}")
                continue
            if got != want:
                s = seeds[[x == y for x, y in zip(got, want)].index(False)]
                failures.append(f"{bid}: a request that hits a cached prefix continues unlike it cold (B={b}, {f'seed {s}' if s else 'greedy'})")
    def rate(mo, k, temperature=0.0, plen=8, reps=DECODE[1]):   # tokens/s of k requests decoding together once each has its first token,
        v, r, best = mo.backend.vocab_size - 2, mo.runner, 0.0          # the fastest of reps runs; sampled ones seeded per request
        for rep in range(reps):
            for i in range(k):
                r.add_request(i, [1 + (rep * 97 + i * 13 + j * 7) % v for j in range(plen)],
                              mo.sampling(max_tokens=DECODE[0] + 1, temperature=temperature, seed=rep * k + i + 1 if temperature else None))
            first, t, toks = set(), None, 0
            while r.has_work():
                for o in r.step():
                    if o.finish_reason == "error":
                        raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
                    toks += len(o.token_ids) if t else 0
                    first |= {o.rid} if o.token_ids else set()
                t = t or (len(first) == k and time.perf_counter())
            best = max(best, toks / max(time.perf_counter() - t, 1e-9))
        return best
    def cell(mo, bid, lanes):   # the decode cell of a handle that serves lanes > 1
        if not cells:
            return
        try:
            one, both = rate(mo, 1), rate(mo, lanes)
        except RuntimeError as e:
            failures.append(f"{bid}: a decode request fails: {e}")
        else:
            decode[bid] = dict(lanes=lanes, gain=round(both / one, 3), one_tok_s=round(one, 1), batch_tok_s=round(both, 1), by=classes(mo, bid, lanes))
    def classes(mo, bid, lanes):   # the decode cell's DECODE_BY classes beside its greedy short one: [{temperature, ctx, one/batch tok/s, gain}]
        g, out = mo.backend.geometry, []   # room: a prompt that B requests with their tokens and a pair's chained rounds fit in the pool
        room = min(mo.runner.cfg.max_model_len, g.num_blocks // lanes * g.block_size) - DECODE[0] - 2 - 2 * getattr(mo.backend, "spec_width", 0)
        for t, want in DECODE_BY:
            plen = min(want, room)
            if plen < want and plen <= DECODE_BY[0][1]:   # no long prompt fits beside B of them: no long class
                continue
            try:
                one, both = rate(mo, 1, t, plen), rate(mo, lanes, t, plen)   # the fastest of DECODE[1] runs each, as the cell's own
            except (RuntimeError, ValueError) as e:   # a refused request (ValueError) costs its class, never the check
                failures.append(f"{bid}: a decode request fails (temperature {t}, {plen} prompt tokens): {e}")
                continue
            out.append(dict(temperature=t, ctx=plen, gain=round(both / one, 3), one_tok_s=round(one, 1), batch_tok_s=round(both, 1)))
        return out
    def rounds(mo, bid, lanes):   # a pair handle that serves exact acceptance: its decode without rounds, greedy and each seed, compared
        off = mo.with_config(dict(spec_off=frozenset(range(1, lanes + 1))))   # with the target alone's below; with cells its spec cell
        try:   # too: greedy decode tok/s at each batch size b (powers of two up to lanes, and lanes) with its rounds and without them
            if not old and bid not in c_pairs:   # old or carried: its proof passed in the record the cells join
                plain[bid] = runs(off, list(range(1, 9)), (None,) + SEEDS)
            if not cells:
                return
            bs, on = sorted({1 << i for i in range(lanes.bit_length()) if 1 << i < lanes} | {lanes}), mo.with_config(dict(spec_off=frozenset()))
            with stage(f"spec cell {bid}"):
                r = [(rate(on, k), rate(off, k)) for k in bs]
        except RuntimeError as e:
            failures.append(f"{bid}: a decode with or without speculative rounds fails: {e}")
            return
        spec[bid] = dict(b=bs, on_tok_s=[round(x, 1) for x, _ in r], off_tok_s=[round(y, 1) for _, y in r])
        if lanes > 1:   # the decode cell of the pair: its rounds at B = lanes against one
            with stage(f"decode classes {bid}"):
                decode[bid] = dict(lanes=lanes, gain=round(r[-1][0] / r[0][0], 3), one_tok_s=round(r[0][0], 1), batch_tok_s=round(r[-1][0], 1),
                                   by=classes(on, bid, lanes))
    def merged():   # old with this run's cells, each bucket's in place of its own
        got = dict(ttft=ttft, decode=decode, prefix=prefix, spec=spec)
        return dict({k: v for k, v in old.items() if k not in got and k not in ("m", "engine")}, arch=arch, failures=list(dict.fromkeys(old["failures"] + failures)),
                    cells=True, **{k: {**old.get(k, {}), **v} for k, v in got.items() if v or old.get(k)})
    def pair_cells(mo, b, accepts):   # a pair handle's spec (exact acceptance: and its decode without rounds proved), decode and shared-prefix cells
        if only and b["id"] not in only:
            return
        if mo.backend.max_seqs == P.lanes(b):
            if "exact" in accepts:
                rounds(mo, b["id"], P.lanes(b))
            elif P.lanes(b) > 1:
                with stage(f"decode cell {b['id']}"):
                    cell(mo, b["id"], P.lanes(b))
            if P.lanes(b) > 1:
                with stage(f"prefix cell {b['id']}"):
                    share(mo, b["id"], P.lanes(b))
        if old and save:
            save(merged())
    def alone_cells(mo, t):   # a target alone's TTFT, decode and shared-prefix cells (task: batched pairs get no TTFT cell yet, no mock runtime serves one)
        if not cells or not mo.backend.max_seqs >= P.lanes(t) > 1 or only and t["id"] not in only:
            return
        with stage(f"cells {t['id']}"):
            try:
                one, both = gain(mo, P.lanes(t))
            except RuntimeError as e:
                failures.append(f"{t['id']}: a TTFT request fails: {e}")
            else:
                ttft[t["id"]] = dict(lanes=P.lanes(t), gain=round(one / both, 3), serial_ms=round(one * 1e3, 3), batch_ms=round(both * 1e3, 3))
            cell(mo, t["id"], P.lanes(t))
            share(mo, t["id"], P.lanes(t))
        if old and save:
            save(merged())
    def prompt(mo, k):   # k varied ids inside the vocabulary and the handle's room for n more tokens
        return [1 + (i * 131 + 7) % (mo.backend.vocab_size - 2) for i in range(min(k, (mo.backend.caps.max_len - 2 * n) // 2))]
    def chunk_prompt(mo):   # 600 tokens, or past the longest ring so its split at rows + 1 wraps. O(buckets x groups)
        return prompt(mo, max([600] + [g["rows"] + 2 for b in mo.backend.m["buckets"] for g in P.state_groups(b) if g["addressing"] == "ring"]))
    def turn(mo):   # turn 1 runs on past its snapshot, another conversation runs on the slot, then turn 2 (turn 1 + 16 tokens) restores turn 1
        t1, r = prompt(mo, 512), mo.runner
        t2, other = t1 + t1[:16], [1 + (x * 5 + 3) % (mo.backend.vocab_size - 2) for x in t1]
        try:
            mo.generate([t1], 2 * n, temperature=0.0)
            mo.generate([other], 2 * n, temperature=0.0)
            h = r.m["prefix_hit_tokens"]
            got = runs(mo, t2, (None,))
            if r.m["prefix_hit_tokens"] == h:
                raise RuntimeError("turn 2 restored no snapshot after another conversation")
            return t2, got + runs(mo, t2, SEEDS)
        except RuntimeError as e:
            return t2, e
    def chunk(mo, bid, long):   # long prefilled in 16-token chunks, split before its last token and at its last block boundary on this
        if bid in chunked:      # handle, and per state row: inside a compressed row, across a ring; each compared with the target alone's whole one below
            return
        n, bs, outs, ks = len(long), mo.backend.geometry.block_size, {}, set()
        rows = [(f"in chunks of {g['ratio'] + 1}, inside a row of state group {g['name']}", g["ratio"] + 1) for g in P.state_groups(by[bid])
                if g.get("ratio", 1) > 1] + [(f"in chunks of {min(g['rows'] + 1, n - 1)}, across the ring of state group {g['name']}", min(g["rows"] + 1, n - 1))
                                             for g in P.state_groups(by[bid]) if g["addressing"] == "ring"]   # task: a ring past the handle's room is split, not wrapped
        for split, k in (("in 16-token chunks", 16), ("split before its last token", n - 1), ("split at its last block boundary", (n - 1) // bs * bs), *rows):
            if not 0 < k < n or k in ks and "state group" not in split:   # a budget of k prefills chunks of k, k, ...; a row's split runs by name
                continue
            ks.add(k)
            try:
                outs[split] = runs(mo.with_config(dict(prefix_cache=False, max_num_batched_tokens=k)), long, (None, 1))
            except RuntimeError as e:
                outs[split] = e
        chunked[bid] = tuple(long), outs
    def ckpt(mo, bid):   # a target alone that declares checkpoints restores its turns through its prefix cache (a fresh runner)
        fresh = mo.with_config(None)
        if (by[bid].get("spec_caps") or {}).get("checkpoints") in P.CHECKPOINTS[1:] and fresh.runner.cfg.prefix_cache:
            return turn(fresh)
    def cold(bid, d, B, warm, pair=None, sn=None):   # the restored turn continues as a cold run: a fresh runner without the prefix cache on the same handle
        with model(d, "invariant", B=B, bucket=pair, spec=sn, prefix_cache=False) as c:
            ok = not isinstance(warm[1], Exception) and warm[1] == runs(c, warm[0], (None,) + SEEDS)
        proof.setdefault(bid, {})["restore"] = ok
        if not ok:
            failures.append(f"{bid}: a turn restored from its snapshot continues unlike a cold one (state_restore)"
                            + (f": {warm[1]}" if isinstance(warm[1], Exception) else ""))
    if old:   # the buckets the record checked, from the manifest (a target-only pack opens no pair handle to name them)
        by.update((x["id"], x) for x in old["m"]["buckets"])
    elif carry:
        by.update((x["id"], x) for x in carry["m"]["buckets"])
    for numerics in ("invariant", "tolerance"):
        if numerics == "tolerance" and by and all(P.wanted("tolerance", single=s)(x) == P.wanted("invariant", single=s)(x) for x in by.values() for s in (False, True)):
            break   # tolerance admits exactly the buckets invariant does: its handles would repeat the invariant pass
        spec_runs, ref, ref_batch, ref_id, ref_batch0, ref0, plain = [], None, {}, None, {}, None, {}
        # the loader's pick, then every other spec entry of its SKU at these numerics, each opened by its target and name (a client's
        # loader may pick any; entries sharing a target, e.g. one per draft count, are each proved)
        if carry and not old and drafter:
            bs = list(dict.fromkeys((t["id"], nm) for s in (True, False)
                                    for t, _, _, nm in P.spec_pairs(carry["m"], sku=carry["sku"], want=P.wanted(numerics, single=s))
                                    if (t["id"], nm) not in done))
        else:
            bs = [(None, None)] if drafter else []
        bi = 0
        while bi < len(bs):
            pair, sn = bs[bi]
            bi += 1
            if old and pair is not None and (only and pair not in only or any(x[0] == pair for x in done)):
                continue   # its target's cells ran (once per target bucket) or are not asked: no open
            if carry and not old and pair in c_pairs and not cells:
                done.add((pair, sn))
                adopt(pair, is_pair=True)
                continue
            try:
                with model(drafter, numerics, bucket=pair, spec=sn) as mo:
                    if not mo.backend.spec:
                        break
                    b, name = mo.backend.bucket, getattr(mo.backend, "spec_name", None)
                    m_ref = m_ref or mo.backend.m
                    arch = b["requires"]["arch"]
                    by.update((x["id"], x) for x in mo.backend.m["buckets"])
                    if pair is None:
                        bs += list(dict.fromkeys((t["id"], nm) for s in (True, False) for t, _, _, nm in P.spec_pairs(mo.backend.m, sku=b["sku"], want=P.wanted(numerics, single=s))
                                                 if (t["id"], nm) != (b["id"], name) and (t["id"], nm) not in done))
                    if (b["id"], name) in done:
                        continue
                    seen = b["id"] in pairs or any(r[0] == b["id"] for r in spec_runs)   # its handle's own proofs ran under another entry
                    done.add((b["id"], name))
                    # every acceptance rule a request may pick on this handle (its default first) is proved on this one handle
                    accepts = getattr(mo.backend, "accepts", None) or ((b.get("spec_caps") or {}).get("default_accept") or "exact",)
                    if old:   # its cells once per target bucket, as the proofs ran
                        if b["id"] in old["pairs"] and not any(x[0] == b["id"] and x != (b["id"], name) for x in done):
                            pair_cells(mo, b, accepts)
                        continue
                    if carry and b["id"] in c_pairs:   # cells=True with prior: carry proofs, measure cells once per target bucket
                        adopt(b["id"], is_pair=True)
                        if not any(x[0] == b["id"] and x != (b["id"], name) for x in done):
                            pair_cells(mo, b, accepts)
                        continue
                    memory(mo, b["id"])
                    nb, bitems = min(P.lanes(b), 4), None
                    if mo.backend.max_seqs != P.lanes(b):   # the engine schedules max_seqs sequences: exactly the lanes the manifest claims
                        failures.append(f"{b['id']}: the manifest's lanes is {P.lanes(b)}, the runtime serves max_seqs={mo.backend.max_seqs}")
                    elif nb > 1:
                        bitems = batch_items(mo.backend.vocab_size, nb)
                    # a greedy (T=0) round keeps the target's argmax under either acceptance, so one sequence and a batch match the
                    # target alone bit for bit at T=0 too; rejection's T=1 rounds sample a distribution, not a transcript, so they are
                    # checked below for validity, live sampling and the distribution test, never for an exact match
                    got0, bgot0 = None, None
                    try:
                        got0 = mo.generate([list(range(1, 9))], n, temperature=0.0, seed=None)[0]
                    except RuntimeError as e:
                        got0 = e
                    if bitems is not None:
                        try:
                            bgot0 = batch_run(mo, [(p, None) for p, _ in bitems], temperature=0.0)
                        except RuntimeError as e:
                            bgot0 = e
                    for accept in accepts:
                        ask = accept if len(accepts) > 1 else None   # one rule: the handle's own, asked by no request field
                        try:
                            got = runs(mo, list(range(1, 9)), accept=ask)
                        except RuntimeError as e:
                            got = e
                        bgot, dist = None, None
                        if bitems is not None:
                            try:
                                bgot = batch_run(mo, bitems, accept=ask)
                            except RuntimeError as e:
                                bgot = e
                        if accept == "rejection":
                            try:
                                dist = paths(mo, range(1, draws + 1), ask)
                            except RuntimeError as e:
                                dist = e
                        spec_runs.append((b["id"], got, bitems, bgot, accept, got0, bgot0, mo.backend.vocab_size, dist, name))
                    if seen:
                        continue
                    if numerics == "invariant" and "chunk" in b.get("invariant_over", ()):
                        chunk(mo, b["id"], chunk_prompt(mo))
                    pair_cells(mo, b, accepts)
                    if numerics == "invariant":
                        hit(mo, b["id"], P.lanes(b))
                    # exact only where prefill is chunk invariant
                    restored = turn(mo) if numerics == "invariant" and mo.backend.caps.state_restore else None
                if restored:
                    cold(b["id"], drafter, 1, restored, pair, sn)
            except P.PackError:
                if pair is None:
                    break                    # the pack serves nothing at these numerics on this device; a forced pair that does not open stays unchecked
        if old:   # each batch width of the target alone the record checked, one handle at a time
            want, paired = P.wanted(numerics, single=False), {s["target"] for s in old["m"].get("spec", [])}
            for w in sorted({by[t]["ncol"] for t in old["targets"] if t in by and t not in paired and by[t].get("batch") and want(by[t]) and (not only or t in only)}):
                try:
                    with model(None, numerics, B=w) as mo:
                        if mo.backend.ladder[-1]["id"] in old["targets"]:
                            alone_cells(mo, mo.backend.ladder[-1])
                except P.PackError:
                    continue
            continue
        wide, skip_ref = [], False
        if carry and not old:
            want_w, paired_w = P.wanted(numerics, single=False), {s["target"] for s in carry["m"].get("spec", [])}
            wide_all = [x for x in carry["m"]["buckets"] if x["role"] == "target" and x.get("batch") and x["sku"] == carry["sku"] and x["id"] not in paired_w and want_w(x)]
            wide_need_proof = [x for x in wide_all if x["id"] not in targets and x["id"] not in c_targets]
            ref_cands = _ref_candidates(carry["m"], carry["sku"], numerics)
            need_ref = bool(spec_runs or plain) or (numerics in ("invariant", "tolerance") and bool(wide_need_proof))
            if ref_cands and ref_cands[0] in c_targets and not need_ref:
                skip_ref, wide, ref_id = True, wide_all, ref_cands[0]
                if not cells or ref_id not in {x["id"] for x in wide_all}:
                    adopt(ref_id)
        if not skip_ref:
            try:
                with model(None, numerics) as mo:
                    b, m = mo.backend.bucket, mo.backend.m
                    m_ref = m_ref or m
                    arch, ref_id = arch or b["requires"]["arch"], b["id"]
                    by.update((x["id"], x) for x in m["buckets"])
                    ref_carried = bool(carry and not old and ref_id in c_targets)
                    want, paired = P.wanted(numerics, single=False), {s["target"] for s in m.get("spec", [])}
                    wide = [x for x in m["buckets"] if x["role"] == "target" and x.get("batch") and x["sku"] == b["sku"] and x["id"] not in paired and want(x)]
                    wide_run = [x for x in wide if x["id"] not in targets and (not (carry and not old) or x["id"] not in c_targets)]
                    ref = runs(mo, list(range(1, 9))) if (not ref_carried or spec_runs or plain) else []
                    if not ref_carried:
                        edits(mo, ref_id)
                        memory(mo, ref_id)
                    # each sequence of every batch below alone (item i of batch_items is the same for every width)
                    base_items = batch_items(mo.backend.vocab_size, max([P.lanes(x) for x in wide_run], default=0))
                    tol_ref = {tuple(p): tol_scored(mo, [p])[0] for p, _ in base_items} if numerics == "tolerance" else {}
                    base = base_items if numerics == "invariant" else []
                    for p_i, s_i in base + [it for r in spec_runs for it in r[2] or []]:
                        if (tuple(p_i), s_i) not in ref_batch:
                            ref_batch[(tuple(p_i), s_i)] = mo.generate([p_i], n, temperature=1.0, seed=s_i)[0]
                    ref0 = mo.generate([list(range(1, 9))], n, temperature=0.0, seed=None)[0] if (spec_runs or plain) else None
                    need_d = any(accept == "rejection" for _, _, _, _, accept, *_ in spec_runs)
                    ref_dist = paths(mo, range(draws + 1, 2 * draws + 1)) if need_d else None
                    for _, _, bitems, *_ in spec_runs:
                        for p_i, _ in bitems or []:
                            if tuple(p_i) not in ref_batch0:
                                ref_batch0[tuple(p_i)] = mo.generate([p_i], n, temperature=0.0, seed=None)[0]
                    warm = None
                    if numerics == "invariant":   # the target alone's whole prefill of every prompt a handle prefills in chunks
                        need_long = any("chunk" in t.get("invariant_over", ()) for t in wide_run)
                        long = chunk_prompt(mo) if (not ref_carried or need_long) else None
                        if not ref_carried:
                            chunk(mo, ref_id, long)
                        wkeys = {x for x, _ in chunked.values()} | ({tuple(long)} if need_long and long is not None else set())
                        if wkeys:
                            whole = mo.with_config(dict(prefix_cache=False, max_num_batched_tokens=4096))
                            wref = {x: runs(whole, list(x), (None, 1)) for x in wkeys}
                        else:
                            wref = {}
                        if not ref_carried:
                            warm = ckpt(mo, ref_id)
                            hit(mo, ref_id, 1)
                if warm:
                    cold(ref_id, None, 1, warm)
            except P.PackError:
                ref = None
        for w in sorted({x["ncol"] for x in wide if x["id"] not in targets}):   # each batch width of the target alone, one handle at a time
            wb = [x for x in wide if x["ncol"] == w and x["id"] not in targets]
            if carry and not old and wb and all(x["id"] in c_targets for x in wb) and not cells:
                for x in wb:
                    adopt(x["id"])
                continue
            warm = None
            try:
                with model(None, numerics, B=w) as mo:
                    t = mo.backend.ladder[-1]   # the widest bucket the handle opened (a narrower one when the device fits no wider)
                    m_ref = m_ref or mo.backend.m
                    by.update((x["id"], x) for x in mo.backend.m["buckets"])
                    if t["id"] in targets:
                        continue
                    if carry and not old and t["id"] in c_targets:
                        adopt(t["id"])
                        alone_cells(mo, t)
                        continue
                    targets.append(t["id"])
                    memory(mo, t["id"])
                    if mo.backend.max_seqs < P.lanes(t):
                        failures.append(f"{t['id']}: the manifest's lanes is {P.lanes(t)}, the runtime serves max_seqs={mo.backend.max_seqs}")
                    elif numerics == "invariant" and P.lanes(t) > 1:
                        items = batch_items(mo.backend.vocab_size, P.lanes(t))
                        try:
                            got = batch_run(mo, items)
                        except RuntimeError as e:
                            got = e
                        alone = [ref_batch[(tuple(p_i), s_i)] for p_i, s_i in items]
                        proof.setdefault(t["id"], {})["batch"] = got == alone
                        if isinstance(got, Exception):
                            failures.append(f"{t['id']}: a batch of {len(items)} sampled requests fails: {got}")
                        elif got != alone:
                            i = [g == r for g, r in zip(got, alone)].index(False)
                            failures.append(f"{t['id']}: a sequence sampled in a batch of {len(items)} differs from it alone (item {i}, seed {items[i][1]}): not batch invariant")
                    elif numerics == "tolerance" and P.lanes(t) > 1 and ref is not None:   # each lane's tokens and distributions as it alone's
                        items = [p for p, _ in batch_items(mo.backend.vocab_size, P.lanes(t))]
                        try:
                            kl = [tol_lane(tol_ref[tuple(p)], g) for p, g in zip(items, tol_scored(mo, items))]
                        except RuntimeError as e:
                            failures.append(f"{t['id']}: a batch of {len(items)} greedy requests fails: {e}")
                        else:
                            i = max(range(len(kl)), key=kl.__getitem__)
                            tol[t["id"]] = kl[i]
                            if not kl[i] <= TOL_KL:
                                failures.append(f"{t['id']}: in a batch of {len(items)}, lane {i}'s next-token distributions are {kl[i]:.3g} nats "
                                                f"from it alone (mean KL, at most {TOL_KL}): a lane computes on state that is not its own")
                    alone_cells(mo, t)
                    if numerics == "invariant" and ref is not None:
                        if "chunk" in t.get("invariant_over", ()):
                            chunk(mo, t["id"], long)
                        warm = ckpt(mo, t["id"])
                        hit(mo, t["id"], P.lanes(t))
                if warm:
                    cold(t["id"], None, w, warm)
            except P.PackError:
                continue                         # a width this device cannot open is not served here
        if ref is not None and ref_id not in targets:
            if carry and not old and ref_id in c_targets:
                adopt(ref_id)
            else:
                targets.append(ref_id)
        if numerics == "invariant" and ref is not None:
            for bid, (x, outs) in chunked.items():   # the target alone, and every handle whose bucket declares chunk (minor 5)
                bad = [split for split, got in outs.items() if got != wref[x]]
                proof.setdefault(bid, {})["chunk"] = not bad
                failures += [f"{bid}: a prompt continues differently whole and {split} (invariant numerics)" for split in bad]
        if ref is None:
            continue
        for t, got in plain.items():   # the spec cell's path without rounds samples what the target alone samples
            if got != [ref0] + ref:
                failures.append(f"{t}: a decode without speculative rounds differs from its target alone's")
        greedy = set()
        for t, got, bitems, bgot, accept, got0, bgot0, vocab_size, dist, name in spec_runs:
            bref0 = None if bgot0 is None else [ref_batch0[tuple(p_i)] for p_i, _ in bitems]
            lb = f"{t} ({name})" if any(r[0] == t and r[-1] != name for r in spec_runs) else t   # a target with several entries: each named
            if (t, name) not in greedy:   # the greedy runs, once per entry, are checked with its first acceptance rule
                greedy.add((t, name))
                pairs += [t] * (t not in pairs)
                if isinstance(got0, Exception):
                    failures.append(f"{lb}: a greedy (T=0) request fails: {got0}")
                elif got0 != ref0:
                    failures.append(f"{lb}: greedy (T=0) output differs from its target alone's")
                if isinstance(bgot0, Exception):
                    failures.append(f"{lb}: a batched greedy (T=0) request fails: {bgot0}")
                elif bgot0 != bref0:
                    failures.append(f"{lb}: batched greedy (T=0) differs from target alone (B={len(bitems)}, item {[g == r for g, r in zip(bgot0, bref0)].index(False)})")
            if accept == "rejection":
                # probabilistic acceptance samples from the target's own distribution, not its transcript: T=1 rounds are checked only
                # for staying in vocabulary, for sampling being live (distinct seeds differ) and for not collapsing where the target
                # alone does not, never for matching a seeded transcript bit for bit
                if isinstance(got, Exception):
                    failures.append(f"{lb}: a sampled request fails: {got}")
                else:
                    bad = next((tid for seq in got for tid in seq if not (0 <= tid < vocab_size)), None)
                    if bad is not None:
                        failures.append(f"{lb}: sampled output has out-of-vocab token id {bad}")
                    elif len({tuple(x) for x in got}) < len(SEEDS):
                        failures.append(f"{lb}: seeds {SEEDS} give the same tokens: the round ignores sampling")
                    else:
                        collapsed = [i for i, x in enumerate(got) if len(x) >= 16 and len(set(x)) == 1 and len(set(ref[i])) > 1]
                        if collapsed:
                            failures.append(f"{lb}: sampled output collapses to a single repeated token (seed {SEEDS[collapsed[0]]}) "
                                            "while target alone does not")
                # the property that makes rejection sampling correct: its tokens are distributed as the target alone's
                if isinstance(dist, Exception):
                    failures.append(f"{lb}: a sampled draw for the distribution test fails: {dist}")
                else:
                    p = chi2_two_sample(dist, ref_dist)
                    chi2[t] = dict(n=len(dist), p=p)
                    if p < 0.01:
                        failures.append(f"{lb}: sampled tokens 2-3 are not distributed as its target alone's (chi-square p={p:.3g}, "
                                        f"N={len(dist)} per side): the rejection sampler changes the output distribution")
                if bitems is not None:
                    if isinstance(bgot, Exception):
                        failures.append(f"{lb}: a batched sampled request (B={len(bitems)}) fails: {bgot}")
                    else:
                        bad = next((tid for seq in bgot for tid in seq if not (0 <= tid < vocab_size)), None)
                        if bad is not None:
                            failures.append(f"{lb}: batched sampled output has out-of-vocab token id {bad} (B={len(bitems)})")
                continue
            if isinstance(got, Exception):
                failures.append(f"{lb}: a sampled request fails: {got}")
            elif len({tuple(x) for x in got}) < len(SEEDS):
                failures.append(f"{lb}: seeds {SEEDS} give the same tokens: the round ignores sampling")
            elif got != ref:
                failures.append(f"{lb}: a seeded sample differs from its target alone's (seed {SEEDS[[g == r for g, r in zip(got, ref)].index(False)]})")
            if numerics == "invariant" and (by[t].get("spec_caps") or {}).get("round_step") is True:   # its sampled rounds chain on the device
                proof.setdefault(t, {})["chained_rounds"] = proof.get(t, {}).get("chained_rounds", True) and got == ref   # every entry of t
            if bitems is not None:
                bref = [ref_batch[(tuple(p_i), s_i)] for p_i, s_i in bitems]
                proof.setdefault(t, {})["batch"] = proof.get(t, {}).get("batch", True) and bgot == bref and bgot0 == bref0
                if isinstance(bgot, Exception):
                    failures.append(f"{lb}: a batched sampled request (B={len(bitems)}) fails: {bgot}")
                elif bgot != bref:
                    bad_i = [g == r for g, r in zip(bgot, bref)].index(False)
                    failures.append(f"{t}: batched sample differs from target alone (B={len(bitems)}, item {bad_i}, seed {bitems[bad_i][1]})")
    if old:
        return merged()
    for bid in dict.fromkeys(targets + pairs):   # every declared capability of a checked bucket has a proof that ran here
        if bid in carried:
            continue
        b, got = by[bid], proof.get(bid, {})
        sc = b.get("spec_caps") or {}
        ck = sc.get("checkpoints", "none")
        miss = [f"invariant_over {x}" for x in b.get("invariant_over", ()) if x in P.INVARIANT_OVER and x not in got]
        if sc.get("max_beam", 1) > 1:        # no engine path searches beams
            miss.append(f"spec_caps.max_beam {sc['max_beam']}")
        if ck == "block" or ck == "turn" and "restore" not in got:   # the engine saves state at a turn's end only
            miss.append(f"spec_caps.checkpoints {ck}")
        if "chunk" in b.get("invariant_over", ()) and "state_groups" in b:   # minor 6: each row's chunk split ran (restore: checkpoints above)
            ran = chunked.get(bid, ((), {}))[1]
            miss += [f"state group {g['name']}" for g in b["state_groups"] if g["addressing"] != "global"
                     and not any(x.endswith(f"state group {g['name']}") for x in ran) and (g.get("ratio", 1) > 1 or g["addressing"] == "ring")]
        if miss:
            failures.append(f"{bid}: declares {', '.join(miss)}, which no pack check proof ran for on this device")
    P.need(targets, "this device serves none of the pack's target buckets: nothing to check")
    P.need(pairs or drafter is None, "this device serves none of the pack's speculative pairs: nothing to check")
    bkeys = {bid: bucket_proof_key(m_ref, bid) for bid in sorted(set(targets) | set(pairs)) if bid in by} if m_ref else {}
    return dict(arch=arch, pairs=pairs, targets=targets, failures=list(dict.fromkeys(failures)), proved={k: sorted(x for x, ok in v.items() if ok) for k, v in sorted(proof.items())}, cells=cells,
                engine=__version__, bucket_proof_keys=bkeys, carried_buckets=sorted(carried),
                **({"chi2": chi2} if chi2 else {}), **({"ttft": ttft} if ttft else {}), **({"decode": decode} if decode else {}),
                **({"prefix": prefix} if prefix else {}), **({"spec": spec} if spec else {}), **({"tol": tol} if tol else {}))


def build(spec_path, out, key=None, cuda=None, store=None):
    """Build the pack of the spec at spec_path into out (signed with key when given); returns the manifest bytes."""
    spec = json.load(open(spec_path))
    m, blobs = manifest(spec, os.path.dirname(os.path.abspath(spec_path)), cuda)
    raw = P.write(out, m, blobs, store=store)
    if key:
        P.sign_pack(out, key)
    return raw
