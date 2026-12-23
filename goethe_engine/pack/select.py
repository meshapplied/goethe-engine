"""Bucket selection: the device, the SKU, the bucket ladder and the speculative pairs a request runs on, the variant of the weights."""
import os, re, stat, subprocess

from ..core import numerics as NK
from ..core.spec import POLICIES
from . import structure
from . import fit as PF
from . import manifest as PM


def arch_runs(arch, cc):
    """Why code of target arch cannot run on compute capability cc ("" if it can), by the CUDA compatibility rules (CUDA C
    Programming Guide, Compute Capabilities: binary compatibility, architecture- and family-specific features): sm_XYa SASS only
    on cc X.Y; sm_XYf and sm_XY SASS on cc X.Z, Z >= Y; compute_XY PTX (driver JIT) on any cc >= X.Y."""
    g = re.fullmatch(r"(sm|compute)_(\d+)(\d)([af]?)", arch or "")
    if not g:
        return f"bucket arch {arch!r} is not sm_XY[a|f] or compute_XY"
    want, have = (int(g[2]), int(g[3])), tuple(int(x) for x in cc.split("."))
    if g[1] == "compute":
        return "" if have >= want else f"PTX {arch} needs cc >= {want[0]}.{want[1]}"
    if g[4] == "a":
        return "" if have == want else f"{arch} SASS runs only on cc {want[0]}.{want[1]} (arch-specific targets are not forward compatible)"
    return "" if have[0] == want[0] and have[1] >= want[1] else f"{arch} SASS runs only on cc {want[0]}.Z with Z >= {want[1]}"


def arch_distance(arch, cc):
    """How far code for arch (one arch_runs accepts on cc) is from the device: 0 native SASS, the minor-version gap for older SASS of
    the family, 100 + the gap for PTX (driver JIT); 0 for a target that is not cuda's. O(1)."""
    g = re.fullmatch(r"(sm|compute)_(\d+)(\d)([af]?)", arch or "")
    if not g or not re.fullmatch(r"\d+\.\d+", cc or ""):
        return 0
    have = tuple(int(x) for x in cc.split("."))
    gap = (have[0] - int(g[2])) * 10 + have[1] - int(g[3])
    return gap if g[1] == "sm" else 100 + gap


def cuda_arch_ok(dev, req, m):
    """Why a cuda device cannot run a bucket that requires req in manifest m ("" if it can): the bucket's arch on the device's compute
    capability (arch_runs), the driver's CUDA version against the one the libraries were built with."""
    why = arch_runs(req["arch"], dev["cc"])
    if why:
        return f"device cc {dev['cc']}: {why}"
    if not (dev.get("cuda") and ver(dev["cuda"]) >= ver(m["cuda"])):
        return f"driver CUDA {dev.get('cuda')} < the libraries' CUDA {m['cuda']}"
    return ""


def fits(dev, req, m):
    """Why device dev cannot run a bucket that requires req ("" if it can): the platform's arch rule, then the plan's structure: its
    persistent grid of req.sms CTAs must be co-resident (device SMs >= req.sms) and its shared memory per block must fit."""
    why = dev["arch_ok"](dev, req, m)
    if why:
        return why
    if req["sms"] > dev["sms"]:
        return f"the plan's grid needs {req['sms']} SMs co-resident, the device has {dev['sms']}"
    if dev.get("smem_block") is not None and req.get("smem_block", 0) > dev["smem_block"]:
        return f"the plan needs {req['smem_block']} B shared memory per block, the device allows {dev['smem_block']}"
    return ""


def pick_sku(m, dev, sku=None):
    """The SKU (variant) of the pack to run on dev: among the SKUs whose requires fit dev (fits), the exact (name, SMs) one, else the
    nearest arch (arch_distance: native SASS, then older SASS of the family, then PTX), then the least dev["price"](sku, dev) (the pack's
    gc_probe / gc_price cost model, lib_price; an unpriced SKU ranks after the priced), then the most SMs and smem (fewest idle). No fit:
    refused with every SKU's reason and what to do instead."""
    req = {}
    for b in m["buckets"]:
        req.setdefault(b["sku"], b["requires"])
    why = {s: fits(dev, r, m) for s, r in req.items()}
    if sku is not None:
        PM.need(sku in req, f"--sku {sku} is not in this pack ({sorted(req)})")
        PM.need(not why[sku], f"--sku {sku} does not run on device {dev['name']}: {why[sku]}")
        return sku
    ok = [s for s in req if not why[s]]
    arch = "sm_" + dev.get("cc", "?").replace(".", "")
    PM.need(ok, f"device {dev['name']} cc {dev.get('cc')} ({dev['sms']} SMs, smem per block {dev.get('smem_block')}) runs no variant "
         f"of this pack: " + "; ".join(f"{s} ({req[s]['arch']}, {req[s]['sms']} SMs): {why[s]}" for s in sorted(req)) +
         f". Fallback: serve this model with llama.cpp; or have a variant built for {arch} and pass it with --overlay")
    exact = sorted(s for s in ok if req[s]["name"] == dev["name"] and req[s]["sms"] == dev["sms"])
    if exact:
        return exact[0]
    price = dev.get("price")
    us = {s: price(s, dev) if price else None for s in ok}
    near = {s: arch_distance(req[s]["arch"], dev.get("cc")) for s in ok}
    return min(ok, key=lambda s: (near[s], us[s] is None, us[s] or 0, -req[s]["sms"], -req[s].get("smem_block", 0), s))


def device(idx=None):
    """The visible cuda GPU: {platform, name, cc, sms, smem_block (opt-in shared memory per block), uuid, cuda (driver's CUDA version),
    arch_ok} from nvidia-smi and the driver API (the cuda platform plugin's device query, registry.PLATFORMS)."""
    import ctypes as C
    vis = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    # nvidia-smi ignores CUDA_VISIBLE_DEVICES: it is asked for the visible device's own index or UUID
    i = vis[idx or 0] if vis else idx if idx is not None else os.environ.get("GC_GPU", "0")
    q = subprocess.run(["nvidia-smi", f"--id={i}", "--query-gpu=name,compute_cap,uuid", "--format=csv,noheader"],
                       capture_output=True, text=True, check=True).stdout.strip().split(", ")
    PM.need(len(q) == 3, f"nvidia-smi: no device {i} (answered {', '.join(q)!r})")
    hdr = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cv = re.search(r"CUDA Version:\s*([\d.]+)", hdr)
    cu, d, v = C.CDLL("libcuda.so.1"), C.c_int(), C.c_int()
    PM.need(cu.cuInit(0) == 0 and cu.cuDeviceGet(C.byref(d), (idx or 0) if vis else int(i)) == 0,
         f"driver API: no CUDA device {i}")
    attr = lambda a: v.value if cu.cuDeviceGetAttribute(C.byref(v), a, d) == 0 else None   # CUdevice_attribute values (cuda.h)
    return dict(platform="cuda", name=q[0], cc=q[1], uuid=q[2], sms=attr(16), smem_block=attr(97), cuda=cv[1] if cv else None,
                arch_ok=cuda_arch_ok)


def ver(s):
    return tuple(int(x) for x in s.split("."))


def select(m, *, sku=None, dev=None, contract=None, B=1, ctx=None, role="target", verify=False, want=None, kind=None):
    """The bucket for (sku or device, contract, B columns, ctx positions, role): the smallest ncol >= B, then the
    smallest maxctx >= ctx, among nominal (non-variant) buckets. Fail-closed on any device mismatch: dev is a platform plugin's
    device record (name, sms, smem_block, arch_ok(dev, requires, m) -> reason, optional price); its SKU is pick_sku's. kind "encode": only encode buckets; otherwise never one (an
    encode graph serves no decode, prefill or verify)."""
    if dev is not None:
        PM.need(callable(dev.get("arch_ok")), f"device record {dev.get('name')!r} has no arch_ok: not a platform plugin's device (refused)")
        sku = pick_sku(m, dev, sku)
    PM.need(sku is not None, "no SKU: pass a device or a SKU")
    ok = want or (lambda b: contract is not None or b.get("determinism") != "tolerance")   # tolerance buckets only when asked for
    # opaque labels: kv=auto: f16 over fp8 or fp4 when both exist; then the contract whose satisfying bucket has the least priced step
    # (step_us; unpriced last), else the pack's listed order
    pre_kv = getattr(ok, "prefer_kv", None)
    us = lambda x: min((b.get("step_us", float("inf")) for b in m["buckets"] if b["contract"] == x and b["sku"] == sku and b["role"] == role
                        and ok(b) and not b.get("variant_of") and b["ncol"] >= B), default=float("inf"))
    order = sorted(m["contracts"], key=lambda x: (not any(b["contract"] == x and ok(b) and pre_kv and b.get("kv") == pre_kv for b in m["buckets"]), us(x)))
    c = contract or next((x for x in order if any(b["contract"] == x and ok(b) for b in m["buckets"])), None) \
        or next((x for x in m["contracts"] if any(b["contract"] == x and ok(b) for b in m["buckets"])), None)
    skip = {b["id"]: usable(m, b) for b in m["buckets"] if usable(m, b)}
    cand = [b for b in m["buckets"] if b["sku"] == sku and b["contract"] == c and b["role"] == role
            and b["id"] not in skip and ok(b)
            and not b.get("variant_of") and b["ncol"] >= B and (ctx is None or b["maxctx"] >= ctx)
            and (PM.axes(b)[1] == "encode") == (kind == "encode")
            and (kind == "encode" or verify or role != "target" or b["batch"] or b["ncol"] == 1)]   # a spec verify serves no batch
    PM.need(cand, f"no {role} bucket for sku {sku}, contract {c}, B {B}, ctx {ctx} (skipped, unknown to this loader: "
         f"{skip or 'none'}; have "
         f"{sorted((b['sku'], b['contract'], b['ncol'], b['maxctx']) for b in m['buckets'] if b['role'] == role)})")
    if pre_kv:
        cand = [b for b in cand if b.get("kv") == pre_kv] or cand
    top = max(rev(b) for b in cand)       # the newest revision of the contract present
    return min((b for b in cand if rev(b) == top), key=lambda b: (b["ncol"], b["maxctx"], b["id"]))


def rev(b):
    """A bucket's contract revision (manifest contract_rev; absent = 1, packs before revisions): rows of two revisions differ."""
    return b.get("contract_rev", 1)


def single_stream(m, *, sku=None, dev=None, contract=None, ctx=None, want=None):
    """The bucket a handle that serves one sequence runs: among the buckets `select` returns for B 1 (one per contract, or just
    `contract`), the one with the least predicted step (bucket field step_us, the pack builder's price); a bucket without a price is
    not ranked, and without any price the 1 column non-batch bucket if the pack has one, else None (the caller takes the batch
    ladder). Contract names stay opaque; a handle keeps the one contract of its bucket, so a bucket that is not batch invariant
    (batch_invariant false) is only ever chosen here, for a handle of one sequence."""
    cs = []
    for c in ([contract] if contract else m["contracts"]):
        try:
            cs.append(select(m, sku=sku, dev=dev, contract=c, B=1, ctx=ctx, want=want))
        except PM.PackError:
            continue
    pre_kv = getattr(want, "prefer_kv", None)
    if pre_kv:
        cs = [b for b in cs if b.get("kv") == pre_kv] or cs
    priced = [b for b in cs if "step_us" in b]
    if priced:
        return min(priced, key=lambda b: b["step_us"])
    return next((b for b in cs if b["ncol"] == 1 and not b["batch"]), None)


DETERMINISM = ("exact", "batch_invariant", "tolerance")   # buckets[].determinism


def feature(b, k):
    """A bucket's numerics axis k ("determinism", "act", "kv"): its record."""
    return b[k]


def auto_kv(bs, kv):
    """kv=auto: only the f16 buckets when there are any (what select runs, so what a download fetches), else bs."""
    return ([b for b in bs if feature(b, "kv") == "f16"] or bs) if kv == "auto" else bs


def wanted(numerics=NK.DEFAULT, act="auto", kv="auto", single=False):
    """The bucket predicate of a request: numerics tolerance (tolerance, batch_invariant and, for a handle of one sequence, exact buckets:
    a stricter bucket meets it) | invariant (batch_invariant; exact also serves a handle of one sequence, which has no batch to depend on)
    | reference (exact), act auto (a16 where a bucket has it: the pack's contract order) | a8 | a16 (exact buckets carry no act), kv auto
    (f16 when present, else the pack's fp8 or fp4_e4m3_b16) | f16 | fp8 | fp4_e4m3_b16. Which satisfying bucket runs is select's price order."""
    numerics, act = NK.resolve(numerics, act)
    if act not in ("auto", "a8", "a16") or kv not in ("auto", *PM.KV_AXIS):
        raise PM.PackError(f"act {act!r} kv {kv!r}: act auto | a8 | a16, kv auto | {' | '.join(PM.KV_AXIS)}")
    det = {"reference": {"exact"}, "invariant": {"batch_invariant"}, "tolerance": {"tolerance", "batch_invariant"}}[numerics]
    one = {"exact"} if single else set()

    def f(b):
        d = feature(b, "determinism")
        # an exact bucket that declares batch_invariant (one sequence per graph) also serves an invariant or tolerance request
        return ((d in det or d in one or (numerics != "reference" and d == "exact" and b.get("batch_invariant") is True))
                and (act == "auto" or feature(b, "act") in (None, act))
                and (feature(b, "kv") in PM.KV_AXIS if kv == "auto" else feature(b, "kv") == kv))
    f.prefer_kv = "f16" if kv == "auto" else None
    return f


def need_bucket(m, sku, want, what):
    """PackError naming the missing capability unless some target bucket of the pack satisfies want."""
    have = sorted({(feature(b, "determinism"), feature(b, "act"), feature(b, "kv")) for b in m["buckets"] if b["role"] == "target"
                   and (sku is None or b["sku"] == sku)})
    PM.need(any(want(b) for b in m["buckets"] if b["role"] == "target"),
         f"no bucket satisfies {what}; the pack has (determinism, act, kv): {have}")


def usable(m, b):
    """Why this loader cannot run bucket b ("" if it can): a runtime, role or spec_caps.checkpoints value it does not know. Contract and body labels
    are opaque strings the pack declares: matched by exact string, never enumerated here."""
    rt = b.get("runtime") or m["runtime"]
    if rt.get("kind") not in PM.RUNTIMES or rt.get("version") not in PM.RUNTIMES[rt.get("kind")]:
        return f"runtime {rt.get('kind')} {rt.get('version')}"
    if b["role"] not in PM.ROLES:
        return f"role {b['role']}"
    ck = (b.get("spec_caps") or {}).get("checkpoints", "none")
    if ck not in PM.CHECKPOINTS:
        return f"checkpoints {ck}"
    return ""


def lanes(b):
    """Streams one step of bucket b serves: its lanes (required from minor 4); before minor 4 its columns for a batch bucket, else one."""
    return b["lanes"] if "lanes" in b else b["ncol"] if b.get("batch") else 1


def spec_pairs(m, *, sku=None, dev=None, contract=None, ctx=None, want=None):
    """[(target, drafter, policy, name)] of the pack's speculative strategies this loader runs for the device or SKU, contract, ctx
    and numerics predicate, in manifest order; name = the
    entry's optional display label, else the policy kind."""
    ok = want or (lambda b: contract is not None or b.get("determinism") != "tolerance")
    if dev is not None:
        sku = select(m, dev=dev, contract=contract, verify=True, want=ok)["sku"]
    by = {b["id"]: b for b in m["buckets"]}
    pairs = [(by[s["target"]], by[s["drafter"]], s["policy"], s.get("name") or s["policy"].get("kind")) for s in m.get("spec", [])
             if s["policy"].get("kind") in POLICIES and not usable(m, by[s["target"]]) and not usable(m, by[s["drafter"]])
             and "encode" not in (PM.axes(by[s["target"]])[1], PM.axes(by[s["drafter"]])[1])
             and (rev(by[s["target"]]) == rev(by[s["drafter"]]) or by[s["target"]]["contract"] != by[s["drafter"]]["contract"])
             and (sku is None or by[s["target"]]["sku"] == sku) and (contract is None or by[s["target"]]["contract"] == contract)
             and (ctx is None or by[s["target"]]["maxctx"] >= ctx)
             and ok(by[s["target"]])]
    return pairs


def spec_pair(m, *, sku=None, dev=None, contract=None, ctx=None, want=None):
    """(target, drafter, policy) of the pack's preferred speculative pair for the device or SKU, contract and ctx."""
    ps = spec_pairs(m, sku=sku, dev=dev, contract=contract, ctx=ctx, want=want)
    PM.need(ps, f"no speculative pair for sku {sku}, contract {contract}, ctx {ctx}")
    t, d, pol, _ = ps[0]
    return t, d, pol


def ladder(m, b):
    """The nominal buckets a process serving up to b's columns loads beside b (same SKU, contract, role, maxctx; ncol
    <= b's, same contract revision), smallest first (a shrinking batch steps down through them). Only batch buckets join a ladder: a
    one-sequence stream bucket (kind stream, a linear program the runtime opens alone) is b's ladder only when it is b."""
    return sorted((x for x in m["buckets"] if not x.get("variant_of") and x["ncol"] <= b["ncol"]
                   and (x["batch"] or x["id"] == b["id"]) and PM.axes(x)[1] != "encode"
                   and all(x[k] == b[k] for k in ("sku", "contract", "role", "maxctx")) and rev(x) == rev(b)),
                  key=lambda x: x["ncol"])


def prefill_us(x, L, pos=0):
    """S2 price in us of prefilling L tokens from pos with prefill bucket x: per chunk of W columns the step_us_kv entry of the
    smallest extent >= the chunk's KV extent (pos + rows through it), else step_us; None when unpriced."""
    W, kv = x["prefill"], sorted(x.get("step_us_kv") or [])
    tot = 0.0
    for c in range(-(-L // W)):
        e = pos + min((c + 1) * W, L)
        us = next((u for r, u in kv if e <= r), x.get("step_us"))
        if us is None:
            return None
        tot += us
    return tot


def prefill(m, b, plen=None):
    """The prefill bucket (manifest "prefill": W columns, a non-batch build that prefills a prompt chunk of one sequence a launch
    beside b's ladder; form chain or seq) with b's SKU, contract, revision, role and maxctx, or None; None for a non-batch b (a stream
    bucket opens alone: the runtime takes a prefill bucket only beside batch buckets). Among several: the least total price over the
    chunks of a plen-token prompt (the length the handle is opened for: gc_open takes one prefill bucket); the widest when plen is None
    or any candidate is unpriced."""
    if not b["batch"]:
        return None
    cs = [x for x in m["buckets"] if x.get("prefill") and not x["batch"]
          and all(x[k] == b[k] for k in ("sku", "contract", "role", "maxctx")) and rev(x) == rev(b)]
    if plen is not None and cs:
        us = {x["id"]: prefill_us(x, min(plen, b["maxctx"])) for x in cs}
        if None not in us.values():
            return min(cs, key=lambda x: (us[x["id"]], -x["prefill"], x["id"]))
    return max(cs, key=lambda x: x["prefill"], default=None)


def with_prefill(m, b, *, sku=None, dev=None, contract=None, ctx=None, want=None):
    """B 1 prompts: a 1 column non-batch stream bucket b has no prompt chain, so when the pack has a batch ladder bucket (same request) with a
    prefill bucket, that bucket (its contract's numerics, token-per-launch decode through its 2 column ladder step); else b."""
    if b is None or P_has(m, b) or b["ncol"] != 1 or b["batch"]:
        return b
    try:
        b2 = select(m, sku=sku, dev=dev, contract=contract, B=2, ctx=ctx, want=want)
    except PM.PackError:
        return b
    return b2 if prefill(m, b2) else b


def P_has(m, b):
    return prefill(m, b) is not None


def desc(v):
    """A variant's description for messages (manifest variants[id].desc {format, quant, registry_key, broken?}): 'format quant (key)'."""
    d = v.get("desc") or {}
    return " ".join(str(d[k]) for k in ("format", "quant") if d.get(k)) + (f" ({d['registry_key']})" if d.get("registry_key") else "")


def pick_variant(m, files, role="target", allow_broken=False):
    """The id of the variant of role whose structure the model files have (header-only reads). Refuses naming why each variant
    differs (with its desc) and where other weights go; a matched variant whose desc marks it broken is refused with that text
    unless allow_broken."""
    ids = sorted({b["variant"] for b in m["buckets"] if b["role"] == role})
    why = []
    for v in ids:
        try:
            structure.check(m["variants"][v]["structure"], files)
        except structure.StructureError as e:
            why.append(f"variant {v} [{desc(m['variants'][v]) or 'no desc'}]: {e}")
            continue
        broken = (m["variants"][v].get("desc") or {}).get("broken")
        PM.need(not broken or allow_broken, f"variant {v} [{desc(m['variants'][v])}] is marked broken: {broken} (refused; allow_broken "
                                         "opens it for debugging)")
        return v
    raise PM.PackError(f"{files}: not a model this pack was compiled for ({'; '.join(why) or 'no ' + role + ' buckets'}). Other weights "
                    "of this architecture: build a variant for them, then pass that pack "
                    "or overlay")


def _plan_resident(bs):
    """{weights, fixed, scratch} device-resident static bytes of buckets bs (each the largest of its buckets'), or None when none declare resident. O(buckets x parts)."""
    rs = [b["resident"] for b in bs if b.get("resident")]
    if not rs:
        return None
    return dict(weights=max(PF._resident_weights([r]) for r in rs), fixed=max(r.get("fixed", 0) for r in rs),
                scratch=max(r.get("scratch", 0) for r in rs))


def plan(m, dev=None, host_free=None):
    """Per variant: {id, role, quant, source, files [{name, bytes}], max_ctx, lanes, state, resident, runs, why}: the files a download of that variant
    fetches, its longest context, the streams its fastest path serves (its speculative targets' when it has a pair, else its widest batch),
    its state's bytes ({device, host}: {per_token, per_request, fixed}, each the largest of its buckets'), its device-resident static bytes
    ({weights, fixed, scratch}, or None when no bucket declares resident), and whether dev (a device record; None: not asked) and host_free
    (available host bytes; None: not checked) run one of its SKUs (when dev picks a SKU, max_ctx, lanes, state and resident describe that SKU's
    buckets). Manifest only. O(variants x buckets)."""
    roles, lim, out = {b["variant"]: b["role"] for b in m["buckets"]}, ctx_limit(m), []
    by = {b["id"]: b for b in m["buckets"]}
    for vid in sorted(roles):
        v, bs = m["variants"][vid], [b for b in m["buckets"] if b["variant"] == vid]
        sku, sb, runs, why = None, bs, None, None
        if dev is not None and roles[vid] == "target":
            try:
                sku = pick_sku(dict(m, buckets=bs), dev)
                sb = [b for b in bs if b["sku"] == sku]
                runs = True
                if host_free is not None:
                    PF.host_fit([min(sb, key=lambda b: PF.host_need([b]))], host_free, vid)
            except PM.PackError as e:
                runs, why = False, str(e)
        out.append(dict(id=vid, role=roles[vid], quant=(v.get("desc") or {}).get("quant"), source=v.get("source"),
                        files=[dict(name=m["model"]["weights"][i]["file"], bytes=m["model"]["weights"][i].get("bytes")) for i in v["weights"]],
                        max_ctx=min([max(b["maxctx"] for b in sb)] + ([lim[0]] if lim else [])),
                        lanes=max([lanes(by[s["target"]]) for s in m.get("spec", [])
                                   if by[s["target"]]["variant"] == vid and (sku is None or by[s["target"]]["sku"] == sku)]
                                  or [lanes(b) for b in sb]),
                        state={r: {k: max(PM.state_bytes(b, r)[k] for b in sb) for k in ("per_token", "per_request", "fixed")} for r in PM.RESIDENCY},
                        resident=_plan_resident(sb), runs=runs, why=why))
    return out


def ctx_limit(m, ctx=None):
    """(maxctx, why) of the model's tightest limit (model.limits), or None; refuses a requested ctx beyond it with its why text."""
    lim = min(m["model"].get("limits") or [], key=lambda x: x["maxctx"], default=None)
    if lim and ctx is not None:
        PM.need(ctx <= lim["maxctx"], f"context {ctx} > {lim['maxctx']}: {lim['why']} (refused)")
    return (lim["maxctx"], lim["why"]) if lim else None


def for_variant(m, target, drafter=None):
    """The manifest restricted to the buckets of the target variant (and, for a speculative pair, the drafter variant)."""
    bs = [b for b in m["buckets"] if b["variant"] == (target if b["role"] == "target" else drafter)]
    ids = {b["id"] for b in bs}
    return dict(m, buckets=bs, spec=[s for s in m.get("spec", []) if s.get("target") in ids and s.get("drafter") in ids],
                contracts=[c for c in m["contracts"] if any(b["contract"] == c for b in bs)])


def check_weights(m, target_files, drafter_files=None):
    """The files of each role (as m, restricted by for_variant, uses them) are regular, owned by this user or root, not world-writable, and
    have the structure of the variant their buckets were compiled for (tensor table and metadata keys; header reads only, no hashing). The
    number, order and sharding of a role's files do not matter: the runtime finds every tensor by name."""
    role = {b["variant"]: b["role"] for b in m["buckets"]}
    for vid in sorted(role):
        fs = target_files if role[vid] == "target" else drafter_files
        PM.need(fs, f"variant {vid}: {role[vid]} weight files are needed")
        for p in fs:
            PM.need(os.path.exists(p), f"weights {p} missing")
            st = os.stat(p)
            PM.need(stat.S_ISREG(st.st_mode) and st.st_uid in (0, os.getuid()) and not st.st_mode & 0o002,
                 f"weights {p}: must be a regular file of this user or root and not world-writable")
        try:
            structure.check(m["variants"][vid]["structure"], fs)
        except structure.StructureError as e:
            raise PM.PackError(f"weights {fs}: not the structure variant {vid} was compiled for: {e}")


def branch(m, model_files, *, sku=None, numerics=NK.DEFAULT, act="auto", kv="auto"):
    """The buckets of the branch a model's files choose: its target variant, for sku (the pack's only SKU if none), satisfying the
    numerics request. Returns (variant id, [buckets])."""
    v = pick_variant(m, model_files)
    mv = for_variant(m, v)
    skus = sorted({b["sku"] for b in mv["buckets"]})
    PM.need(sku is None or sku in skus, f"sku {sku} is not in this pack ({skus})")
    sku = sku or (skus[0] if len(skus) == 1 else None)
    PM.need(sku is not None, f"several SKUs in this pack {skus}: name one")
    want = wanted(numerics, act, kv)
    bs = [b for b in mv["buckets"] if b["sku"] == sku and want(b)]
    bs = auto_kv(bs, kv)
    PM.need(bs, f"no bucket of variant {v} for sku {sku} with numerics={numerics} act={act} kv={kv}")
    return v, bs


def drafter_in(m, target):
    """The files the pack's drafter variants name, in the TARGET checkpoint folder (an MTP drafter ships inside its target's
    checkpoint); None when TARGET is no folder, its drafter variants name different files, or one is not there. O(variants)."""
    fs = {tuple(m["model"]["weights"][i]["file"] for i in m["variants"][b["variant"]]["weights"]) for b in m["buckets"] if b["role"] == "drafter"}
    out = [os.path.join(target, f) for f in next(iter(fs))] if len(fs) == 1 and os.path.isdir(target) else []
    return out if out and all(os.path.isfile(f) for f in out) else None


def drafter_branch(m, sets, taken, skus, *, numerics=NK.DEFAULT, act="auto", kv="auto"):
    """(drafter files, buckets) of the drafter variant a file set without the target's files (taken) has, for skus; ([], []) when the
    pack has no drafter or the folder holds none. O(sets) header reads."""
    if not any(b["role"] == "drafter" for b in m["buckets"]):
        return [], []
    want = wanted(numerics, act, kv)
    for fs in sets:
        if taken.isdisjoint(fs):
            try:
                v = pick_variant(m, fs, "drafter")
            except PM.PackError:
                continue
            return fs, auto_kv([b for b in m["buckets"] if b["role"] == "drafter" and b["variant"] == v and b["sku"] in skus and want(b)], kv)
    return [], []
