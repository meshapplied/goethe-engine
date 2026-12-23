"""The pack manifest: its constants, validate(), the bucket axes and fields, restrict() and merge()."""
import hashlib, json, re

from .. import __version__
from ..core.errors import Refused
from ..core.spec import POLICIES
from . import select as PS


ABI = "3.0.0"                       # pack ABI semver: additive within a major
MAGIC = b"GCPACK3\n"
DOMAIN = b"gc-pack-3\n"             # signed digest = sha256(DOMAIN + manifest bytes)
ABI4, MAGIC4, DOMAIN4 = "4.0.0", b"GCPACK4\n", b"gc-pack-4\n"   # pack 4: the same framing, blobs by hash from a store
MAX_HEADER = 64 << 20               # bytes of container header JSON
SCHEMA = "gc-pack"
RUNTIMES = {"gc-c": (1,)}           # runtime kinds this loader runs, with their versions
FEATURES = {                        # manifest requires[]: the features this loader implements -> the first engine that does (index min_engine)
    "batched_spec": "0.3.15",       # a speculative pair whose target serves several sequences a round
    "default_accept": "0.3.15",     # spec_caps.default_accept: the acceptance a pair runs by default
    "round_step": "0.3.15",         # spec_caps.round_step: sampled rounds chained on the device
    "state_restore": "0.3.15",      # spec_caps.state_restore: a turn resumed from its snapshot
    "io_bounds": "0.3.16",          # buckets[].io.bounds: requests outside a parameter's bounds are refused
}
MAX_RAW = 4 << 30                   # bytes: no blob inflates past this (xz bombs are refused as the output grows)
XZ_MEM = 64 << 20                   # bytes: xz decoder memory limit
MAX_JSON = 16 << 20                 # bytes: larger manifests are refused before parsing
ROLES = ("target", "drafter")
ACCEPT = ("exact", "rejection")      # buckets[].spec_caps.accept[] / default_accept: exact (seed match) or rejection (tolerance only)
HEX = re.compile(r"^[0-9a-f]{64}$")
OVERLAY_SCHEMA = "gc-pack-overlay"
OVERLAY_DOMAIN = b"gc-overlay-3\n"     # signed digest of an overlay = sha256(OVERLAY_DOMAIN + overlay manifest bytes)
PLATFORM = "cuda"                       # the platform of a bucket without the field (every 3.0 pack)
KINDS = ("decode", "stream", "prefill", "verify", "encode")   # encode: a prefill-only graph (embedding, an encoder); never a decode bucket
MESH_AXES = ("dp", "tp", "pp", "ep", "sp")  # data, tensor, pipeline, expert, sequence / context parallel
MODEL_TYPE = "decoder"                  # model.type of a manifest without the field
CHECKPOINTS = ("none", "turn", "block")  # spec_caps.checkpoints: where a sequence's state is saved for a restore
KV_AXIS = {"f16": ("f16", "bf16"), "fp8": ("fp8",), "fp4_e4m3_b16": ("fp4_e4m3_b16",)}   # buckets[].kv -> the attn row formats it labels
# (fp4_e4m3_b16 from minor 7); a value this loader does not know is skipped by select
KV_BYTES = {"f16": 2, "bf16": 2, "fp8": 1, "int8": 1}   # kv_groups[].dtype -> bytes per element unscaled; an open enum: appended, never reinterpreted
ADDRESSING = ("paged", "ring", "request", "global")   # state_groups[].addressing: per token in the KV pool, the last `rows` positions, per sequence, per handle
RESIDENCY = ("device", "host")                        # state_groups[].residency
BOUNDS = ("minimum", "exclusiveMinimum", "maximum")      # io.bounds: the JSON Schema subset a bucket narrows a parameter with
_int = lambda v, lo=0: isinstance(v, int) and not isinstance(v, bool) and v >= lo
_strs = lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v)
SPEC_CAPS = {   # spec_caps key -> its type; every key on every target bucket from minor 5 (3.5, 4.5): absent is never "supported"
    "verify": _strs, "tree_mask": lambda v: isinstance(v, bool), "verify_widths": lambda v: isinstance(v, list) and all(_int(x, 1) for x in v),
    "max_nodes": lambda v: _int(v, 1), "max_beam": lambda v: _int(v, 1), "recurrent_commit": _strs,
    "accept": lambda v: isinstance(v, list) and all(a in ACCEPT for a in v), "round_step": lambda v: isinstance(v, bool),
    "state_restore": lambda v: isinstance(v, bool), "paged_kv": lambda v: isinstance(v, bool), "checkpoints": lambda v: isinstance(v, str)}
KV_GROUP = dict(layers=lambda v: isinstance(v, list) and v and all(_int(x) for x in v), kv_heads=lambda v: _int(v, 1),
                head_dim=lambda v: _int(v, 1), dtype=lambda v: isinstance(v, str) and v, scale=lambda v: isinstance(v, str) and v,
                window=_int, ring_rows=_int, bytes_per_token=lambda v: _int(v, 1))


class PackError(Refused):
    """Any mismatch between a pack, its blobs, the weights and the device: the pack is not loaded."""


class _HostFitError(PackError):
    """Host memory refusal inside fit: a PackError (code refused) kept distinct from device OutOfMemory in open_fit."""


def semver(s):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", s or "")
    if not m:
        raise PackError(f"abi {s!r} is not MAJOR.MINOR.PATCH")
    return tuple(int(x) for x in m.groups())


def need(c, msg):
    if not c:
        raise PackError(msg)


MAX_NAME = 255   # bytes: the common filesystem cap on one path component (ext4, xfs, apfs); checked explicitly so an
                 # oversized name is a clear pack-format refusal instead of an uncaught OSError from the filesystem


def safe_rel(rel):
    """A file name inside a bucket: relative, no empty, dot or dotdot component, no backslash, NUL or lone surrogate, no component
    over MAX_NAME bytes (refused here instead of surfacing as an OS-level ENAMETOOLONG when the blob is later materialized)."""
    return (isinstance(rel, str) and rel and not rel.startswith("/") and "\\" not in rel and "\0" not in rel
            and not any("\ud800" <= ch <= "\udfff" for ch in rel)
            and all(c not in ("", ".", "..") and len(c.encode()) <= MAX_NAME for c in rel.split("/")))


def validate(m, loader_abi=ABI):
    """Schema and ABI of a manifest dict; raises PackError. The major must be the loader's; any minor reads (fields it
    does not know are ignored; buckets with an enum value it does not know are skipped by select)."""
    need(isinstance(m, dict) and m.get("schema") == SCHEMA,
         f"not a pack manifest (schema {m.get('schema') if isinstance(m, dict) else None!r})")
    pv, la = semver(m.get("abi")), semver(loader_abi)
    need(pv[0] == la[0], f"pack abi {m['abi']} is major {pv[0]}; this loader ({loader_abi}) reads major {la[0]} (refused)")
    for k in ("compiler", "model", "arch", "cuda", "runtime", "contracts", "buckets"):
        need(k in m, f"manifest lacks {k}")
    need(isinstance(m["model"], dict), "manifest model is not an object")
    ws = m["model"].get("weights")
    need(isinstance(ws, list) and ws and all(isinstance(w, dict) and isinstance(w.get("file"), str) for w in ws),
         "model.weights: the list of weight files the gates ran on")
    need(pv[1] < 1 or isinstance(m["model"].get("name"), str) and m["model"]["name"],
         f"pack abi {m['abi']}: model.name (the model's identity) is required from minor 1 (3.1, 4.1)")
    req = m.get("requires", None if pv[1] >= 3 else [])
    need(isinstance(req, list) and all(isinstance(f, str) for f in req),
         f"pack abi {m['abi']}: requires, the list of engine features the pack needs ([] for none), is required from minor 3 (3.3, 4.3)")
    miss = sorted(set(req) - set(FEATURES))
    need(not miss, f"the pack requires {miss}, which goethe-engine {__version__} does not implement (it has {sorted(FEATURES)}): "
         "update goethe-engine")
    lim = m["model"].get("limits", [])
    need(isinstance(lim, list) and all(isinstance(x, dict) and isinstance(x.get("maxctx"), int) and isinstance(x.get("why"), str) for x in lim),
         "model.limits: [{maxctx, why}]")
    vs = m.get("variants")
    need(isinstance(vs, dict) and vs, "manifest lacks variants")
    for vid, v in vs.items():
        st = v.get("structure") if isinstance(v, dict) else None
        need(isinstance(st, dict) and HEX.match(st.get("sha256", "")) and isinstance(st.get("keys"), list)
             and isinstance(st.get("kv"), dict) and isinstance(st.get("tensors"), list), f"variant {vid}: structure needs sha256, keys, kv and tensors")
        need(isinstance(v.get("weights"), list) and v["weights"] and all(isinstance(i, int) and 0 <= i < len(ws) for i in v["weights"]),
             f"variant {vid}: weights indices")
        src = v.get("source")
        need(v.get("desc") is None or isinstance(v["desc"], dict), f"variant {vid}: desc is not an object")
        need(pv[1] < 2 or isinstance((v.get("desc") or {}).get("quant"), str) and v["desc"]["quant"] and isinstance(src, dict)
             and isinstance(src.get("hf_repo"), str) and src["hf_repo"] and isinstance(src.get("revision", ""), str),
             f"pack abi {m['abi']}: variant {vid} needs desc.quant and source {{hf_repo, revision}} from minor 2 (3.2, 4.2)")
    need(isinstance(m.get("hw", {}), dict) and all(HEX.match(h or "") for h in m.get("hw", {}).values()), "hw record hashes must be sha256")
    raw = m.get("blob_raw", {})
    need(isinstance(raw, dict) and all(HEX.match(h) and isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= MAX_RAW
                                       for h, n in raw.items()), "manifest blob_raw: {sha256: raw bytes <= 4 GiB}")
    need(isinstance(m["buckets"], list), "manifest buckets is not a list")
    ids = set()
    for b in m["buckets"]:
        need(isinstance(b, dict), "manifest bucket is not an object")
        for k in ("id", "role", "sku", "contract", "ncol", "maxctx", "files", "lib", "requires"):
            need(k in b, f"bucket {b.get('id')} lacks {k}")
        need(b["id"] not in ids, f"bucket id {b['id']} twice")
        ids.add(b["id"])
        need(isinstance(b["requires"], dict), f"bucket {b['id']}: requires is not an object")
        need(isinstance(b["files"], dict), f"bucket {b['id']}: files is not an object")
        need(b.get("io") is None or isinstance(b["io"], dict), f"bucket {b['id']}: io is not an object")
        need(b.get("spec_caps") is None or isinstance(b["spec_caps"], dict), f"bucket {b['id']}: spec_caps is not an object")
        need(b.get("mesh") is None or isinstance(b["mesh"], dict), f"bucket {b['id']}: mesh is not an object")
        need("step_us" not in b or b["sku"] in m.get("hw", {}), f"bucket {b['id']}: a measured step_us needs the hw record hash of sku {b['sku']}")
        need(b["lib"] in b["files"] and b.get("plan", b["lib"]) in b["files"], f"bucket {b['id']}: lib / plan not in its files")
        need(b["requires"]["arch"] in arches(m), f"bucket {b['id']}: arch {b['requires']['arch']} not in {sorted(arches(m))}")
        need(isinstance(b.get("bodies", {}), dict), f"bucket {b['id']}: bodies is not a map")
        need(isinstance(b.get("platform", PLATFORM), str) and isinstance(b.get("kind", ""), str), f"bucket {b['id']}: platform / kind")
        need("state_groups" not in b if pv[1] < 6 else "state_groups" in b and "kv_groups" not in b,
             f"bucket {b['id']}: from minor 6 (3.6, 4.6) a bucket writes state_groups ([] for none) and no kv_groups, before it no state_groups")
        need(pv[1] < 4 and "lanes" not in b or isinstance(b.get("lanes"), int) and not isinstance(b["lanes"], bool) and b["lanes"] >= 1,
             f"bucket {b['id']}: lanes, the sequences one step serves (an integer >= 1), is required from minor 4 (3.4, 4.4)")
        sc = b.get("spec_caps") or {}
        acc = sc.get("accept")
        if acc is not None:
            need(isinstance(acc, list) and all(a in ACCEPT for a in acc),
                 f"bucket {b['id']}: spec_caps.accept {acc!r} must be a list of {ACCEPT}")
        dacc = sc.get("default_accept")
        if dacc is not None:
            need(dacc in ACCEPT, f"bucket {b['id']}: spec_caps.default_accept {dacc!r} must be one of {ACCEPT}")
            need(dacc != "rejection" or (b.get("determinism") == "tolerance" and "rejection" in (acc or ())),
                 f"bucket {b['id']}: spec_caps.default_accept 'rejection' needs determinism tolerance and 'rejection' in spec_caps.accept")
        mesh_key(b.get("mesh"), b["id"])
        if pv[1] >= 5:
            day_one(b, pv[1] >= 6)
        if "bounds" in (b.get("io") or {}):
            bounds(b, req)
        if "image" in (b.get("io") or {}) or (b.get("io") or {}).get("media") == "image":
            image(b, req, pv)
        if "kv_groups" in b:
            kv_groups(b["kv_groups"], f"bucket {b['id']}")
        if "state_groups" in b:
            state_table(b["state_groups"], f"bucket {b['id']}")
        need(b.get("kv") != "fp4_e4m3_b16" or pv[1] >= 7, f"bucket {b['id']}: kv fp4_e4m3_b16 is a value of minor 7 (3.7, 4.7); this pack is minor {pv[1]}")
        fmts = sorted({g["format"] for g in state_groups(b) if g.get("attn")})
        need(pv[1] < 7 or b.get("kv") not in KV_AXIS or set(fmts) <= set(KV_AXIS[b["kv"]]),
             f"bucket {b['id']}: kv {b.get('kv')} labels K/V whose attn rows are {fmts}: from minor 7 (3.7, 4.7) the label is the rows' format")
        for rel, h in b["files"].items():
            need(HEX.match(h) and safe_rel(rel), f"bucket {b['id']}: bad file entry {rel!r}")
    for b in m["buckets"]:
        need(all(v in ids for v in b.get("variants", [])), f"bucket {b['id']}: unknown variant")
        need(0 <= b.get("weights", 0) < len(m["model"]["weights"]), f"bucket {b['id']}: weights index")
        need(b.get("variant") in m["variants"], f"bucket {b['id']}: variant {b.get('variant')!r} is not in the manifest")
    by = {b["id"]: b for b in m["buckets"]}
    for b in m["buckets"]:
        need("image" not in (b.get("io") or {}) or any((e.get("io") or {}).get("media") == "image" and e["sku"] == b["sku"] for e in m["buckets"]),
             f"bucket {b['id']}: io.image needs an image encode bucket of its SKU")
    need(isinstance(m.get("spec", []), list), "manifest spec is not a list")
    for s in m.get("spec", []):
        need(isinstance(s, dict), "manifest spec entry is not an object")
        need(s.get("policy") is None or isinstance(s["policy"], dict), f"spec {s}: policy is not an object")
        t, d, pol = by.get(s.get("target")), by.get(s.get("drafter")), s.get("policy") or {}
        if pol.get("kind") not in POLICIES:
            continue                                   # a policy this loader does not know: spec_pair skips it
        need(t and t["role"] == "target" and ((t.get("io") or {}).get("accept") or (t.get("spec_caps") or {}).get("accept")),
             f"spec {s}: target is not a target bucket with device acceptance (io.accept, or spec_caps.accept for gc-c)")
        need(d and d["role"] == "drafter" and d["sku"] == t["sku"], f"spec {s}: drafter is not a drafter bucket of "
             "the target's SKU")
        need(all(isinstance(pol.get(k), str) for k in POLICIES[pol["kind"]]),
             f"spec {s}: policy {pol['kind']} needs string fields {POLICIES[pol['kind']]}")
        vw = max((t.get("spec_caps") or {}).get("verify_widths") or [t["ncol"]])
        k = pol.get("K", "")                           # ar K "auto": the runtime picks each round's drafts within the widths
        need(pol["kind"] not in ("ar", "mtp") or (pol["kind"] == "ar" and k == "auto") or (k.isdigit() and 1 <= int(k) < vw),
             f"spec {s}: {pol['kind']} K is {'auto or ' * (pol['kind'] == 'ar')}an integer 1 .. {vw - 1}")
    return m


INVARIANT_OVER = ("batch", "chunk", "restore", "chained_rounds")   # buckets[].invariant_over: what a bucket's determinism covers


def invariant_over(b):
    """What bucket b's determinism covers as this engine runs it: nothing at tolerance, else a chunked prefill, the batch when it serves
    several lanes, a restored turn when it checkpoints, chained rounds when it steps sampled rounds on the device."""
    sc, on = b.get("spec_caps") or {}, b.get("determinism") != "tolerance"
    return [x for x, c in (("batch", PS.lanes(b) > 1), ("chunk", True), ("restore", sc.get("checkpoints") in CHECKPOINTS[1:]),
                           ("chained_rounds", sc.get("round_step") is True)) if on and c]


def prefill_invariant(b):
    """True when target bucket b declares prefill_invariant (a sequence's KV bytes after prefill do not depend on the rows beside it in the step) at
    a determinism other than tolerance; absent or false: the engine runs its prefill chunks on the canonical aligned, isolated schedule."""
    return b.get("prefill_invariant") is True and b.get("determinism") != "tolerance"


def day_one(b, pv6=False):
    """The fields a bucket declares from minor 5 (3.5, 4.5), each written by the builder (absent is never read as supported): platform and mesh; on a target
    bucket every spec_caps key, invariant_over (its known values exactly invariant_over(b): a narrower coverage is a later minor),
    io.bounds and kv_groups (state_groups from minor 6, pv6)."""
    w = f"bucket {b['id']}: from pack abi minor 5 (3.5, 4.5)"
    need(isinstance(b.get("platform"), str) and isinstance(b.get("mesh"), dict), f"{w} platform and mesh ({{}} = one device) are required")
    if b["role"] != "target":
        return
    sc = b.get("spec_caps")
    bad = sorted(k for k, ok in SPEC_CAPS.items() if not isinstance(sc, dict) or k not in sc or not ok(sc[k]))
    need(not bad, f"{w} spec_caps writes every key ({', '.join(SPEC_CAPS)}: false, [], 1 or none where the bucket has none); "
         f"missing or mistyped: {bad}")
    vw = max(sc["verify_widths"] or [b["ncol"]])
    need(sc["max_beam"] <= sc["max_nodes"] <= vw, f"{w} spec_caps max_beam {sc['max_beam']} <= max_nodes {sc['max_nodes']} <= the verify width {vw}")
    need(not sc["state_restore"] or sc["checkpoints"] != "none", f"{w} spec_caps.state_restore needs checkpoints turn or block, not none")
    inv, want = b.get("invariant_over"), invariant_over(b)
    need(_strs(inv) and len(set(inv)) == len(inv) and sorted(x for x in inv if x in INVARIANT_OVER) == sorted(want),
         f"{w} invariant_over {inv!r} must be {want}: what its determinism covers as this engine runs it")
    need(isinstance(b.get("prefill_invariant", False), bool), f"{w} prefill_invariant is a boolean (optional, absent = false)")
    need("bounds" in (b.get("io") or {}), f"{w} io.bounds is required ({{}}: only the parameter schema's ranges)")
    need(pv6 or "kv_groups" in b, f"{w} kv_groups is required ([] for a bucket without KV)")


IMAGE_IN = ("patch", "temporal_patch", "merge", "min_pixels", "max_pixels")   # an image encode bucket's io.in integers (>= 1)
POSITIONS = {"1d": 0, "mrope-thw": 3}   # a target's io.positions.kind -> its sections (rope dims beyond 1d)


def image(b, req, pv):
    """Image input (minor 6, 3.6 / 4.6): an encode bucket with io.media "image" declares the processor (io.in: patch, temporal_patch,
    merge, min/max pixels, per-channel mean and std, resample), its rows (io.out: dim, deepstack) and max_patches per call; a target
    declares io.image (the token ids) and io.positions (rope of image tokens). A pack with either requires image."""
    io, w = b["io"], f"bucket {b['id']}"
    pos_int = lambda x: isinstance(x, int) and not isinstance(x, bool) and x >= 1
    need(pv[1] >= 6, f"{w}: image input is a field of minor 6 (3.6, 4.6); this pack is minor {pv[1]}")
    need("image" in req, f"{w}: a pack with image input lists image in requires")
    if io.get("media") == "image":
        i, o, num = io.get("in"), io.get("out"), lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
        need(axes(b)[1] == "encode", f"{w}: io.media image is an encode bucket's")
        need(isinstance(i, dict) and all(pos_int(i.get(k)) for k in IMAGE_IN) and i["min_pixels"] <= i["max_pixels"]
             and all(isinstance(i.get(k), list) and len(i[k]) == 3 and all(num(x) for x in i[k]) for k in ("mean", "std"))
             and all(x > 0 for x in i["std"]) and i.get("resample") in ("bicubic", "bilinear"),
             f"{w}: io.in is {{{', '.join(IMAGE_IN)}: integer >= 1 (min_pixels <= max_pixels), mean, std: 3 numbers (std > 0), "
             "resample: bicubic | bilinear}")
        need(isinstance(o, dict) and pos_int(o.get("dim")) and isinstance(o.get("deepstack"), int) and o["deepstack"] >= 0
             and pos_int(b.get("max_patches")), f"{w}: io.out is {{dim >= 1, deepstack >= 0}} and max_patches >= 1")
        return
    im, pos = io.get("image"), io.get("positions")
    need(b["role"] == "target" and axes(b)[1] != "encode", f"{w}: io.image is a decoding target bucket's")
    need(isinstance(im, dict) and all(isinstance(im.get(k), int) and not isinstance(im[k], bool) and im[k] >= 0 for k in ("token", "start", "end")),
         f"{w}: io.image is {{token, start, end}}: token ids")
    need(isinstance(pos, dict) and pos.get("kind") in POSITIONS and isinstance(pos.get("interleaved"), bool)
         and isinstance(pos.get("sections"), list) and len(pos["sections"]) == POSITIONS[pos["kind"]] and all(pos_int(x) for x in pos["sections"]),
         f"{w}: io.positions is {{kind: {' | '.join(POSITIONS)}, sections: one integer >= 1 per rope dim of the kind, interleaved: bool}}")


def bounds(b, req):
    """A bucket's io.bounds {param in io.params: {minimum | exclusiveMinimum | maximum: number}}, which params.check applies on top of
    the parameter schema; a pack that bounds a parameter requires io_bounds (an engine that ignores bounds refuses the pack)."""
    io, w = b["io"], f"bucket {b['id']}: io.bounds"
    bs, have = io["bounds"], io.get("params") or []
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    need(isinstance(bs, dict) and all(isinstance(r, dict) and r and all(k in BOUNDS and num(x) for k, x in r.items()) for r in bs.values()),
         f"{w} {bs!r} must map parameters to {{{' | '.join(BOUNDS)}: number}}")
    need(set(bs) <= set(have), f"{w} names {sorted(set(bs) - set(have))}, which io.params does not list")
    need(not bs or "io_bounds" in req, f"{w}: a pack that bounds a parameter lists io_bounds in requires")


def kv_groups(gs, what):
    """A per-group KV table checked: every field typed, each attention layer in exactly one group (ids 0 .. N-1),
    an unscaled group of a known dtype sized K + V over its layers, a ring only on a window and holding it. O(layers)."""
    need(isinstance(gs, list) and all(isinstance(g, dict) and all(k in g and ok(g[k]) for k, ok in KV_GROUP.items()) for g in gs),
         f"{what}: kv_groups is a list of {{{', '.join(KV_GROUP)}}} ([] for no KV)")
    ids = sorted(x for g in gs for x in g["layers"])
    need(ids == list(range(len(ids))), f"{what}: kv_groups layers {ids} must name each attention layer 0 .. N-1 exactly once")
    for g in gs:
        e = KV_BYTES.get(g["dtype"]) if g["scale"] == "none" else None   # another dtype or a scale layout: sized by its builder
        need(e is None or g["bytes_per_token"] == 2 * len(g["layers"]) * g["kv_heads"] * g["head_dim"] * e,
             f"{what}: a kv group's bytes_per_token {g['bytes_per_token']} is not K + V of its {len(g['layers'])} layers "
             f"x {g['kv_heads']} heads x {g['head_dim']} x {e} B ({g['dtype']})")
        need(not g["ring_rows"] or g["window"] and g["ring_rows"] >= g["window"],
             f"{what}: a kv group's ring_rows {g['ring_rows']} needs a window it holds (window {g['window']})")


STATE_GROUP = dict(name=lambda v: isinstance(v, str) and v, addressing=lambda v: v in ADDRESSING, residency=lambda v: v in RESIDENCY,
                   format=lambda v: isinstance(v, str) and v, layers=lambda v: isinstance(v, list) and all(_int(x) for x in v),
                   bytes=lambda v: _int(v, 1))
ATTN = dict(kv_heads=lambda v: _int(v, 1), head_dim=lambda v: _int(v, 1), window=_int, scale=lambda v: isinstance(v, str) and v)


def state_table(gs, what):
    """A bucket's state_groups (minor 6) checked: every field typed, an addressing and residency this engine prices (a new one is refused:
    it changes the fit), names unique, layers on all but a global row, ratio on a paged row and rows on a ring; the rows with attn (K and
    V) name each attention layer 0 .. N-1 exactly once, are sized K + V over their layers (a known unscaled format; per token / ratio,
    rounded up) and keep a ring only on a window it holds. O(rows + layers)."""
    need(isinstance(gs, list) and all(isinstance(g, dict) and all(k in g and ok(g[k]) for k, ok in STATE_GROUP.items()) for g in gs),
         f"{what}: state_groups is a list of {{{', '.join(STATE_GROUP)}}} (addressing {' | '.join(ADDRESSING)}, residency "
         f"{' | '.join(RESIDENCY)}, bytes >= 1; [] for none)")
    need(len({g["name"] for g in gs}) == len(gs), f"{what}: state_groups names {[g['name'] for g in gs]} must be unique")
    for g in gs:
        a, w = g["addressing"], f"{what}: state group {g['name']}"
        need(a == "global" or g["layers"], f"{w}: a {a} row names its layers")
        need(a != "paged" or _int(g.get("ratio"), 1), f"{w}: a paged row writes ratio, the tokens one cached row covers (>= 1)")
        need(a != "ring" or _int(g.get("rows"), 1), f"{w}: a ring row writes rows, the positions it keeps (>= 1)")
        at = g.get("attn")
        if at is None:
            continue
        need(a in ("paged", "ring") and isinstance(at, dict) and all(k in at and ok(at[k]) for k, ok in ATTN.items()),
             f"{w}: attn is {{{', '.join(ATTN)}}} on a paged or ring row")
        e = KV_BYTES.get(g["format"]) if at["scale"] == "none" else None   # another format or a scale layout: sized by its builder
        kv = 2 * len(g["layers"]) * at["kv_heads"] * at["head_dim"] * (e or 0)
        need(e is None or g["bytes"] == -(-kv // g.get("ratio", 1)), f"{w}: bytes {g['bytes']} is not K + V of its {len(g['layers'])} "
             f"layers x {at['kv_heads']} heads x {at['head_dim']} x {e} B ({g['format']}) / ratio {g.get('ratio', 1)}, rounded up")
        need(a != "ring" or at["window"] and g["rows"] >= at["window"], f"{w}: a ring of {g.get('rows')} rows needs a window it holds (window {at['window']})")
    ids = sorted(x for g in gs if g.get("attn") for x in g["layers"])
    need(ids == list(range(len(ids))), f"{what}: the attn rows' layers {ids} must name each attention layer 0 .. N-1 exactly once")


def state_groups(b):
    """A bucket's state table: its state_groups (minor 6), else its kv_groups read as one (K + V on the device: a paged row of ratio 1, or
    a ring of its ring_rows); [] with neither. O(groups)."""
    if "state_groups" in b:
        return b["state_groups"]
    return [dict(name=f"kv{i}", addressing="ring" if g["ring_rows"] else "paged", residency="device", format=g["dtype"], layers=g["layers"],
                 bytes=g["bytes_per_token"], **({"rows": g["ring_rows"]} if g["ring_rows"] else {"ratio": 1}),
                 attn=dict(kv_heads=g["kv_heads"], head_dim=g["head_dim"], window=g["window"], scale=g["scale"]))
            for i, g in enumerate(b.get("kv_groups") or [])]


def state_bytes(b, residency):
    """{per_token, per_request, fixed} bytes of bucket b's state at residency: paged rows per token, request rows and rings (bytes x rows)
    per sequence, global rows once. O(rows)."""
    gs = [g for g in state_groups(b) if g["residency"] == residency]
    return dict(per_token=sum(g["bytes"] for g in gs if g["addressing"] == "paged"),
                per_request=sum(g["bytes"] * g.get("rows", 1) for g in gs if g["addressing"] in ("request", "ring")),
                fixed=sum(g["bytes"] for g in gs if g["addressing"] == "global"))


RECURRENT = {"fold": "chain", "tree": "tree", "step": "step", "sequence": "step"}  # pack recurrent_commit -> caps


def caps_of_bucket(b, spec=None):
    """Engine capabilities (backend.Caps fields) of a target bucket's spec_caps; spec: the pair's policy (device rounds)."""
    sc = b.get("spec_caps") or {}
    rc = [RECURRENT.get(x, x) for x in sc.get("recurrent_commit", [])]
    c = dict(tree="tree" in sc.get("verify", []) and bool(sc.get("tree_mask")), taps={t["node"]: t["n"] for t in sc.get("taps", [])},
             recurrent=("tree" if "tree" in rc else "chain" if "chain" in rc else rc[0] if rc else None),
             drafters=sc.get("drafter_roles", []))
    if spec:
        c.update(round=spec["kind"], verify=max(sc.get("verify_widths") or [b["ncol"]]), logits=False, state_restore=sc.get("state_restore") is True,
                 round_step=sc.get("round_step") is True)
    return c


def numerics_of(m, b):
    """{contract, bodies, desc, determinism} of bucket b: its numerics contract, the per-format body labels the pack declares for it
    (ABI 1.1 buckets[].bodies, {} where it does not say), the manifest's contract_desc text (None before 1.1) and its determinism
    (numerics.tier). All strings pass through unchanged."""
    return dict(contract=b["contract"], bodies=b.get("bodies") or {},
                desc=(m.get("contract_desc") or {}).get(b["contract"]), determinism=b.get("determinism"))


def pool_price(bs):
    """(bytes a pool token, rows that may round) of the paged device rows of the open buckets bs, every role: per (variant, role)
    (a drafter sharing its target's variant has its own cache) its largest bucket's, summed. A row may round up to a whole byte a
    token when it compresses (ratio > 1) or its format is one this engine does not size. The one price the open and pack check hold
    the runtime's kv_bytes to. Not covered (the runtime may hold more than the price and be refused at open): an exact row whose
    pages the runtime pads, and a ratio that does not divide block_size (a page holding a partial compressed row). O(rows)."""
    best = {}
    for b in bs:
        gs = [g for g in state_groups(b) if g["residency"] == "device" and g["addressing"] == "paged"]
        v = (b["variant"], b["role"])
        best[v] = max(best.get(v, (0, 0)),
                      (sum(g["bytes"] for g in gs), sum(g.get("ratio", 1) > 1 or g["format"] not in KV_BYTES for g in gs)))
    return tuple(map(sum, zip(*best.values()))) if best else (0, 0)


def arches(m):
    """The GPU arches a manifest's buckets may name: its "arch" and the keys of "arches" (3.1)."""
    a = m.get("arches") or {}
    need(isinstance(a, dict), "manifest arches must be a map")
    return {m["arch"], *a}


def mesh_key(mesh, what="mesh"):
    """The canonical form of a mesh {axis: size}: the sorted (axis, size) pairs with size > 1; () is one device."""
    mesh = mesh or {}
    need(isinstance(mesh, dict) and all(k in MESH_AXES and isinstance(v, int) and not isinstance(v, bool) and v >= 1
                                        for k, v in mesh.items()), f"{what}: mesh {mesh!r} must map {MESH_AXES} to sizes >= 1")
    return tuple(sorted((k, v) for k, v in mesh.items() if v > 1))


def axes(b):
    """(platform, kind, mesh key) of a bucket: its fields, else derived (a 3.0 bucket: cuda, one device, kind from batch / ncol /
    prefill)."""
    kind = b.get("kind") or ("prefill" if b.get("prefill") else "decode" if b.get("batch") else "stream" if b["ncol"] == 1
                             else "verify")
    return b.get("platform", PLATFORM), kind, mesh_key(b.get("mesh"), b["id"])


def restrict(m, *, platform=PLATFORM, mesh=None):
    """The manifest restricted to the buckets of one platform and device mesh (default one device): what a backend plugin opens."""
    mk = mesh_key(mesh)
    bs = [b for b in m["buckets"] if axes(b)[0] == platform and axes(b)[2] == mk]
    ids = {b["id"] for b in bs}
    need(bs, f"no bucket for platform {platform}, mesh {dict(mk) or 'one device'}; the pack has "
         f"{sorted({(axes(b)[0], str(dict(axes(b)[2]) or 'one device')) for b in m['buckets']})}")
    return dict(m, buckets=bs, spec=[s for s in m.get("spec", []) if s.get("target") in ids and s.get("drafter") in ids],
                contracts=[c for c in m["contracts"] if any(b["contract"] == c for b in bs)])


def merge(m, raw, overlays):
    """The manifest of base m (its bytes raw) joined with overlay manifests (dicts; schema gc-pack-overlay, base = sha256(raw)), applied
    in the order of their own manifest digests. Additive only: a bucket id, sku hash, blob size, arch or a different variant under an
    existing id that collides is refused; an overlay's weights indices >= len(its base's model.weights) name its own weights list."""
    if not overlays:
        return m
    out, h = json.loads(raw), hashlib.sha256(raw).hexdigest()
    nb, ws = len(out["model"]["weights"]), out["model"]["weights"]
    ids = {b["id"] for b in out["buckets"]}
    for o in sorted(overlays, key=lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()):
        need(isinstance(o, dict) and o.get("schema") == OVERLAY_SCHEMA, "not a pack overlay manifest")
        need(o.get("base") == h, f"overlay is for base manifest {o.get('base')}, this pack's is {h} (refused)")
        need(semver(o.get("abi"))[0] == semver(out["abi"])[0], f"overlay abi {o.get('abi')} vs pack abi {out['abi']}")
        own = o.get("weights", [])
        need(isinstance(own, list) and all(isinstance(w, dict) and isinstance(w.get("file"), str) for w in own), "overlay weights")
        at = {i: i for i in range(nb)}
        for i, w in enumerate(own):            # a file the merged list already names is shared, else appended
            same = [j for j, x in enumerate(ws) if x.get("sha256") and x.get("sha256") == w.get("sha256")]
            at[nb + i] = same[0] if same else len(ws)
            if not same:
                ws.append(w)
        remap = lambda i: (need(i in at, f"overlay weights index {i}"), at[i])[1]
        for k in ("hw", "blob_raw", "arches"):
            for x, v in (o.get(k) or {}).items():
                need(out.setdefault(k, {}).get(x, v) == v, f"overlay {k} {x} differs from the pack's (refused)")
                out[k][x] = v
        for vid, v in (o.get("variants") or {}).items():
            v = dict(v, weights=[remap(i) for i in v.get("weights", [])])
            need(vid not in out["variants"] or out["variants"][vid] == v, f"overlay variant {vid} differs from the pack's (refused)")
            out["variants"][vid] = v
        for b in o.get("buckets", []):
            need(isinstance(b, dict) and b.get("id") not in ids, f"overlay bucket {b.get('id') if isinstance(b, dict) else b} "
                 "is already in the pack (refused)")
            ids.add(b["id"])
            b = dict(b, weights=remap(b.get("weights", 0)))
            if o.get("runtime", out["runtime"]) != out["runtime"]:
                b.setdefault("runtime", o["runtime"])
            out["buckets"].append(b)
        out["contracts"] += [c for c in o.get("contracts", []) if c not in out["contracts"]]
        if "requires" in o:                    # an overlay's buckets may need features of their own
            need(isinstance(o["requires"], list) and all(isinstance(f, str) for f in o["requires"]), "overlay requires: a list of feature names")
            out["requires"] = sorted({*out.get("requires", []), *o["requires"]})
        out["spec"] = out.get("spec", []) + list(o.get("spec", []))
    return validate(out, out["abi"])
