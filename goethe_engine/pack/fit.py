"""Memory fit: device and host free memory, what a pack's buckets need, and the KV and cache pages that fit."""

from ..core.errors import OutOfMemory
from . import manifest as PM
from . import select as PS


MIB = 1 << 20


def device_free(idx=None):
    """Free bytes of CUDA device idx (default: the current one), through the driver API; None without a driver."""
    import ctypes as C
    try:
        cu = C.CDLL("libcuda.so.1")
        ctx, free, tot = C.c_void_p(), C.c_size_t(), C.c_size_t()
        if cu.cuInit(0) or cu.cuDevicePrimaryCtxRetain(C.byref(ctx), max(idx or 0, 0)) or cu.cuCtxSetCurrent(ctx) or cu.cuMemGetInfo_v2(C.byref(free), C.byref(tot)):
            return None
        return free.value
    except OSError:
        return None


def host_free():
    """Available host memory in bytes (/proc/meminfo MemAvailable); None where the platform does not say."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) * 1024 for x in f if x.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def host_need(bs):
    """Host bytes a handle opening buckets bs holds: per (variant, role) its widest bucket's host state (global rows, and per sequence and
    per token rows at its lanes and maxctx), summed over (variant, role). O(buckets x rows)."""
    v = {}
    for b in bs:
        h = PM.state_bytes(b, "host")
        n = h["fixed"] + PS.lanes(b) * (h["per_request"] + (h["per_token"] * b["maxctx"] if h["per_token"] else 0))
        k = (b.get("variant"), b.get("role"))
        v[k] = max(v.get(k, 0), n)
    return sum(v.values())


def host_fit(bs, free, what="pack"):
    """Host bytes needed by buckets bs (host_need), refused when free (available host bytes) is known and below it. O(buckets x rows)."""
    hb = host_need(bs)
    if hb and free is not None and hb > free:
        raise PM._HostFitError(f"{what}: needs {hb / 1e9:.2f} GB of host memory (tables kept off the device), "
                            f"{max(free, 0) / 1e9:.2f} GB available (refused)")
    return hb


def _resident_weights(rs):
    """Device weight bytes across resident dicts rs: union of wparts when declared, else per weight set. O(parts)."""
    parts = {}
    for r in rs:
        if "wparts" in r and r["wparts"] is not None:
            parts.update(r["wparts"])
        else:
            parts[r.get("wset")] = r.get("weights", 0)
    return sum(parts.values())


def overhead(m, sku):
    """Device bytes a handle needs beyond its declared parts on this SKU: the manifest's measured runtime.overhead, else 1 GiB."""
    return ((m.get("runtime") or {}).get("overhead") or {}).get(sku, 1024 * MIB)


STATE_PAGES = 4   # snapshot pages when the operator gives no byte budget (and the pack does not say what a page costs)


def _geom(lad, rs):
    """(slots, slot bytes, block bytes, block rows, maxctx) of ladder lad with resident records rs: the bucket that owns the pool, or a pair's
    target plus drafter."""
    roles = [b.get("role") for b in lad]
    if "drafter" in roles and "target" in roles:
        ti = max((j for j, r in enumerate(rs) if roles[j] == "target" and r["block"]), default=roles.index("target"))
        tr, dr = rs[ti], rs[roles.index("drafter")]
        return tr["slots"], tr["slot"] + dr["slot"], tr["block"] + dr["block"], tr["block_rows"] or dr["block_rows"], lad[ti]["maxctx"]
    i = max((j for j, r in enumerate(rs) if r["block"]), default=len(rs) - 1)   # the pool's owner: the last paged bucket (a prefill bucket after it pages nothing)
    top = rs[i]
    return top["slots"], top["slot"], top["block"], top["block_rows"], lad[i]["maxctx"]


def cache_unit(lad):
    """(slot bytes, block bytes) of ladder lad, the weights of the prefix cache's one ranking; None when the pack declares no resident bytes."""
    rs = [b.get("resident") for b in lad]
    return _geom(lad, rs)[1:3] if rs and all(rs) else None


def cache_pages(lad, cache_bytes=None):
    """Snapshot pages that cache_bytes buys on ladder lad: one byte budget for cached prefixes in place of a page count. None: STATE_PAGES. A pack that declares no slot bytes
    cannot price a budget: no pages."""
    u = cache_unit(lad)
    return int(cache_bytes // u[0]) if cache_bytes is not None and u and u[0] else STATE_PAGES if cache_bytes is None else 0


def fit(lad, cache_bytes, free, pool_blocks=None, margin=1024 * MIB, what="pack", tokens=None, host_free=None):
    """(pool_blocks or None, resident bytes) for opening the ladder lad on a device with free bytes, keeping margin bytes (overhead(m, sku)):
    resident = the union of the ladder's device weight parts + fixed regions + slot bytes * (slots + cache_pages(lad, cache_bytes)) + block bytes * pool_blocks,
    from each bucket's manifest `resident` (host-resident state_groups are checked against host_free, never charged to device VRAM).
    pool_blocks None: the largest pool that fits (None when the pack's full pool does, or the pack has no paged KV). tokens: a pool
    pinned in tokens instead (serve --kv-pool-tokens), as the blocks that hold them; refused where the ladder declares no paged KV.
    host_free: available host bytes (None: no host check); checked even without `resident` or device free bytes.
    Refuses, with the numbers, a pack whose host rows, device weights and smallest pool (one full context) do not fit, or an explicit pool that does not.
    free None or a bucket without `resident` (an older pack): no device check."""
    host_fit(lad, host_free, what)
    rs = [b.get("resident") for b in lad]
    PM.need(tokens is None or all(rs), f"{what}: the pack declares no KV block size, so a pool of {tokens} tokens cannot be sized")
    if not all(rs) or (free is None and tokens is None):
        return pool_blocks, None
    slots, slot_b, blk, rows, maxctx = _geom(lad, rs)
    state_pages = cache_pages(lad, cache_bytes)
    if tokens is not None:
        PM.need(blk and rows, f"{what}: keeps no paged KV pool, so a pool of {tokens} tokens does not apply")
        pool_blocks = -(-tokens // rows)
    if free is None:
        return pool_blocks, None
    # a handle relays each weight part once across its buckets: the union of the buckets' parts (resident.wparts), else per weight set
    weights = _resident_weights(rs)
    # scratch: a bucket's launch workspace when the manifest declares it (runtime.overhead covers it otherwise)
    base = weights + sum(r["fixed"] + r.get("scratch", 0) for r in rs) + slot_b * (slots + state_pages)
    per_seq = maxctx // rows if rows else 0
    full = slots * per_seq
    budget = free - margin

    def gb(x):
        return f"{x / 1e9:.2f} GB"
    if blk == 0:
        PM.need(base <= budget, f"{what}: needs {gb(base)} on the device (weights {gb(weights)}, {slots} sequence slots), "
                             f"{gb(max(free, 0))} free with a {gb(margin)} margin kept; fewer columns or a smaller context")
        return pool_blocks, base
    if pool_blocks:   # an explicit pool is checked by itself; the largest that fits needs room for one full context
        most = max(budget - base, 0) // blk
        pool, most = (f"a pool of {tokens} tokens", f"{most * rows} tokens") if tokens else (f"pool_blocks {pool_blocks}", f"{most} blocks")
        PM.need(base + blk * pool_blocks <= budget, f"{what}: {pool} needs {gb(base + blk * pool_blocks)}, {gb(max(free, 0))} free "
                                                  f"with a {gb(margin)} margin kept (at most {most} fit)")
        return pool_blocks, base + blk * pool_blocks
    least = base + blk * per_seq
    PM.need(least <= budget, f"{what}: needs {gb(least)} on the device (weights {gb(weights)}, {slots} sequence slots {gb(slot_b * (slots + state_pages))}, "
                          f"one full context of KV {gb(blk * per_seq)}), {gb(max(free, 0))} free with a {gb(margin)} margin kept; "
                          f"open a ladder with fewer columns or a smaller maxctx")
    fits = int((budget - base) // blk)
    return (None, base + blk * full) if fits >= full else (fits, base + blk * fits)


def open_ctx(pick, m, ctx, fits):
    """(bucket, ladder, prefill bucket) of pick(ctx). ctx None: the context is sized at load, the largest maxctx of the pack whose
    pick fits the device (fits(buckets) raises PackError when not); a pack without resident records fits at its largest maxctx."""
    if ctx is not None:
        b, lad, pf = pick(ctx)
        fits(lad + ([pf] if pf else []))
        return b, lad, pf
    err = None
    for cx in sorted({b["maxctx"] for b in m["buckets"] if b["role"] == "target"}, reverse=True):
        try:
            b, lad, pf = pick(cx)
            fits(lad + ([pf] if pf else []))
            return b, lad, pf
        except PM.PackError as e:
            err = e                 # the smallest context's reason is the one to report
    raise err or PM.PackError("no target bucket")


def open_fit(pick, m, ctx, fits, widths):
    """open_ctx for the widest of widths (batch columns, descending) whose ladder fits device and host memory: a batch that does not fit
    steps down to the next narrower ladder bucket instead of failing at launch; none fits: refused with every width's reason."""
    why, errs = [], []
    for w in widths:
        try:
            return open_ctx(lambda cx: pick(cx, w), m, ctx, fits)
        except PM.PackError as e:
            why.append(f"B {w}: {e}")
            errs.append(e)
    cls = PM.PackError if errs and all(isinstance(e, PM._HostFitError) for e in errs) else OutOfMemory
    raise cls("; ".join(why) or "no target bucket")
