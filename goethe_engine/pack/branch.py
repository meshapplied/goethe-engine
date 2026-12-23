"""The open of a branch: the variant, device and buckets one backend opens, priced by the library's own cost model."""
import os

from . import manifest as PM
from . import select as PS


PRICE_CACHE = {}       # (device uuid, driver, manifest sha, library sha) -> cost constants blob (gc_probe)


def lib_price(st, m, ordinal=-1):
    """price(sku, dev) -> predicted step_us of the sku's one-sequence bucket from the pack's own cost model (gc.h gc_probe /
    gc_price in that bucket's library), or None when the library has no such symbols or declines (pick_sku then ranks by SMs).
    Libraries are read and loaded only for the SKUs pick_sku asks about; the probe runs once per device and library."""
    import ctypes as C

    def price(sku, dev):
        bs = [b for b in m["buckets"] if b["sku"] == sku and b["role"] == "target" and PM.axes(b)[1] != "encode"]
        if not bs:
            return None
        b = min(bs, key=lambda x: (x["ncol"], x["maxctx"], x["id"]))
        st.ensure([b])
        path = os.path.join(materialize(st, b), b["lib"])
        try:
            L = C.CDLL(path)
            probe, pr = L.gc_probe, L.gc_price
        except (OSError, AttributeError):
            return None
        probe.restype = pr.restype = C.c_int
        probe.argtypes = [C.c_int, C.c_void_p, C.c_uint64, C.POINTER(C.c_uint64)]
        pr.argtypes = [C.c_void_p, C.c_uint64, C.c_char_p, C.POINTER(C.c_double)]
        key = (dev.get("uuid") or dev.get("name"), dev.get("cuda"), st.manifest_sha256, b["files"].get(b["lib"]))
        if key not in PRICE_CACHE:
            n = C.c_uint64()
            rc = probe(max(ordinal, 0), None, 0, C.byref(n))
            if rc not in (0, -7):
                return None
            buf = C.create_string_buffer(max(n.value, 1))
            if probe(max(ordinal, 0), buf, n.value, C.byref(n)):
                return None
            PRICE_CACHE[key] = buf.raw[:n.value]
        blob, us = PRICE_CACHE[key], C.c_double()
        return us.value if pr(blob, len(blob), b["id"].encode(), C.byref(us)) == 0 else None
    return price


class Branch:
    """What every backend opens: the manifest restricted to the weights' variant(s) on this platform, the device record, the chosen
    bucket, the buckets whose blobs are read (ensured) and the materialized library path of the last of them."""

    def __init__(self, m, dev, bucket, load, lib):
        self.m, self.dev, self.bucket, self.load, self.lib = m, dev, bucket, load, lib


def open_branch(st, files, pick, *, drafter_files=None, sku=None, ordinal=-1, price=None, allow_broken=False):
    """The one open sequence of every model type: the weights pick their variant by structure (header reads), the manifest is
    restricted to it, pick(m, dev) -> (bucket, [buckets to load], lib bucket) chooses on the device (dev None when sku names the
    SKU), the weights are checked against the variant, only the loaded buckets' blobs are read, and the lib bucket's files are
    materialized. price(sku, dev) -> predicted cost: pick_sku's ranking among fitting SKUs (the probe-lite hook; None: SM count)."""
    m0 = st.manifest
    m = PM.restrict(PS.for_variant(m0, PS.pick_variant(m0, files, allow_broken=allow_broken),
                             PS.pick_variant(m0, drafter_files, "drafter", allow_broken) if drafter_files else None))
    dev = None if sku else dict(PS.device(None if ordinal < 0 else ordinal), price=price or lib_price(st, m, ordinal))
    b, load, top = pick(m, dev)
    PS.check_weights(m, files, drafter_files)
    st.ensure(load)
    return Branch(m, dev, b, load, os.path.join(materialize(st, top), top["lib"]))


def materialize(st, b, out=None):
    """Bucket b's files under their paths in out (default: inside the staged dir), hard-linked from the staged blobs."""
    out = out or os.path.join(st.dir, "run", b["id"])
    for rel, h in b["files"].items():
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        if not os.path.exists(dst):
            os.link(os.path.join(st.dir, "blobs", h), dst)
    return out
