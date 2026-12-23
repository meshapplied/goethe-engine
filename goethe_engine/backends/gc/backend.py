"""Backend over a gc-c pack: the pack's libgck.so through the C ABI of abi/gc.h (ctypes, no compiled code here).

The pack is staged into a private directory and verified there (pack.stage); the library is loaded from that copy and
gc_open gets the same directory, so what was verified is what runs. Weights are identified by structure (tensor table and
metadata keys, pack.check_weights), never hashed: GC_OPEN_NO_CHECK tells the runtime the loader made that check. One handle, not thread safe: the engine calls it from one thread. Capabilities come from the
manifest (pack_backend.caps_of_bucket), never from symbols."""
import array
import ctypes as C
import os
import re
import sys
import threading

import numpy as np

from ...pack import branch as PB, fit as PF, manifest as PM, select as PS, verify as PV
from ...pack import index as I, sign
from ...core import numerics as NK
from ...core.backend import Caps, KVGeometry, Work as W
from ...core.errors import DeviceFault, OutOfMemory
from .pack_backend import caps_of_bucket, numerics_of
from ...core.spec import cell_rate, rounds_off
from . import abi as GA


def forced(m, dev, bid):
    """(ladder, prefill bucket) that runs manifest bucket bid: a batch bucket with its ladder, a one-column stream bucket alone, a prefill
    bucket beside the narrowest batch ladder of its sku, contract, role, maxctx and revision; refused when bid is not in this branch
    or does not run on the device."""
    by = {b["id"]: b for b in m["buckets"]}
    PM.need(bid in by, f"bucket {bid} is not in the branch these weights select ({sorted(by)})")
    b = by[bid]
    if dev is not None:
        why = PS.fits(dev, b["requires"], m)
        PM.need(not why, f"bucket {bid} does not run on {dev.get('name')}: {why}")
    if b.get("prefill"):
        base = [x for x in m["buckets"] if x["batch"] and all(x[k] == b[k] for k in ("sku", "contract", "role", "maxctx")) and PS.rev(x) == PS.rev(b)]
        PM.need(base, f"prefill bucket {bid} has no batch ladder of its contract beside it")
        return PS.ladder(m, min(base, key=lambda x: x["ncol"])), b
    return (PS.ladder(m, b) if b["batch"] else [b]), None


class GcBackend:
    def __init__(self, pack, weights, *, B=None, ctx=None, contract=None, sku=None, pool_blocks=None, pool_tokens=None,
                 drafter_weights=None, policy=None, trusted=None, device=-1, cache_bytes=None,
                 numerics=NK.DEFAULT, act="auto", kv="auto", store=None, plen=None, price=None, allow_broken=False, bucket=None,
                 seqs=None, index=None, cells=True, spec=None, rank=None, mesh_blob=None):
        """bucket: open exactly this manifest bucket id (verification: a batch bucket with its ladder, a stream bucket alone, a prefill
        bucket beside the narrowest batch ladder of its contract; with drafter weights, the pair whose target it is) instead of selecting; spec: with drafter weights, open the spec entry of that name (pack check proves each). store: the pack 4 blob store (PV.open_store). plen: the prompt length the handle serves (picks among priced prefill buckets). cache_bytes: one byte budget for the prefix cache of a page pack (no paged KV) or a bounded paged pack: its snapshot pages, each a slot of bytes, held with the KV blocks of the prefixes they end (None: PF.STATE_PAGES pages; 0: none).
        seqs: the concurrency the caller pins (its max_num_seqs; None: the pair's lanes). pool_tokens: the KV pool pinned in tokens (serve
        --kv-pool-tokens) instead of the largest that fits; refused where it does not fit (pack.fit). index: a directory with a signed pack index
        (index.json, index.sig). A pair's spec cell (pack check's record beside the pack, else the index entry of this manifest and arch)
        opens its target alone instead where it measured the pair slower at every count up to that concurrency, else the pair, whose
        rounds turn off per step where it measured them slower; cells=False reads none (pack check's own handles)."""
        self.mesh_blob = mesh_blob   # this rank's gcmesh blob (bytes) or None: handed to gc_open, which needs ABI 1.9
        if B is None:
            B = 1 if drafter_weights is not None else 8
        self.h = self.stage = None
        self.note, self.launch_ws, self.pool_tokens, failed = None, 0, pool_tokens, []
        self.stage = PV.stage(pack, trusted=trusted, defer=True, store=store)
        self.cells = (pack, index, trusted) if cells else None
        try:
            while True:
                self._open(weights, B, ctx, contract, sku, pool_blocks, drafter_weights, policy, device, cache_bytes, (numerics, act, kv), plen,
                           price, allow_broken, bucket, seqs, spec)
                if self.spec:
                    self._warm_round()
                    break
                drafter_weights = None   # a retry narrows the target alone's ladder: the pair was left out above (said once)
                top = self.ladder[-1]["ncol"]
                try:
                    self._warm()
                except OutOfMemory as e:
                    # the ladder's first launches need device memory the manifest's resident does not count (local memory, workspace):
                    # the next narrower ladder (never a forced bucket: a gate opens exactly one)
                    nar = [x["ncol"] for x in self.m["buckets"] if x["batch"] and x["role"] == "target" and x["sku"] == self.bucket["sku"] and x["ncol"] < top]
                    if bucket is not None or not nar:
                        raise
                    self._say(f"the {top}-column ladder cannot launch ({e})")
                    self.L.gc_close(self.h)
                    self.h, B = None, max(nar)
                    failed.append(top)
                    continue
                if failed and not self.launch_ws and self.warm_bytes:
                    # the launch memory measured on this narrower ladder: the wider one once more, its KV pool leaving room for it
                    self.launch_ws = self.warm_bytes
                    self._say(f"launch memory measured {self.launch_ws / 1e9:.2f} GB on the {top}-column ladder; retrying the {max(failed)}-column one with room for it")
                    self.L.gc_close(self.h)
                    self.h, B = None, max(failed)
                    continue
                break
        except BaseException:
            self.close()
            raise

    def record(self, pack, arch=None):
        """pack check's passing record of arch (default this handle's) in PACK.check.json ({} when absent, failed or of another manifest)."""
        rec = PV.checks(pack[0] if isinstance(pack, (list, tuple)) else pack, self.stage.manifest_sha256).get(arch or self.bucket["requires"]["arch"])
        return rec if isinstance(rec, dict) and not rec.get("failures") else {}

    def spec_cell(self, t):
        """pack check's spec cell {b, on_tok_s, off_tok_s} of pair target bucket t on its arch: a passing record's, else the verified
        index entry's of this manifest and arch; None without one or when this handle reads no cells. O(index entries)."""
        if not self.cells:
            return None
        pack, index, trusted = self.cells
        c = (self.record(pack, t["requires"]["arch"]).get("spec") or {}).get(t["id"])
        if c is None and index:
            ix, _ = I.verify(PV.read_capped(os.path.join(index, "index.json")), PV.read_capped(os.path.join(index, "index.sig"), sign.MAX_SIG),
                             trusted=trusted)
            c = next(((e.get("spec") or {}).get(t["id"]) for e in ix["entries"]
                      if e["manifest_sha256"] == self.stage.manifest_sha256 and e["arch"] == t["requires"]["arch"]), None)
        return c

    def _open(self, weights, B, ctx, contract, sku, pool_blocks, drafter_weights, policy, device, cache_bytes, req, plen=None, price=None, allow_broken=False, bucket=None, seqs=None, spec=None):
        lim = PS.ctx_limit(self.stage.manifest, ctx)       # a model limit refuses a longer context before anything loads
        self.device = device
        self.spec = drafter_weights is not None
        self.spec_name, self.spec_note = None, None
        ws = [weights] if isinstance(weights, str) else list(weights)
        dws = None if drafter_weights is None else [drafter_weights] if isinstance(drafter_weights, str) else list(drafter_weights)
        free, hf, got = PF.device_free(device), PF.host_free(), {}

        def pick(m, dev):
            nonlocal B
            want = PS.wanted(*req, single=B == 1)
            if self.spec:
                # the pack's strategies in preference order (narrowest fitting lanes, then the most tokens/s pack check measured at this
                # many sequences; manifest order on ties)
                why, cells = [], {}
                pairs = [p for p in PS.spec_pairs(m, sku=sku, dev=dev, contract=contract, ctx=ctx, want=want) if bucket in (None, p[0]["id"]) and spec in (None, p[3])]

                def rate(p):
                    try:
                        cells[p[0]["id"]] = self.spec_cell(p[0])
                        return -cell_rate(cells[p[0]["id"]], min(B, PS.lanes(p[0])))
                    except (ValueError, KeyError, TypeError, AttributeError, OSError, PM.PackError, I.IndexError_):
                        return 0
                pairs.sort(key=lambda p: (PS.lanes(p[0]), rate(p)))
                for t, d, pol, name in pairs:
                    try:
                        PM.need(B <= PS.lanes(t), f"the pair serves {PS.lanes(t)} stream(s), {B} lanes asked")
                        pb, res = PF.fit([t, d], cache_bytes, free, pool_blocks, self.launch_ws + PF.overhead(m, t["sku"]), t["id"], tokens=self.pool_tokens, host_free=hf)
                    except PM.PackError as e:
                        why.append(f"{name}: {e}")
                        continue
                    n = min(seqs or PS.lanes(t), PS.lanes(t))   # the concurrency served: the caller's pin, else the pair's lanes
                    try:
                        cell = cells[t["id"]] if t["id"] in cells else self.spec_cell(t)
                        alone = bucket is None and rounds_off(cell, n) == frozenset(range(1, n + 1))   # the pair slower at every count served
                    except (ValueError, KeyError, TypeError, AttributeError, OSError, PM.PackError, I.IndexError_) as e:
                        self._say(f"the spec cell of {t['id']} is ignored: {e}")
                        cell, alone = None, False
                    if alone:   # its decode without rounds is proved equal to its target alone's, which then serves the n sequences
                        self.spec, self.spec_note = False, f"speculative pair {name} off: pack check measured it faster without rounds at every count up to {n} sequences; its target alone serves them"
                        B, want = n, PS.wanted(*req, single=n == 1)
                        break
                    self.spec_name = name
                    got.update(ids=[t["id"], d["id"]], pol=pol, lad=[t], pf=None, fit=(pb, res), cell=cell, priced=[t, d])
                    return t, [t, d], t
                else:
                    PM.need(bucket is None and spec is None, f"no pair {spec or f'of target {bucket}'} opens: " + ("; ".join(why) or "the pack has none for this device"))
                    self.spec, self.spec_note = False, "speculative decoding off: " + ("; ".join(why) or "the pack has no pair for this device")
            if bucket is not None:
                lad, pf = forced(m, dev, bucket)
                PF.fit(lad + ([pf] if pf else []), cache_bytes, free, pool_blocks, self.launch_ws + PF.overhead(m, lad[0]["sku"]), lad[0]["id"], tokens=self.pool_tokens, host_free=hf)
                load = lad + ([pf] if pf else [])
                got.update(ids=[x["id"] for x in load], pol=None, lad=lad, pf=pf)
                return (pf or lad[-1]), load, lad[-1]
            # one sequence: the pack's single stream bucket when it has one (a token a launch, its own numerics contract);
            # else, and for B > 1, the smallest batch bucket
            PS.need_bucket(m, sku, want, f"numerics={req[0]} act={req[1]} kv={req[2]} for {B} sequence(s)")

            def at(cx, w):
                b = (w == 1 and PS.single_stream(m, sku=sku, dev=dev, contract=contract, ctx=cx, want=want)) or \
                    PS.select(m, sku=sku, dev=dev, contract=contract, B=max(w, 2), ctx=cx, want=want)
                if w == 1:
                    b = PS.with_prefill(m, b, sku=sku, dev=dev, contract=contract, ctx=cx, want=want)
                return b, PS.ladder(m, b), PS.prefill(m, b, plen)   # prefill: a prompt chunk of W tokens a launch (ignored on a paged pack)
            # the requested batch, then the narrower batch buckets: the widest whose weights, slots, pool, scratch and host rows fit is opened
            widths = [B] + sorted({x["ncol"] for x in m["buckets"] if x["batch"] and x["role"] == "target" and 1 < x["ncol"] < B}, reverse=True)
            b, lad, pf = PF.open_fit(at, m, ctx, lambda bl: PF.fit(bl, cache_bytes, free, pool_blocks, self.launch_ws + PF.overhead(m, bl[0]["sku"]), bl[0]["id"], tokens=self.pool_tokens, host_free=hf), widths)
            load = lad + ([pf] if pf else [])
            got.update(ids=[x["id"] for x in load], pol=None, lad=lad, pf=pf)
            return b, load, lad[-1]

        br = PB.open_branch(self.stage, ws, pick, drafter_files=dws, sku=sku, ordinal=device, price=price, allow_broken=allow_broken)
        m, b, lad, pf, ids, pol = br.m, br.bucket, got["lad"], got["pf"], got["ids"], got["pol"]
        self.m, self.bucket, self.ladder, self.pf = m, b, lad, pf
        if (b.get("spec_caps") or {}).get("checkpoints") == "none":
            cache_bytes = 0   # a bucket that declares no checkpoints gets no snapshot pages: nothing restores its state
        if self.spec_note:
            self._say(self.spec_note)
        pol_s = (policy or self._policy(pol)) if self.spec else None
        if pol_s and "accept=" not in pol_s and (b.get("spec_caps") or {}).get("default_accept") == "rejection":
            pol_s += ",accept=rejection"   # a tolerance pair's own declaration: no env var or flag needed to turn it on
        priced = got.get("priced") or lad + ([pf] if pf else [])
        state_pages = PF.cache_pages(priced, cache_bytes)   # the byte budget as the pages the runtime opens; one slot of bytes each
        if self.spec:
            pool_blocks, self.resident = got["fit"]
        else:   # weights, slots and the smallest pool must fit the device; no pool_blocks: the largest that fits
            pool_blocks, self.resident = PF.fit(lad + ([pf] if pf else []), cache_bytes, free, pool_blocks, self.launch_ws + PF.overhead(m, b["sku"]), b["id"], tokens=self.pool_tokens, host_free=hf)
        self.loaded = [x for x in m["buckets"] if x["id"] in ids]
        hb = PF.host_fit(self.loaded, hf, b["id"])
        libpath = br.lib
        self.L = GA.bind(libpath)
        paths = ws + ([None] + dws if self.spec and dws else [])     # groups: the target's files, a NULL, a drafter's (the runtime finds tensors by name)
        keep = [GA.arr(C.c_char_p, [None if w is None else os.fsencode(w) for w in paths]), GA.arr(C.c_char_p, [i.encode() for i in ids])]
        blob = C.create_string_buffer(self.mesh_blob, len(self.mesh_blob)) if self.mesh_blob else None
        if blob and self.L.gc_abi_version() & 0xFFFF < 9:   # 1.8 reads the blob but loads whole weights: a rank must hold its slice only
            raise PM.PackError("this runtime speaks gc.h < 1.9: it cannot slice a rank's weights by the pack's plan (gc_open_params.mesh), so it cannot open a mesh rank")
        p = GA.OpenParams(C.sizeof(GA.OpenParams) if blob else GA.OPEN_PARAMS_17, GA.OPEN_NO_CHECK | (GA.OPEN_SPEC if self.spec else 0), os.fsencode(self.stage.dir),
                       keep[0], len(paths), device, keep[1], len(ids), pool_blocks or 0,
                       pol_s.encode() if pol_s else None, None, state_pages,
                       C.cast(blob, C.c_void_p) if blob else None, len(self.mesh_blob) if blob else 0)
        h = C.c_void_p()
        rc = self.L.gc_open(C.byref(p), C.byref(h))
        if rc:
            raise PM.PackError(f"gc_open {rc}: {(self.L.gc_last_error(None) or b'').decode()}")
        self.h = h.value
        lo = GA.Layout(size=C.sizeof(GA.Layout))
        self._ck(self.L.gc_layout_get(h, C.byref(lo)))
        self.layout = lo
        self.paged = bool(lo.flags & GA.L_PAGED)
        self.cache_unit = PF.cache_unit(priced)   # (slot bytes, block bytes): what the engine's one eviction ranking weighs
        self.state_pages = lo.state_pages   # snapshot pages: ids num_blocks ..., only copy_blocks addresses them
        self.bounded = bool(lo.flags & GA.L_BOUNDED)   # window ring or recurrent state in the sequence's slot: a prefix is not shareable by block
        GA.declared(lo, self.loaded, self.paged, hb, PM.semver(m["abi"])[1], self.L.gc_abi_version() & 0xFFFF)
        self.host_bytes = lo.host_bytes
        restore = (b.get("spec_caps") or {}).get("state_restore") is True   # a pair whose pack declares snapshot restore keeps a prefix cache
        self.prefix_cache = (not self.spec or restore) and ((self.paged and not self.bounded) or self.state_pages > 0)
        self.vocab_size, self.max_seqs, self.max_len, self.feat_width = lo.vocab, lo.max_seqs, lo.max_ctx, lo.feat_width
        self.geometry = KVGeometry(lo.block_size, lo.num_blocks,   # past gc.h's enum: the attn row's format
                                   GA.KV_DTYPE.get(lo.kv_dtype) or next((g["format"] for b in self.loaded if b["role"] == "target"
                                                                      for g in PM.state_groups(b) if g.get("attn")), "f16"))
        self.max_cols = lo.max_cols
        self.device_argmax = bool(lo.flags & GA.L_DEVICE_ARGMAX)
        self.device_sample = bool(lo.flags & GA.L_DEVICE_SAMPLE)
        self.device_bitmask = bool(lo.flags & GA.L_DEVICE_BITMASK)
        self.device_params = frozenset(k for bit, ks in GA.DEVICE_PARAMS if lo.flags & bit for k in ks)
        self.media_image = bool(lo.flags & GA.L_MEDIA_IMAGE) and hasattr(self.L, "gc_encode_media")
        self.logprobs_out = {}   # sid -> (log-probability, top [(token, log-probability)]) of its GC_W_LOGPROBS row in the last step unpacked
        self.async_step = bool(lo.flags & GA.L_ASYNC) and hasattr(self.L, "gc_step_begin") and hasattr(self.L, "gc_step_wait")
        self.spec_prev_token = bool(self.async_step and self.spec and (b.get("spec_caps") or {}).get("prev_token"))
        self.flat_batch = bool(lo.flags & GA.L_FLAT)
        self.graph_buckets = tuple(int(lo.graph_buckets[i]) for i in range(min(int(lo.n_graph_buckets), 16)) if lo.graph_buckets[i])
        self.spec_width, self.host_rows = 0, False
        if lo.flags & GA.L_SPEC:
            self.spec_width = lo.spec_width
            self.host_rows = True   # gc.h: GC_S_HOST_LOGITS serves any plain item; rt.cu refuses only a round in such a step
            self.max_len = lo.max_ctx - 2 * lo.spec_width - 2
        if lim:
            self.max_len, self.limit = min(self.max_len, lim[0]), lim   # the engine refuses longer sequences (max_model_len)
        self.spec_caps = caps_of_bucket(b, dict(kind=pol["kind"]) if self.spec else None)
        # a pair's acceptance rules a request may pick, its default first: every declared one where the runtime reads GC_W_REJECT per item
        # (1.4), else the one its open policy fixes
        sc, per_item = b.get("spec_caps") or {}, (self.L.gc_abi_version() & 0xFFFF) >= 4
        pa = re.search(r"accept=(\w+)", pol_s or "")
        dflt = pa[1] if pa else sc.get("default_accept") or "exact"   # an open policy that fixes the rule outranks the pack's default
        self.accepts = (dflt,) + tuple(a for a in sc.get("accept") or () if per_item and a != dflt) if self.spec else None
        self.reject_bit = GA.W_REJECT if per_item else 0
        self.numerics = numerics_of(m, b)
        self.prefill_rows, self.prefill_invariant = pf and pf["prefill"], PM.prefill_invariant(b)   # the scheduler's canonical prefill schedule
        self.stats = dict(steps=0)
        self.spec_off = rounds_off(got.get("cell"), self.max_seqs) if self.spec else frozenset()   # validated by the pick above
        if self.spec_off:
            self._say(f"speculative rounds off at {sorted(self.spec_off)} active sequences: faster without them, as pack check measured")
        self._init_bufs()

    @property
    def caps(self):
        """The Backend port's Caps, from this handle's layout and bucket (read live: pack check turns device sampling off on an open handle)."""
        return Caps(**self.spec_caps, commit=True, paged=self.paged, bounded=self.bounded, state_pages=self.state_pages, cache_unit=self.cache_unit or (1, 1),
                    prefix_cache=self.prefix_cache, max_len=self.max_len, max_cols=self.max_cols, prefill_rows=self.prefill_rows,
                    prefill_invariant=self.prefill_invariant, spec_width=self.spec_width, spec_prev_token=self.spec_prev_token,
                    host_rows=self.host_rows, accepts=self.accepts or ("exact",), spec_off=self.spec_off, device_sample=self.device_sample,
                    device_bitmask=self.device_bitmask, device_params=self.device_params, async_step=self.async_step,
                    graph_buckets=self.graph_buckets, numerics=self.numerics)

    def encode_media(self, grid, patches):
        """gc.h 1.6: float16 rows [sum of t * h * w / merge^2, rows_dim * (1 + deepstack)] of items with grid [n, 3] (t, h, w) and
        float32 patches [sum of t * h * w, patch_dim], in item order."""
        g, p = np.ascontiguousarray(grid, np.uint32), np.ascontiguousarray(patches, np.float32)
        rows = np.empty((len(p), self.layout.rows_dim * (1 + self.layout.deepstack)), np.float16)   # merge >= 1: at most a row a patch
        i = GA.MediaIn(C.sizeof(GA.MediaIn), len(g), p.shape[1], 0, g.ctypes.data_as(GA._P_U32), p.ctypes.data_as(GA._P_F32))
        o = GA.MediaOut(C.sizeof(GA.MediaOut), 0, rows.ctypes.data, len(rows))
        self._ck(self.L.gc_encode_media(self.h, C.byref(i), C.byref(o)))
        return rows[:o.n_rows]

    def _init_bufs(self):
        self._slots = (GA._StepBuf(), GA._StepBuf())
        self._slot_i = 0
        self._blk_cache = {}
        self._bm_words = (self.vocab_size + 31) // 32

    @staticmethod
    def _policy(pol):
        kw = ",".join(f"{k}={v}" for k, v in pol.items() if k != "kind")
        return f"ar:{pol['K']}" if pol["kind"] == "ar" else f"{pol['kind']}:{kw}"

    def _ck(self, rc):
        if rc < 0:
            why = (self.L.gc_last_error(self.h) or b'').decode()
            if rc == GA.E_DEVICE and "out of memory" in why:
                raise OutOfMemory(f"gc call failed ({rc}): {why}")
            if rc == GA.E_DEVICE:   # any other device failure (a CUDA fault) may be sticky: the handle is not trusted again
                raise DeviceFault(f"gc call failed ({rc}): {why}")
            raise RuntimeError(f"gc call failed ({rc}): {why}")

    def _say(self, note):
        self.note = note
        print(f"goethe-engine: {note}", file=sys.stderr, flush=True)

    def _warm(self):
        """One step of every loaded bucket at the first and at the last positions of the context (k one-token sequences per ladder width
        k; a 2-token prompt through a loaded prefill chain), so a launch that cannot get its device memory (local memory, workspace: not
        in the manifest's resident; a long-position step variant) fails at open, not on a request. warm_bytes: the memory they took.
        Only an out-of-memory refusal counts at the last positions (a runtime may refuse a fresh sequence there for other reasons)."""
        f0, n, L = PF.device_free(self.device), min(self.max_seqs, self.geometry.num_blocks), self.layout.max_ctx
        bs, nb = self.geometry.block_size, self.geometry.num_blocks
        full = list(range(min(nb, -(-L // bs))))              # one context's block table, shared: the rows are scratch
        blocks = (lambda i: full) if self.paged else (lambda i: [i])
        for pos in (0, L - 3):
            steps = [[W(i + 1, [0], pos, blocks(i), 1) for i in range(min(k, n))] for k in sorted({x["ncol"] for x in self.ladder})]
            if self.pf:
                steps.append([W(1, [0, 0], pos, blocks(0), 1)])
            for ws in steps:
                try:
                    self.step(ws)
                except RuntimeError:
                    if not pos:
                        raise
                finally:
                    for w in ws:
                        try:
                            self.release(w.sid)
                        except (RuntimeError, OutOfMemory):
                            pass
        f1 = PF.device_free(self.device)
        self.warm_bytes = f0 - f1 if f0 is not None and f1 is not None else None
        self.stats["steps"] = 0

    def _warm_round(self):
        """A pair's first rounds at open, as the engine sends them (a 2-token prefill, then a greedy round and, where the runtime samples
        on the device, a sampled one), for one sequence and for every lane, then released: a fresh process's first request no longer
        pays the rounds' first launches, and nothing reaches a request or the step count. O(1) steps."""
        nb, bs = self.geometry.num_blocks, self.geometry.block_size
        full = list(range(min(nb, -(-self.layout.max_ctx // bs))))   # one context's block table, shared: the rows are scratch
        for k in sorted({1, min(self.max_seqs, nb)}):
            ws = [W(i + 1, [0, 0], 0, full if self.paged else [i], 1, greedy=True) for i in range(k)]
            try:
                out = self.step(ws)
                for samp in (False, True)[:1 + self.device_sample]:
                    ws = [W(w.sid, [t[-1]], w.pos + len(w.tokens) - 1 + len(t), w.blocks, 1, greedy=not samp, spec=True, sample=samp, temperature=float(samp))
                          for w, t in zip(ws, out)]
                    out = self.step(ws)
            finally:
                for w in ws:
                    self.release(w.sid)
        self.stats["steps"] = 0

    def _can_dev_tok(self, work):
        da = getattr(self, "device_argmax", False)
        ds = getattr(self, "device_sample", False)
        db = getattr(self, "device_bitmask", False)
        any_want = False
        for w in work:
            if not w.want:
                continue
            any_want = True
            if w.bitmask is not None and not db:
                return False
            if w.greedy and w.bitmask is None:
                if not da:
                    return False
            elif w.sample:
                if w.temperature > 0:
                    if not ds:
                        return False
                elif not da:
                    return False
            else:
                return False
        return True if any_want else da

    def _item_flags(self, w, dev_tok):
        fl = (GA.W_SPEC if w.spec else 0) | (GA.W_FEATS if w.feats else 0) | (GA.W_PREV_TOKEN if w.prev_token else 0)
        if w.media is not None:
            fl |= (GA.W_ROWS if w.media[1] is not None else 0) | (GA.W_POSITIONS if w.media[2] is not None else 0)
        if not dev_tok:
            return fl
        if not w.want or (w.greedy and w.bitmask is None):
            return fl | GA.W_GREEDY
        fl |= GA.W_SAMPLE | (self.reject_bit if w.reject else 0) if w.temperature > 0 else GA.W_GREEDY
        if w.bitmask is not None:
            fl |= GA.W_BITMASK
        e = w.edits
        if e is not None:
            fl |= (GA.W_EDITS if e[0] or e[1] != 1 or e[2] or e[3] or e[5] else 0) | (GA.W_LOGPROBS if e[6] is not None else 0)
        return fl

    def _pack_flat(self, slot, work, dev_tok, pad_cols):
        n, spec_w = len(work), self.layout.spec_width
        if n > slot.f_seq_cap:
            slot.grow_flat_seqs(n)
        sids, flags, pos, want = slot.f_sids, slot.f_flags, slot.f_pos, slot.f_want
        tok_off = slot.f_tok_off
        total_toks = rows = nf = 0
        has_par = has_samp = has_bm = False
        for i, w in enumerate(work):
            sids[i] = w.sid
            fl = self._item_flags(w, dev_tok)
            flags[i] = fl
            pos[i] = w.pos
            wi = w.want
            want[i] = wi
            tok_off[i] = total_toks
            nt = len(w.tokens)
            total_toks += nt
            if w.parents is not None:
                has_par = True
            if fl & GA.W_SAMPLE:
                has_samp = True
            if fl & GA.W_BITMASK:
                has_bm = True
            rows += (spec_w if dev_tok and w.spec and spec_w > wi else wi)
            if w.feats:
                nf += nt
        tok_off[n] = total_toks
        if total_toks > slot.f_tok_cap:
            slot.grow_flat_toks(total_toks)
        f_toks = slot.f_tokens
        if total_toks == n and not has_par:
            for i, w in enumerate(work):
                f_toks[i] = w.tokens[0]
        else:
            f_par = slot.f_parents
            off = 0
            for w in work:
                toks = w.tokens
                nt = len(toks)
                if nt == 1:
                    f_toks[off] = toks[0]
                elif nt <= 16:
                    f_toks[off:off + nt] = toks
                else:
                    ar = array.array(GA._I32, toks)
                    C.memmove(C.addressof(f_toks) + off * 4, ar.buffer_info()[0], nt * 4)
                if has_par:
                    par = w.parents
                    if par is None:
                        for j in range(nt):
                            f_par[off + j] = j - 1
                    else:
                        f_par[off:off + nt] = par
                off += nt
        fl = slot.flat
        fl.n_seqs, fl.total_tokens = n, total_toks
        fl.parents = slot.f_parents if has_par else None
        if self.paged:
            key = tuple((w.sid, w.blocks_ver) for w in work) if all(w.blocks_ver >= 0 for w in work) else None
            if key is None or key != slot.blk_key:
                total_blks = sum(len(w.blocks) for w in work)
                if total_blks > slot.f_blk_cap:
                    slot.grow_flat_blks(total_blks)
                blk_off, f_blks = slot.f_blk_off, slot.f_blocks
                boff = 0
                for i, w in enumerate(work):
                    blk_off[i] = boff
                    blks = w.blocks
                    nb = len(blks)
                    if nb:
                        if nb <= 16:
                            f_blks[boff:boff + nb] = blks
                        else:
                            ar = array.array(GA._U32, blks)
                            C.memmove(C.addressof(f_blks) + boff * 4, ar.buffer_info()[0], nb * 4)
                        boff += nb
                blk_off[n] = boff
                fl.total_blocks = boff
                fl.blk_offsets, fl.blocks = blk_off, f_blks if boff else None
                slot.blk_key = key
        else:
            fl.total_blocks, fl.blk_offsets, fl.blocks = 0, None, None
        if has_samp:
            ft, fp, fk, fsd, fsi = slot.f_temp, slot.f_top_p, slot.f_top_k, slot.f_seed, slot.f_step_idx
            for i, w in enumerate(work):
                ft[i] = w.temperature
                fp[i] = w.top_p
                fk[i] = w.top_k
                fsd[i] = w.seed & 0xFFFFFFFFFFFFFFFF
                fsi[i] = w.step_idx & 0xFFFFFFFFFFFFFFFF
            fl.temperature, fl.top_p, fl.top_k, fl.seed, fl.step_idx = ft, fp, fk, fsd, fsi
        else:
            fl.temperature = fl.top_p = fl.top_k = fl.seed = fl.step_idx = None
        if has_bm:
            bw = self._bm_words
            if slot.bm_buf is None or slot.bm_buf.shape != (rows, bw):
                slot.bm_buf = np.empty((rows, bw), np.uint32)
            bm_buf = slot.bm_buf
            r0 = 0
            for w in work:
                wi = w.want
                if wi and w.bitmask is not None:
                    bm_buf[r0:r0 + wi] = np.ascontiguousarray(w.bitmask, dtype=np.uint32)
                r0 += wi
            fl.bitmask_words = bw
            fl.bitmasks = bm_buf.ctypes.data_as(GA._P_U32)
        else:
            fl.bitmask_words, fl.bitmasks = 0, None
        if dev_tok and self.spec and spec_w > rows:
            rows = spec_w
        sin = slot.sin
        sin.flags = (0 if dev_tok else GA.S_HOST_LOGITS) | GA.S_FLAT
        sin.n_work = n
        sin.pad_cols = pad_cols
        sin.flat = slot.flat_ref
        return rows, nf

    def _pack_work(self, slot, work, dev_tok, pad_cols):
        n, spec_w = len(work), self.layout.spec_width
        if n > slot.ws_cap:
            slot.grow_ws(n)
        ws, tok_in, par_in, has_par = slot.wi, slot.tok_in, slot.par_in, slot.has_par
        blk_cache = self._blk_cache
        if len(blk_cache) > max(self.max_seqs * 2, 128):
            blk_cache.clear()
        slot.bm_keep.clear()
        bw = self._bm_words
        rows = nf = 0
        for i, w in enumerate(work):
            wi = ws[i]
            fl = self._item_flags(w, dev_tok)
            wi.flags = fl
            wi.sid = w.sid
            wi.pos = w.pos
            toks = w.tokens
            nt = len(toks)
            wi.n_tokens = nt
            tb = tok_in[i]
            if nt == 1:
                tb[0] = toks[0]
            else:
                if nt > len(tb):
                    tb = (C.c_int32 * nt)()
                    tok_in[i] = tb
                    wi.tokens = tb
                if nt <= 16:
                    tb[:nt] = toks
                else:
                    ar = array.array(GA._I32, toks)
                    C.memmove(tb, ar.buffer_info()[0], nt * 4)
            par = w.parents
            if par is None:
                if has_par[i]:
                    wi.parents = None
                    has_par[i] = False
            else:
                pb = par_in[i]
                np_ = len(par)
                if pb is None or np_ > len(pb):
                    pb = (C.c_int32 * max(np_, 16))()
                    par_in[i] = pb
                pb[:np_] = par
                wi.parents = pb
                has_par[i] = True
            blks = w.blocks
            nb = len(blks)
            wi.n_blocks = nb
            if nb:
                bv = w.blocks_ver
                ent = blk_cache.get(w.sid)
                if ent is not None and ((bv >= 0 and ent[0] == bv) or (bv < 0 and type(blks) is list and ent[1] == blks)):
                    wi.blocks = ent[3]
                else:
                    ar = array.array(GA._U32, blks)
                    ptr = C.cast(ar.buffer_info()[0], GA._P_U32)
                    blk_cache[w.sid] = (bv, None if bv >= 0 else list(blks), ar, ptr)
                    wi.blocks = ptr
            else:
                wi.blocks = None
            want = w.want
            wi.want = want
            if fl & GA.W_SAMPLE:
                wi.temperature, wi.top_p, wi.top_k = w.temperature, w.top_p, w.top_k
                wi.seed, wi.step_idx = w.seed & 0xFFFFFFFFFFFFFFFF, w.step_idx & 0xFFFFFFFFFFFFFFFF
            if fl & GA.W_BITMASK:
                bm = np.ascontiguousarray(w.bitmask, dtype=np.uint32)
                slot.bm_keep.append(bm)
                wi.bitmask_words, wi.bitmask = bw, bm.ctypes.data_as(GA._P_U32)
            else:
                wi.bitmask_words, wi.bitmask = 0, None
            if fl & GA.W_EDITS:   # O(distinct tokens + biases) per item
                e = w.edits
                wi.min_p, wi.repetition_penalty, wi.presence_penalty, wi.frequency_penalty = e[:4]
                ct, b = e[4], e[5]
                keep = ((C.c_int32 * len(ct))(*ct), (C.c_uint32 * len(ct))(*ct.values()), (C.c_int32 * len(b))(*(t for t, _ in b)),
                        (C.c_float * len(b))(*(x for _, x in b)))
                wi.n_counts, wi.n_bias = len(ct), len(b)
                wi.count_tokens, wi.counts, wi.bias_tokens, wi.bias = keep
                slot.bm_keep.append(keep)
            if fl & GA.W_LOGPROBS:
                wi.logprobs = w.edits[6]
                slot.lp_rows.append((w.sid, rows, w.edits[6]))
            md = w.media
            wi.rope_delta = md[3] if md else 0
            if fl & (GA.W_ROWS | GA.W_POSITIONS):   # O(rows + positions) per item
                at, rs, ps = (None if x is None else np.ascontiguousarray(x, t) for x, t in zip(md, (np.uint32, np.float16, np.int32)))
                slot.bm_keep.append((at, rs, ps))
                wi.n_rows, wi.row_at, wi.rows = (len(at), at.ctypes.data_as(GA._P_U32), rs.ctypes.data) if rs is not None else (0, None, None)
                wi.positions = ps.ctypes.data_as(GA._P_I32) if ps is not None else None
            rows += (spec_w if dev_tok and w.spec and spec_w > want else want)
            if w.feats:
                nf += nt
        if dev_tok and self.spec and spec_w > rows:
            rows = spec_w   # a pair handle wants room for a whole round on every step, a prompt chunk included
        sin = slot.sin
        sin.flags = 0 if dev_tok else GA.S_HOST_LOGITS
        sin.n_work = n
        sin.pad_cols = pad_cols
        sin.flat = None
        return rows, nf

    def _pack_out(self, slot, n, dev_tok, rows, nf):
        out = slot.out
        out.n_rows = 0
        lg = ft = None
        if dev_tok:
            need_tok = rows if rows > 0 else 1
            if need_tok > slot.tok_cap:
                cap = max(need_tok, slot.tok_cap * 2, 16)
                slot.tok_out = (C.c_int32 * cap)()
                slot.tok_cap = cap
                out.tokens = slot.tok_out
            out.tokens_cap = rows
            out.logits, out.logits_cap = None, 0
        else:
            out.tokens_cap = 0
            if slot.lg is not None and slot.lg.shape[0] >= rows and sys.getrefcount(slot.lg) == 2:
                lg = slot.lg
            else:
                lg = np.empty((rows, self.vocab_size), np.float32)
                slot.lg = lg
            out.logits, out.logits_cap = lg.ctypes.data, rows * self.vocab_size
        if nf:
            ft = np.empty((nf, self.feat_width), np.float32)
            out.feats, out.feats_cap = ft.ctypes.data, ft.size
        else:
            out.feats, out.feats_cap = None, 0
        lp = None
        if dev_tok and slot.lp_rows:
            lp = np.empty((rows, 1 + GA.LOGPROBS_MAX), np.float32), np.empty((rows, GA.LOGPROBS_MAX), np.int32)
            out.logprobs, out.logprob_tokens, out.logprobs_cap = lp[0].ctypes.data, lp[1].ctypes.data, rows
        else:
            out.logprobs, out.logprob_tokens, out.logprobs_cap = None, None, 0
        slot.meta = (n, dev_tok, nf, lg, ft, lp)

    def _pack_one(self, slot, w, pad_cols):
        # Fast O(1) path for single-sequence greedy/spec steps (avoids dict churn & loops, <5us/round).
        if slot.ws_cap < 1:
            slot.grow_ws(1)
        wi = slot.wi[0]
        wi.sid = w.sid
        wi.flags = (GA.W_SPEC if w.spec else 0) | (GA.W_PREV_TOKEN if w.prev_token else 0) | GA.W_GREEDY
        wi.pos = w.pos
        wi.n_tokens = 1
        slot.tok_in[0][0] = w.tokens[0]
        if slot.has_par[0]:
            wi.parents = None
            slot.has_par[0] = False
        blks = w.blocks
        nb = len(blks) if self.paged else 0
        wi.n_blocks = nb
        if nb:
            bv = w.blocks_ver
            if bv >= 0 and slot.one_sid == w.sid and slot.one_bv == bv:
                wi.blocks = slot.one_blks
            else:
                ar = array.array(GA._U32, blks)
                ptr = C.cast(ar.buffer_info()[0], GA._P_U32)
                slot.one_sid, slot.one_bv, slot.one_ar, slot.one_blks = w.sid, bv, ar, ptr
                wi.blocks = ptr
        else:
            wi.blocks = None
        wi.want = w.want
        wi.bitmask_words, wi.bitmask, wi.rope_delta = 0, None, 0   # this struct also packs work items: no delta left from one
        spec_w = self.layout.spec_width
        rows = spec_w if (self.spec and spec_w > w.want) else w.want
        sin = slot.sin
        sin.flags = 0
        sin.n_work = 1
        sin.pad_cols = pad_cols
        sin.flat = None
        return rows, 0

    def _pack(self, slot, work, pad_cols=0):
        dev_tok, slot.lp_rows = self._can_dev_tok(work), []   # (sid, row, n) of each GC_W_LOGPROBS item
        if (dev_tok and len(work) == 1 and work[0].parents is None and not work[0].feats and work[0].media is None
                and work[0].bitmask is None and not work[0].sample and len(work[0].tokens) == 1):
            rows, nf = self._pack_one(slot, work[0], pad_cols)
        else:
            use_flat = (getattr(self, "flat_batch", False) and (len(work) > 1 or not getattr(self, "spec", False))
                        and not (dev_tok and any(w.edits is not None for w in work))
                        and all(w.media is None for w in work))   # 1.5 and 1.6 fields have no flat form
            rows, nf = (self._pack_flat if use_flat else self._pack_work)(slot, work, dev_tok, pad_cols)
        self._pack_out(slot, len(work), dev_tok, rows, nf)
        return dev_tok

    def _unpack(self, slot):
        n, dev_tok, nf, lg, ft, lp = slot.meta
        slot.meta = None
        if lp is not None:
            v, ids = lp
            self.logprobs_out = {sid: (float(v[r, 0]), [(int(ids[r, i]), float(v[r, 1 + i])) for i in range(k)]) for sid, r, k in slot.lp_rows}
        if dev_tok:
            counts, tok = slot.counts, slot.tok_out
            if n == 1:
                c0 = counts[0]
                res = [[tok[0]] if c0 == 1 else tok[:c0]]
            else:
                res, o = [], 0
                for i in range(n):
                    c = counts[i]
                    res.append([tok[o]] if c == 1 else tok[o:o + c])
                    o += c
        else:
            nr = slot.out.n_rows
            res = lg if nr == lg.shape[0] else lg[:nr]
        return (res, ft) if nf else res

    def bind_thread(self):
        """Pin this handle to the calling thread (data parallel: one thread per replica; the runtime sets its device per ABI entry only if
        each handle is driven from one thread, see REPORT). Later ABI calls from another thread fail."""
        self._thread = threading.get_ident()

    def _own(self):
        t = getattr(self, "_thread", None)
        assert t is None or t == threading.get_ident(), "a replica's handle is driven from its own thread only"

    def step(self, work, pad_cols=0):
        self._own()
        if not hasattr(self, "_slots"):
            self._init_bufs()
        slot = self._slots[0]
        self._pack(slot, work, pad_cols)
        self._ck(self.L.gc_step(self.h, slot.sin_ref, slot.out_ref))
        self.stats["steps"] += 1
        return self._unpack(slot)

    def step_begin(self, work, pad_cols=0):
        """ABI 1.3 GC_L_ASYNC: enqueue step on the handle's FIFO queue (depth <= 2) and return slot token."""
        self._own()
        if not hasattr(self, "_slots"):
            self._init_bufs()
        self._slot_i ^= 1
        slot = self._slots[self._slot_i]
        if slot.in_flight:
            raise RuntimeError("async step queue full (>2 in flight)")
        dev_tok = self._pack(slot, work, pad_cols)
        self._ck(self.L.gc_step_begin(self.h, slot.sin_ref, slot.out_ref))
        slot.in_flight = True
        return (slot, dev_tok)

    def step_wait(self, handle):
        """ABI 1.3 GC_L_ASYNC: wait for the oldest in-flight step and unpack its output."""
        self._own()
        slot, _ = handle
        try:
            self._ck(self.L.gc_step_wait(self.h, slot.out_ref))
        finally:
            slot.in_flight = False
        self.stats["steps"] += 1
        return self._unpack(slot)

    def warm_buckets(self, max_cols=None, dummy_block=0):
        """Warm each advertised graph_bucket rung once so graphs are captured before live traffic."""
        buckets = self.graph_buckets
        if not buckets:
            return
        lim = min(max_cols, self.layout.max_cols) if max_cols else self.layout.max_cols
        sid = (1 << 63) - 1
        blks = [dummy_block] if self.paged else []
        try:
            for rung in buckets:
                if rung <= lim:
                    self.step([W(sid, [0], 0, blks, 1, greedy=True)], pad_cols=rung)
        finally:
            self.release(sid)

    def commit(self, sid, base, path):
        self._own()
        self._ck(self.L.gc_commit(self.h, sid, base, GA.arr(C.c_uint32, path), len(path)))

    def save_state(self, sid, snap):
        self._own()
        self._ck(self.L.gc_state_save(self.h, sid, snap))

    def restore_state(self, snap, sid):
        self._own()
        self._ck(self.L.gc_state_restore(self.h, snap, sid))

    def copy_blocks(self, pairs):
        self._own()
        self._ck(self.L.gc_copy_blocks(self.h, GA.arr(C.c_uint32, [s for s, _ in pairs]),
                                       GA.arr(C.c_uint32, [d for _, d in pairs]), len(pairs)))

    def release(self, sid):
        if hasattr(self, "_blk_cache"):
            self._blk_cache.pop(sid, None)
        if hasattr(self, "_slots"):
            for sl in self._slots:
                sl.blk_key = None
                if sl.one_sid == sid:
                    sl.one_sid = sl.one_bv = -1
                    sl.one_ar = sl.one_blks = None
        self._ck(self.L.gc_release(self.h, sid))

    def close(self):
        if hasattr(self, "_slots"):
            if self.h and getattr(self, "async_step", False):
                for sl in self._slots:
                    if sl.in_flight:
                        try:
                            self.L.gc_step_wait(self.h, sl.out_ref)
                        except Exception:
                            pass
                        sl.in_flight = False
            for sl in self._slots:
                sl.lg = sl.ft = sl.bm_buf = None
        if hasattr(self, "_blk_cache"):
            self._blk_cache.clear()
        if self.h:
            self.L.gc_close(self.h)
            self.h = None
        if self.stage:
            self.stage.close()

    __del__ = close
