"""The C ABI of abi/gc.h: its constants, the ctypes mirrors of its structs and the library binding."""
import array
import ctypes as C


from ...pack import manifest as PM


ABI_MAJOR, ABI_MINOR = 1, 0   # 1.1 adds state_pages, 1.2 embed/seq2seq, 1.3 device sample/bitmask/async/flat, 1.4 per-item accept, 1.5 edits,
# 1.6 image rows and rope positions, 1.7 GC_KV_FP4_E4M3_B16, 1.8 the mesh blob of gc_open_params (a mesh rank), 1.9 a mesh open slices weights
OK, E_DEVICE, E_CAPACITY = 0, -4, -7
OPEN_SPEC, OPEN_NO_CHECK = 1, 2
L_PAGED, L_DEVICE_ARGMAX, L_SPEC, L_BOUNDED = 1, 2, 4, 8
L_DEVICE_SAMPLE, L_DEVICE_BITMASK, L_ASYNC, L_FLAT = 1 << 6, 1 << 7, 1 << 8, 1 << 9
W_GREEDY, W_SPEC, W_FEATS, W_SAMPLE, W_BITMASK, W_PREV_TOKEN, W_REJECT, W_EDITS, W_LOGPROBS = 1, 2, 4, 8, 16, 32, 64, 128, 256
W_ROWS, W_POSITIONS, L_MEDIA_IMAGE = 1 << 9, 1 << 10, 1 << 14
DEVICE_PARAMS = ((1 << 10, ("min_p",)), (1 << 11, ("repetition_penalty", "presence_penalty", "frequency_penalty")), (1 << 12, ("logit_bias",)),
                 (1 << 13, ("logprobs",)))   # 1.5 layout bit -> the sampling parameters a token row applies on the device
LOGPROBS_MAX = 20
S_HOST_LOGITS, S_FLAT = 1, 4
KV_DTYPE = {0: "f16", 1: "fp8", 2: "fp4_e4m3_b16"}


def declared(lo, loaded, paged, host=0, minor=0, abi_minor=None):
    """The runtime's layout agrees with what its open buckets declare, else refused: the targets' spec_caps.paged_kv and the K + V rows
    of their state (kv_groups, or state_groups' attn rows: the attention layer count, the heads and head dim), and host bytes within
    the host the open buckets declare (with host > 0, the library must speak gc.h 1.6+ and cover gc_layout.host_bytes). Before minor 6
    a KV dtype this engine knows (never read as another) and one row's element size; from minor 6 the rows' formats are the pack's and
    gc.h's dtype is not read: the paged device rows of every open bucket (drafters too, pack.pool_price) cover kv_bytes; from minor 7 a
    bucket's kv label is the dtype the runtime reports. O(rows)."""
    bs = [b for b in loaded if b["role"] == "target"]
    six = any("state_groups" in b for b in bs)
    PM.need(six or lo.kv_dtype in KV_DTYPE, f"the runtime's KV dtype {lo.kv_dtype} is not one this engine knows {KV_DTYPE} (refused)")
    if host:
        PM.need((abi_minor is None or abi_minor >= 6) and lo.size >= _HOST_END,
               f"its buckets declare {host} host bytes, its runtime (gc.h 1.{abi_minor if abi_minor is not None else '?'}, "
               f"layout {lo.size} B) cannot report host_bytes (needs gc.h 1.6+, refused)")
    PM.need(lo.host_bytes <= host, f"the runtime holds {lo.host_bytes} host bytes, its buckets declare {host} (refused)")
    for b in bs:
        sc = b.get("spec_caps") or {}
        PM.need(sc.get("paged_kv", paged) == paged, f"bucket {b['id']} declares paged_kv {sc.get('paged_kv')}; its runtime's KV is "
               f"{'' if paged else 'not '}paged (refused)")
        PM.need(minor < 7 or b.get("kv") not in PM.KV_AXIS or KV_DTYPE.get(lo.kv_dtype) == b["kv"],
               f"bucket {b['id']} declares kv {b.get('kv')}; its runtime reports KV dtype {KV_DTYPE.get(lo.kv_dtype, lo.kv_dtype)} (refused)")
        if "kv_groups" not in b and "state_groups" not in b:
            continue
        gs = [g for g in PM.state_groups(b) if g.get("attn")]
        n = sum(len(g["layers"]) for g in gs)
        PM.need(n == lo.layers, f"bucket {b['id']}: kv_groups name {n} attention layers, its runtime has {lo.layers} (refused)")
        if "state_groups" in b:
            heads = {(g["attn"]["kv_heads"], g["attn"]["head_dim"]) for g in gs}
            PM.need(not gs or (lo.kv_heads, lo.head_dim) in heads, f"bucket {b['id']}: its attn rows' (kv_heads, head_dim) {sorted(heads)} "
                   f"do not include its runtime's {(lo.kv_heads, lo.head_dim)} (refused)")
            continue
        size = lambda f: PM.KV_BYTES.get(f, f)   # a format this engine does not size compares by name
        got = (lo.kv_heads, lo.head_dim, size(KV_DTYPE[lo.kv_dtype]))
        want = [(g["attn"]["kv_heads"], g["attn"]["head_dim"], size(g["format"])) for g in gs]
        PM.need(len(gs) != 1 or want[0] == got, f"bucket {b['id']}: its kv group (kv_heads, head_dim, element bytes) {want[0]} is not "
               f"its runtime's {got} (refused)")
    if six:
        per, tok = PM.pool_price(loaded)[0], lo.num_blocks * lo.block_size
        PM.need(lo.kv_bytes <= per * tok, f"the runtime's KV pool is {lo.kv_bytes} bytes, its buckets' paged device rows price its {tok} "
               f"tokens at {per * tok} (refused)")


P_ = C.POINTER
_P_I32, _P_U32, _P_U64, _P_F32 = P_(C.c_int32), P_(C.c_uint32), P_(C.c_uint64), P_(C.c_float)
_I32 = "i" if array.array("i").itemsize == 4 else "l"
_U32 = "I" if array.array("I").itemsize == 4 else "L"


class OpenParams(C.Structure):
    _fields_ = [("size", C.c_uint32), ("flags", C.c_uint32), ("pack_dir", C.c_char_p), ("weights", P_(C.c_char_p)),
                ("n_weights", C.c_uint32), ("device", C.c_int32), ("buckets", P_(C.c_char_p)),
                ("n_buckets", C.c_uint32), ("pool_blocks", C.c_uint32), ("spec_policy", C.c_char_p),
                ("scratch_dir", C.c_char_p), ("state_pages", C.c_uint32),
                ("mesh", C.c_void_p), ("mesh_len", C.c_uint32)]


OPEN_PARAMS_17 = OpenParams.mesh.offset   # a non-mesh open passes this size: the library sees the 1.7 struct, as before


class Layout(C.Structure):
    _fields_ = [("size", C.c_uint32)] + [(k, C.c_uint32) for k in (
        "flags", "vocab", "max_cols", "max_seqs", "max_ctx", "block_size", "num_blocks", "layers", "kv_heads",
        "head_dim", "kv_dtype", "spec_width", "feat_width")] + [(k, C.c_uint64) for k in (
        "kv_bytes", "state_bytes", "device_bytes")] + [
        ("state_pages", C.c_uint32), ("pad1", C.c_uint32),
        ("embd_dim", C.c_uint32), ("embd_pool", C.c_uint32), ("enc_frames", C.c_uint32), ("enc_feat", C.c_uint32),
        ("n_graph_buckets", C.c_uint32), ("graph_buckets", C.c_uint32 * 16), ("pad2", C.c_uint32),
        ("pos_dims", C.c_uint32), ("rows_dim", C.c_uint32), ("deepstack", C.c_uint32), ("pad3", C.c_uint32), ("host_bytes", C.c_uint64)]


_HOST_END = Layout.host_bytes.offset + Layout.host_bytes.size


class Work(C.Structure):
    _fields_ = [("size", C.c_uint32), ("flags", C.c_uint32), ("sid", C.c_uint64), ("pos", C.c_uint32),
                ("n_tokens", C.c_uint32), ("tokens", _P_I32), ("parents", _P_I32),
                ("blocks", _P_U32), ("n_blocks", C.c_uint32), ("want", C.c_uint32),
                ("temperature", C.c_float), ("top_p", C.c_float), ("top_k", C.c_uint32),
                ("bitmask_words", C.c_uint32), ("seed", C.c_uint64), ("step_idx", C.c_uint64),
                ("bitmask", _P_U32), ("min_p", C.c_float), ("repetition_penalty", C.c_float), ("presence_penalty", C.c_float),
                ("frequency_penalty", C.c_float), ("n_counts", C.c_uint32), ("n_bias", C.c_uint32), ("count_tokens", _P_I32),
                ("counts", _P_U32), ("bias_tokens", _P_I32), ("bias", _P_F32), ("logprobs", C.c_uint32), ("pad3", C.c_uint32),
                ("n_rows", C.c_uint32), ("rope_delta", C.c_int32), ("row_at", _P_U32), ("rows", C.c_void_p), ("positions", _P_I32)]


class BatchFlat(C.Structure):
    _fields_ = [("size", C.c_uint32), ("n_seqs", C.c_uint32), ("total_tokens", C.c_uint32),
                ("total_blocks", C.c_uint32), ("bitmask_words", C.c_uint32), ("pad0", C.c_uint32),
                ("sids", _P_U64), ("flags", _P_U32), ("pos", _P_U32), ("want", _P_U32),
                ("tok_offsets", _P_U32), ("tokens", _P_I32), ("parents", _P_I32),
                ("blk_offsets", _P_U32), ("blocks", _P_U32),
                ("temperature", _P_F32), ("top_p", _P_F32), ("top_k", _P_U32),
                ("seed", _P_U64), ("step_idx", _P_U64), ("bitmasks", _P_U32)]


class StepIn(C.Structure):
    _fields_ = [("size", C.c_uint32), ("flags", C.c_uint32), ("work", P_(P_(Work))), ("n_work", C.c_uint32),
                ("pad", C.c_uint32), ("pad_cols", C.c_uint32), ("pad1", C.c_uint32), ("flat", P_(BatchFlat))]


class StepOut(C.Structure):
    _fields_ = [("size", C.c_uint32), ("n_rows", C.c_uint32), ("tokens", _P_I32), ("tokens_cap", C.c_uint32),
                ("pad0", C.c_uint32), ("counts", _P_U32), ("logits", C.c_void_p), ("logits_cap", C.c_uint64),
                ("logits_dev", C.c_uint64), ("feats", C.c_void_p), ("feats_cap", C.c_uint64), ("logprobs", C.c_void_p),
                ("logprob_tokens", C.c_void_p), ("logprobs_cap", C.c_uint64)]


class MediaIn(C.Structure):
    _fields_ = [("size", C.c_uint32), ("n_items", C.c_uint32), ("patch_dim", C.c_uint32), ("pad", C.c_uint32), ("grid", _P_U32),
                ("patches", _P_F32)]


class MediaOut(C.Structure):
    _fields_ = [("size", C.c_uint32), ("n_rows", C.c_uint32), ("rows", C.c_void_p), ("rows_cap", C.c_uint64)]


_P_WORK = P_(Work)
_WORK_SZ, _FLAT_SZ, _STEP_IN_SZ, _STEP_OUT_SZ = C.sizeof(Work), C.sizeof(BatchFlat), C.sizeof(StepIn), C.sizeof(StepOut)


class _StepBuf:
    """Reusable ctypes/CSR input + output staging slot (2 slots enable ABI 1.3 async overlap)."""

    def __init__(self):
        self.ws_cap = self.cnt_cap = self.tok_cap = self.f_seq_cap = self.f_tok_cap = self.f_blk_cap = 0
        self.ws = self.pw = self.counts = self.tok_out = None
        self.wi, self.tok_in, self.par_in, self.has_par, self.bm_keep = [], [], [], [], []
        self.flat = BatchFlat(size=_FLAT_SZ)
        self.sin = StepIn(size=_STEP_IN_SZ)
        self.out = StepOut(size=_STEP_OUT_SZ)
        self.sin_ref, self.out_ref, self.flat_ref = C.byref(self.sin), C.byref(self.out), C.pointer(self.flat)
        self.f_sids = self.f_flags = self.f_pos = self.f_want = None
        self.f_tok_off = self.f_blk_off = self.f_tokens = self.f_parents = self.f_blocks = None
        self.f_temp = self.f_top_p = self.f_top_k = self.f_seed = self.f_step_idx = None
        self.bm_buf = self.lg = self.ft = None
        self.blk_key = None
        self.one_sid = self.one_bv = -1
        self.one_ar = self.one_blks = None
        self.in_flight = False
        self.meta = None
        self.lp_rows = []

    def grow_counts(self, n):
        cap = max(n, self.cnt_cap * 2, 8)
        self.counts = (C.c_uint32 * cap)()
        self.out.counts = self.counts
        self.cnt_cap = cap

    def grow_ws(self, n):
        cap = max(n, self.ws_cap * 2, 8)
        ws = (Work * cap)()
        pw = (_P_WORK * cap)()
        wi, tok_in, par_in = [], [], []
        for i in range(cap):
            w = ws[i]
            w.size = _WORK_SZ
            tb = (C.c_int32 * 4)()
            w.tokens = tb
            wi.append(w)
            tok_in.append(tb)
            par_in.append(None)
            pw[i] = C.pointer(w)
        self.ws, self.pw, self.ws_cap = ws, pw, cap
        self.wi, self.tok_in, self.par_in, self.has_par = wi, tok_in, par_in, [False] * cap
        self.sin.work = pw
        if cap > self.cnt_cap:
            self.grow_counts(cap)

    def grow_flat_seqs(self, n):
        cap = max(n, self.f_seq_cap * 2, 8)
        self.f_seq_cap = cap
        self.f_sids = (C.c_uint64 * cap)()
        self.f_flags = (C.c_uint32 * cap)()
        self.f_pos = (C.c_uint32 * cap)()
        self.f_want = (C.c_uint32 * cap)()
        self.f_tok_off = (C.c_uint32 * (cap + 1))()
        self.f_blk_off = (C.c_uint32 * (cap + 1))()
        self.f_temp = (C.c_float * cap)()
        self.f_top_p = (C.c_float * cap)()
        self.f_top_k = (C.c_uint32 * cap)()
        self.f_seed = (C.c_uint64 * cap)()
        self.f_step_idx = (C.c_uint64 * cap)()
        fl = self.flat
        fl.sids, fl.flags, fl.pos, fl.want = self.f_sids, self.f_flags, self.f_pos, self.f_want
        fl.tok_offsets, fl.blk_offsets = self.f_tok_off, self.f_blk_off
        if cap > self.cnt_cap:
            self.grow_counts(cap)
        self.blk_key = None

    def grow_flat_toks(self, nt):
        cap = max(nt, self.f_tok_cap * 2, 16)
        self.f_tok_cap = cap
        self.f_tokens = (C.c_int32 * cap)()
        self.f_parents = (C.c_int32 * cap)()
        self.flat.tokens = self.f_tokens

    def grow_flat_blks(self, nb):
        cap = max(nb, self.f_blk_cap * 2, 64)
        self.f_blk_cap = cap
        self.f_blocks = (C.c_uint32 * cap)()
        self.flat.blocks = self.f_blocks
        self.blk_key = None


def bind(path):
    """The library at path with its gc.h signatures; refuses a different ABI major or an older minor."""
    L = C.CDLL(path)
    sig = dict(gc_abi_version=(C.c_uint32, []), gc_open=(C.c_int, [P_(OpenParams), P_(C.c_void_p)]),
               gc_layout_get=(C.c_int, [C.c_void_p, P_(Layout)]), gc_step=(C.c_int, [C.c_void_p, P_(StepIn), P_(StepOut)]),
               gc_step_begin=(C.c_int, [C.c_void_p, P_(StepIn), P_(StepOut)]),
               gc_step_wait=(C.c_int, [C.c_void_p, P_(StepOut)]),
               gc_commit=(C.c_int, [C.c_void_p, C.c_uint64, C.c_uint32, _P_U32, C.c_uint32]),
               gc_copy_blocks=(C.c_int, [C.c_void_p, _P_U32, _P_U32, C.c_uint32]),
               gc_state_save=(C.c_int, [C.c_void_p, C.c_uint64, C.c_uint32]),
               gc_state_restore=(C.c_int, [C.c_void_p, C.c_uint32, C.c_uint64]),
               gc_encode_media=(C.c_int, [C.c_void_p, P_(MediaIn), P_(MediaOut)]),
               gc_release=(C.c_int, [C.c_void_p, C.c_uint64]), gc_last_error=(C.c_char_p, [C.c_void_p]),
               gc_close=(None, [C.c_void_p]))
    for n, (res, args) in sig.items():
        if (n.startswith(("gc_state_", "gc_step_")) or n == "gc_encode_media") and not hasattr(L, n):
            continue
        f = getattr(L, n)
        f.restype, f.argtypes = res, args
    v = L.gc_abi_version()
    if v >> 16 != ABI_MAJOR or (v & 0xFFFF) < ABI_MINOR:
        raise PM.PackError(f"{path}: C ABI {v >> 16}.{v & 0xFFFF}, this engine needs {ABI_MAJOR}.{ABI_MINOR}+")
    return L


def arr(ctype, xs):
    return (ctype * len(xs))(*xs)
