"""Pack ABI minor 5: the day-one fields every bucket writes (platform, mesh; on targets every spec_caps key, invariant_over, io.bounds,
kv_groups), refused when absent or inconsistent, honoured by params.check and checked against the runtime's layout at open; minor 6:
image input, declared whole or refused."""
import pytest

from goethe_engine import check as CK
from goethe_engine.backends.gc import abi as GA
from goethe_engine.pack import fit as PF, manifest as PM, select as PS, verify as PV
from goethe_engine.core import params
from goethe_engine.core.errors import InvalidParameter
from goethe_engine.backends.gc.backend import GcBackend
from test_pack import minor_fields
from toypack import INDEX1, toy_pack


def caps(**kw):
    return lambda b: b["spec_caps"].update(kw)


def group(**kw):
    return lambda b: b["kv_groups"][0].update(kw)


def io(**kw):
    return lambda b: b["io"].update(kw)


def drop(k, sub=None):
    return lambda b: (b[sub] if sub else b).pop(k)


@pytest.mark.parametrize("edit,refused", [
    (lambda b: None, None),
    (drop("platform"), "platform and mesh"),
    (drop("mesh"), "platform and mesh"),
    (drop("paged_kv", "spec_caps"), r"missing or mistyped: \['paged_kv'\]"),
    (caps(max_nodes="1"), r"missing or mistyped: \['max_nodes'\]"),
    (caps(checkpoints=None), r"missing or mistyped: \['checkpoints'\]"),
    (caps(max_nodes=3), "max_nodes 3 <= the verify width 2"),
    (caps(max_beam=2), "max_beam 2 <= max_nodes 1"),
    (caps(state_restore=True), "state_restore needs checkpoints turn or block"),
    (lambda b: b.update(invariant_over=["chunk"]), r"must be \['batch', 'chunk'\]"),       # narrower than the engine runs it
    (lambda b: b.update(invariant_over=["batch", "chunk", "restore"]), r"must be \['batch', 'chunk'\]"),   # restore without checkpoints
    (lambda b: b.update(invariant_over=["batch", "chunk", "a_later_minor"]), None),      # a value this engine does not know: ignored
    (lambda b: b.update(determinism="tolerance"), r"must be \[\]"),                       # a tolerance bucket covers nothing
    (lambda b: (b["spec_caps"].update(checkpoints="turn"), b["invariant_over"].append("restore")), None),
    (drop("bounds", "io"), "io.bounds is required"),
    (drop("kv_groups"), "kv_groups is required"),
    (lambda b: b.update(state_groups=[]), "before it no state_groups"),                   # one table per minor: old engines read kv_groups
    (lambda b: b.update(kv_groups=[]), None),                                              # no KV declared: refused at open, below
    (group(layers=[1]), "each attention layer 0 .. N-1 exactly once"),
    (lambda b: b["kv_groups"].append(dict(b["kv_groups"][0])), "each attention layer 0 .. N-1 exactly once"),
    (group(bytes_per_token=3), "not K \\+ V of its 1 layers"),
    (group(kv_heads=0), "kv_groups is a list of"),
    (group(dtype="a_later_dtype", bytes_per_token=3), None),                               # an open enum: never sized as another dtype
    (group(ring_rows=8), "needs a window it holds"),
    (group(window=16, ring_rows=8), "needs a window it holds"),
    (io(params=["top_k"], bounds={"top_k": {"maximum": 4096}}), "lists io_bounds in requires"),
    (io(bounds={"top_k": {"maximum": 4096}}), r"names \['top_k'\], which io.params does not list"),
    (io(params=["top_k"], bounds={"top_k": {"max": 4096}}), "must map parameters"),
    (io(params=["top_k"], bounds={"top_k": {}}), "must map parameters"),
])
def test_minor_5_refuses_a_bucket_without_its_day_one_fields(tmp_path, key, mocklib, edit, refused):
    def fields(m):
        minor_fields(m)
        edit(m["buckets"][0])
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", mutate=fields)
    if refused is None:
        PV.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(PM.PackError, match=refused):
            PV.verify(pack, trusted=(key.kid,))


def test_a_minor_5_drafter_writes_platform_and_mesh_only_and_an_older_minor_needs_none(tmp_path, key, mocklib):
    def fields(m):
        minor_fields(m)
        m["buckets"][1].pop("platform")
    pack, _, _ = toy_pack(str(tmp_path / "a"), key, mocklib, abi="3.5.0", spec=True, mutate=fields)
    with pytest.raises(PM.PackError, match="drafter.mock.K1.1.256: from pack abi minor 5"):
        PV.verify(pack, trusted=(key.kid,))
    pack, _, _ = toy_pack(str(tmp_path / "b"), key, mocklib, abi="3.5.0", spec=True, mutate=minor_fields)
    assert PV.verify(pack, trusted=(key.kid,))["buckets"][1].get("spec_caps") is not None


def test_a_bucket_whose_checkpoints_value_this_engine_does_not_know_is_skipped(tmp_path, key, mocklib):
    def fields(m):
        minor_fields(m)
        m["buckets"][1]["spec_caps"]["checkpoints"] = "a_later_minor"
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", mutate=fields)
    m = PV.verify(pack, trusted=(key.kid,))
    assert PS.usable(m, m["buckets"][1]) == "checkpoints a_later_minor" and PS.select(m, sku="mock", B=2)["ncol"] == 2
    with pytest.raises(PM.PackError, match="checkpoints a_later_minor"):
        PS.select(m, sku="mock", B=8)


@pytest.mark.parametrize("req,bad", [
    (dict(top_k=4096, top_p=1.0), None),
    (dict(top_k=4097), r"top_k \(this pack's io.bounds\): <= 4096"),
    (dict(top_p=0.0), "top_p: > 0"),                 # the parameter schema still applies first
    (dict(temperature=0.5), None),
    (dict(temperature=2.5), r"temperature \(this pack's io.bounds\): <= 2"),
])
def test_io_bounds_narrow_a_parameter_beyond_its_schema(req, bad):
    b = dict(io=dict(params=["top_k", "top_p", "temperature"], bounds={"top_k": {"maximum": 4096}, "temperature": {"maximum": 2}}))
    if bad is None:
        assert params.check("generate", req, b) == req
    else:
        with pytest.raises(InvalidParameter, match=bad):
            params.check("generate", req, b)


@pytest.mark.parametrize("spec,edit,refused", [
    (False, lambda b: None, None),
    (True, lambda b: None, None),                                        # a pair's runtime KV is not paged, as its target declares
    (False, caps(paged_kv=False), "declares paged_kv False; its runtime's KV is paged"),
    (True, caps(paged_kv=True), "declares paged_kv True; its runtime's KV is not paged"),
    (False, group(layers=[0, 1], bytes_per_token=8), "kv_groups name 2 attention layers, its runtime has 1"),
    (False, lambda b: b.update(kv_groups=[]), "kv_groups name 0 attention layers, its runtime has 1"),
    (False, group(kv_heads=2, bytes_per_token=8), r"\(kv_heads, head_dim, element bytes\) \(2, 1, 2\) is not its runtime's \(1, 1, 2\)"),
    (False, group(dtype="fp8", bytes_per_token=2), r"\(1, 1, 1\) is not its runtime's \(1, 1, 2\)"),
    (False, group(dtype="bf16"), None),                                  # a 16-bit KV either way: same bytes, no reinterpretation
])
def test_the_runtime_layout_must_match_what_the_buckets_declare(tmp_path, key, mocklib, spec, edit, refused):
    def fields(m):
        minor_fields(m)
        edit(m["buckets"][0])
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", spec=spec, mutate=fields)
    kw = dict(drafter_weights=dw, B=1) if spec else dict(B=2)
    if refused is None:
        GcBackend(pack, w, sku="mock", trusted=(key.kid,), **kw).close()
    else:
        with pytest.raises(PM.PackError, match=refused):
            GcBackend(pack, w, sku="mock", trusted=(key.kid,), **kw)


@pytest.mark.parametrize("dtype,refused", [
    ("fp4_e4m3_b16", None),                                                     # gc.h 1.7's GC_KV_FP4_E4M3_B16 is fp4_e4m3_b16
    ("f16", r"\(1, 1, 2\) is not its runtime's \(1, 1, 'fp4_e4m3_b16'\)"),   # never read as another dtype
    ("a_later_format", r"\(1, 1, 'a_later_format'\) is not its runtime's \(1, 1, 'fp4_e4m3_b16'\)"),   # unsized formats compare by name
])
def test_a_minor_5_runtime_reports_fp4_kv_by_its_enum_value(tmp_path, key, mocklib, monkeypatch, dtype, refused):
    monkeypatch.setenv("GCK_MOCK_KV_DTYPE", "2")
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", mutate=lambda m: (minor_fields(m), group(dtype=dtype)(m["buckets"][0])))
    if refused is None:
        be = GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)
        assert be.geometry.dtype == "fp4_e4m3_b16"
        be.close()
    else:
        with pytest.raises(PM.PackError, match=refused):
            GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)


def test_a_kv_dtype_this_engine_does_not_know_is_refused_never_read_as_another(toy, key, monkeypatch):
    monkeypatch.setattr(GA, "KV_DTYPE", {1: "fp8"})     # the mock reports GC_KV_F16 (0): unknown to this table
    with pytest.raises(PM.PackError, match="KV dtype 0 is not one this engine knows"):
        GcBackend(toy[0], toy[1], sku="mock", trusted=(key.kid,), B=2)


@pytest.mark.parametrize("checkpoints,pages", [("none", 0), ("turn", 4)])
def test_a_bucket_without_checkpoints_gets_no_snapshot_pages(tmp_path, key, mocklib, checkpoints, pages):
    def fields(m):
        minor_fields(m)
        for b in m["buckets"]:
            b["spec_caps"]["checkpoints"] = checkpoints
            b["invariant_over"] = PM.invariant_over(b)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", mutate=fields)
    be = GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)
    assert be.L.gck_mock_last_state_pages() == pages
    be.close()


IMAGE_IN = dict(patch=16, temporal_patch=2, merge=2, min_pixels=4096, max_pixels=1 << 24, mean=[0.5] * 3, std=[0.5] * 3, resample="bicubic")


def image_fields(m):
    """Minor 6 image input on the toy pack: the target's token ids and t, h, w positions, and an image encode bucket of its SKU."""
    minor_fields(m)
    m["requires"] = ["image"]
    t = m["buckets"][0]
    t["io"].update(image=dict(token=7, start=6, end=8), positions=dict(kind="mrope-thw", sections=[16, 24, 24], interleaved=True))
    enc = dict(t, id="encode.mock.K1.1.256", kind="encode", io=dict(bounds={}, media="image", **{"in": dict(IMAGE_IN)}, out=dict(dim=2, deepstack=1)),
               max_patches=1024)
    m["buckets"].append(enc)


def enc(**kw):
    return lambda m: m["buckets"][-1]["io"]["in"].update(kw)


@pytest.mark.parametrize("abi,edit,refused", [
    ("3.6.0", lambda m: None, None),
    ("3.5.0", lambda m: None, "image input is a field of minor 6"),
    ("3.6.0", lambda m: m.update(requires=[]), "lists image in requires"),
    ("3.6.0", lambda m: m["buckets"].pop(), "io.image needs an image encode bucket of its SKU"),
    ("3.6.0", lambda m: m["buckets"][0]["io"]["positions"].update(sections=[16, 24]), "io.positions is"),
    ("3.6.0", lambda m: m["buckets"][0]["io"].pop("positions"), "io.positions is"),
    ("3.6.0", lambda m: m["buckets"][0]["io"]["image"].pop("end"), "io.image is"),
    ("3.6.0", enc(merge=0), "io.in is"),
    ("3.6.0", enc(min_pixels=1 << 25), "io.in is"),
    ("3.6.0", enc(std=[0.5, 0, 0.5]), "io.in is"),
    ("3.6.0", enc(resample="nearest"), "io.in is"),
    ("3.6.0", lambda m: m["buckets"][-1]["io"]["out"].update(deepstack=-1), "io.out is"),
    ("3.6.0", lambda m: m["buckets"][-1].pop("max_patches"), "max_patches >= 1"),
    ("3.6.0", lambda m: m["buckets"][-1].pop("kind"), "io.media image is an encode bucket's"),
])
def test_minor_6_image_input_is_declared_whole_or_refused(tmp_path, key, mocklib, monkeypatch, abi, edit, refused):
    """Minor 6: a pack's image input (the target's io.image and io.positions, its SKU's encode bucket with io.media image, io.in, io.out
    and max_patches) is declared whole and requires image, else refused naming the field."""
    monkeypatch.setitem(PM.FEATURES, "image", "0.3.21")
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi=abi, mutate=lambda m: (image_fields(m), edit(m)))
    if refused is None:
        PV.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(PM.PackError, match=refused):
            PV.verify(pack, trusted=(key.kid,))


def test_this_engine_refuses_a_pack_that_requires_image(tmp_path, key, mocklib):
    """No image input is served yet: a pack that requires image is refused by name (fail closed), never loaded as text only."""
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=image_fields)
    with pytest.raises(PM.PackError, match=r"requires \['image'\], which goethe-engine"):
        PV.verify(pack, trusted=(key.kid,))



def minor6(edit):
    """The toy pack at minor 6 (state_groups: the mock's K + V row on targets, [] on drafters), then edit applied to every target bucket."""
    from test_pack import minor_fields
    return lambda m: (minor_fields(m), [edit(b) for b in m["buckets"] if b["role"] == "target"])


def rows(*gs):
    return lambda b: b["state_groups"].extend(dict(g) for g in gs)


def row(i, **kw):
    return lambda b: b["state_groups"][i].update(kw)


RING = dict(name="ngram_ids", addressing="ring", residency="device", format="i32", layers=[0], bytes=4, rows=2)
GDN = dict(name="gdn", addressing="request", residency="device", format="f32", layers=[0], bytes=64)
TABLE = dict(name="ngram_table", addressing="global", residency="host", format="bf16", layers=[], bytes=4096)


@pytest.mark.parametrize("edit,refused", [
    (lambda b: None, None),
    (rows(INDEX1, RING, GDN, TABLE), None),                                                   # K/V, index (r=4), ring, request, global host
    (lambda b: b.update(kv_groups=[]), r"writes state_groups \(\[\] for none\) and no kv_groups"),
    (lambda b: b.pop("state_groups"), "writes state_groups"),
    (rows(dict(TABLE, addressing="a_later_addressing")), "state_groups is a list of"),         # a new addressing changes the fit: refused
    (rows(dict(TABLE, residency="disk")), "state_groups is a list of"),
    (rows(dict(TABLE, bytes=0)), "state_groups is a list of"),
    (rows(dict(GDN, name="kv")), "names .* must be unique"),
    (rows(dict(GDN, layers=[])), "a request row names its layers"),
    (rows(dict(INDEX1, ratio=0)), "a paged row writes ratio"),
    (rows(dict(RING, rows=0)), "a ring row writes rows"),
    (row(0, layers=[1]), r"attn rows' layers \[1\] must name each attention layer"),
    (row(0, bytes=3), r"bytes 3 is not K \+ V of its 1 layers"),
    (row(0, ratio=2, bytes=2), None),                                                         # K + V per token / ratio, rounded up
    (row(0, format="a_later_format", bytes=3), None),                                         # an open format: sized by its builder
    (rows(dict(GDN, attn=dict(kv_heads=1, head_dim=1, window=0, scale="none"))), "attn is .* on a paged or ring row"),
    (rows(dict(RING, attn=dict(kv_heads=1, head_dim=1, window=4, scale="none"), bytes=4, layers=[1])), "needs a window it holds"),
])
def test_minor_6_declares_every_state_as_a_row(tmp_path, key, mocklib, edit, refused):
    """Minor 6: every bucket writes state_groups (no kv_groups): each state a row of addressing, residency, format, layers and bytes (a
    paged row's ratio, a ring's rows); the attn rows are K + V, each attention layer once; an unknown addressing or residency is refused."""
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(edit))
    if refused is None:
        PV.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(PM.PackError, match=refused):
            PV.verify(pack, trusted=(key.kid,))


def test_a_minor_5_kv_group_reads_as_a_state_row():
    """kv_groups (minor 5) read as state rows: K + V paged on the device (ratio 1), or a ring of its ring_rows; attn carries its geometry."""
    from toypack import KV1
    g = dict(KV1[0], window=8, ring_rows=8, layers=[1])
    assert PM.state_groups(dict(kv_groups=KV1 + [g])) == [
        dict(name="kv0", addressing="paged", residency="device", format="f16", layers=[0], bytes=4, ratio=1,
             attn=dict(kv_heads=1, head_dim=1, window=0, scale="none")),
        dict(name="kv1", addressing="ring", residency="device", format="f16", layers=[1], bytes=4, rows=8,
             attn=dict(kv_heads=1, head_dim=1, window=8, scale="none"))]
    assert PM.state_bytes(dict(kv_groups=KV1 + [g]), "device") == dict(per_token=4, per_request=32, fixed=0)


def test_host_state_is_planned_checked_at_open_and_never_exceeded(tmp_path, key, mocklib, monkeypatch):
    """pack plan reports each variant's device and host state bytes; an open refuses when the host has less available than its host rows
    need (a global row once, request rows per lane), and a runtime that holds more host bytes than they price is refused."""
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(rows(TABLE, dict(GDN, residency="host"))))
    m = PV.verify(pack, trusted=(key.kid,))
    st = {v["id"]: v["state"] for v in PS.plan(m)}["q4"]
    assert st == dict(device=dict(per_token=4, per_request=0, fixed=0), host=dict(per_token=0, per_request=64, fixed=4096)), st
    need = PF.host_need([b for b in m["buckets"] if b["role"] == "target"])
    assert need == 4096 + 64 * max(PS.lanes(b) for b in m["buckets"] if b["role"] == "target"), need
    GcBackend(pack, w, sku="mock", trusted=(key.kid,)).close()
    monkeypatch.setattr(PF, "host_free", lambda: 4095)
    with pytest.raises(PM.PackError, match="of host memory .* available \\(refused\\)"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,))
    monkeypatch.setattr(PF, "host_free", lambda: None)   # a platform that does not say: no check
    monkeypatch.setenv("GCK_MOCK_HOST_BYTES", str(1 << 20))
    with pytest.raises(PM.PackError, match=f"the runtime holds {1 << 20} host bytes, its buckets declare"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,))


def attn(**kw):   # a new attn dict: the toy's rows share theirs
    return lambda b: b["state_groups"][0].update(attn=dict(b["state_groups"][0]["attn"], **kw))


@pytest.mark.parametrize("env,edit,refused", [
    ({"GCK_MOCK_KV_DTYPE": "3"}, row(0, format="fp4_e4m3_b16"), None),   # a K/V format gc.h's enum does not name: the row's bytes say it
    ({}, row(0, format="fp4_e4m3_b16"), None),                         # whatever dtype the runtime reports: never compared to the row's
    ({"GCK_MOCK_INDEX": "1"}, lambda b: None, r"KV pool is (\d+) bytes, its buckets' paged device rows price its \d+ tokens at \d+"),   # a state left out
    ({}, row(0, format="fp4_e4m3_b16", bytes=3), r"KV pool is (\d+) bytes, its buckets. paged device rows price its \d+ tokens at \d+ \(refused\)"),
    ({}, (lambda b: (row(0, bytes=8)(b), attn(kv_heads=2)(b))), r"\(kv_heads, head_dim\) \[\(2, 1\)\] do not include its runtime's \(1, 1\)"),
])
def test_a_minor_6_runtime_is_checked_against_its_rows_not_the_kv_dtype(tmp_path, key, mocklib, monkeypatch, env, edit, refused):
    """Minor 6: the open reads the attn rows' heads and head dim and that the paged device rows' bytes cover the runtime's KV pool;
    the K/V format is the row's (fp4 opens), never gc.h's dtype enum; a dtype past the enum is reported as the row's format, so a
    pinned fp8 KV is refused naming it."""
    from goethe_engine import Config, Engine
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(edit))
    if refused is None:
        be = GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)
        try:
            assert be.geometry.dtype == ("fp4_e4m3_b16" if env else "f16"), be.geometry
            with pytest.raises(ValueError, match="backend KV dtype fp4_e4m3_b16 != config fp8" if env else "f16 != config fp8"):
                Engine(be, Config(kv_dtype="fp8"))
        finally:
            be.close()
    else:
        with pytest.raises(PM.PackError, match=refused):
            GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)


def test_the_pool_price_takes_a_variants_largest_bucket_and_sums_its_roles():
    """Two target buckets of one variant share a pool (the larger price); a drafter of the same variant has its own cache (summed)."""
    from toypack import STATE1
    t = dict(variant="v", role="target", state_groups=STATE1)
    d = dict(variant="v", role="drafter", state_groups=[dict(INDEX1, ratio=1)])
    assert PM.pool_price([t, dict(t, state_groups=[dict(STATE1[0], bytes=8)]), d]) == (9, 0)
    assert PM.pool_price([t, dict(d, state_groups=[INDEX1])]) == (5, 1)   # a compressed row may round


def fp4(kv="fp4_e4m3_b16", fmt="fp4_e4m3_b16"):
    """Every target bucket labelled kv with its K/V row in format fmt (the toy's 4 B a token)."""
    return lambda b: (b.update(kv=kv), row(0, format=fmt)(b))


@pytest.mark.parametrize("abi,edit,refused", [
    ("3.7.0", fp4(), None),
    ("3.7.0", fp4(kv="f16"), r"kv f16 labels K/V whose attn rows are \['fp4_e4m3_b16'\]"),   # never served as f16 to a pinned --kv f16
    ("3.7.0", fp4(kv="f16", fmt="bf16"), None),                                              # f16 labels either 16-bit format
    ("3.6.0", fp4(kv="f16"), None),                                                          # an older minor loads as before
    ("3.6.0", fp4(), "kv fp4_e4m3_b16 is a value of minor 7"),
])
def test_minor_7_labels_a_buckets_kv_by_its_rows_format(tmp_path, key, mocklib, abi, edit, refused):
    """Minor 7: the KV axis gains fp4_e4m3_b16, and a bucket's kv is its attn rows' format; older minors are unchanged."""
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi=abi, mutate=minor6(edit))
    if refused is None:
        PV.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(PM.PackError, match=refused):
            PV.verify(pack, trusted=(key.kid,))


@pytest.mark.parametrize("kv,refused", [
    ("auto", None),                  # auto selects an fp4 pack's buckets
    ("fp4_e4m3_b16", None),
    ("auto/f16", "declares kv fp4_e4m3_b16; its runtime reports KV dtype f16"),   # a runtime that is not what the label says
    ("f16", r"kv=f16 .*\('batch_invariant', 'a8', 'fp4_e4m3_b16'\)"),   # a pinned kv the pack lacks: refused naming both
])
def test_an_fp4_kv_pack_opens_under_auto_and_refuses_another_pinned_kv(tmp_path, key, mocklib, monkeypatch, kv, refused):
    from goethe_engine.api import Model
    kv, rt = (kv.split("/") + ["2"])[:2]   # the runtime's dtype: gc.h 1.7 GC_KV_FP4_E4M3_B16 unless the row names it
    monkeypatch.setenv("GCK_MOCK_KV_DTYPE", {"f16": "0"}.get(rt, rt))
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.7.0", mutate=minor6(fp4()))
    if refused:
        with pytest.raises(PM.PackError, match=refused):
            Model(pack, w, kv=kv, trusted=(key.kid,), sku="mock")
        return
    with Model(pack, w, kv=kv, trusted=(key.kid,), sku="mock") as mo:
        assert mo.backend.geometry.dtype == mo.runner.cfg.kv_dtype == "fp4_e4m3_b16"


def test_auto_prefers_f16_over_fp4_kv():
    m = dict(buckets=[dict(kv="fp4_e4m3_b16"), dict(kv="f16")])
    assert PS.auto_kv(m["buckets"], "auto") == [dict(kv="f16")] and PS.auto_kv(m["buckets"][:1], "auto") == m["buckets"][:1]


@pytest.mark.parametrize("draft,refused", [
    ([dict(INDEX1, name="draft_kv", ratio=1)], None),   # the drafter's paged K/V is priced with the target's, at open and in pack check
    ([], "paged device rows price"),                    # a drafter cache the rows leave out
])
def test_a_minor_6_pair_prices_its_drafters_paged_rows(tmp_path, key, mocklib, monkeypatch, draft, refused):
    """A pair handle's KV pool holds its drafter's paged rows too: the open and pack check price every open bucket (pack.pool_price)."""
    def m6(m):
        m["buckets"].append(dict(m["buckets"][0], id="target.mock.K1.2.256", ncol=2, batch=True, io=None))   # the target alone
        minor6(lambda b: None)(m)
        for b in m["buckets"]:
            if b["role"] == "drafter":
                b["state_groups"] = [dict(g) for g in draft]
    monkeypatch.setenv("GCK_MOCK_DRAFT_KV", "1")
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", spec=True, mutate=m6)
    if refused:
        with pytest.raises(PM.PackError, match=refused):
            GcBackend(pack, w, sku="mock", trusted=(key.kid,), drafter_weights=dw, B=1)
        return
    GcBackend(pack, w, sku="mock", trusted=(key.kid,), drafter_weights=dw, B=1).close()
    r = CK.check(pack, w, dw, trusted=(key.kid,), sku="mock")
    assert r["pairs"] and not r["failures"], r


@pytest.mark.parametrize("env,edit,failure", [
    ({}, lambda b: None, None),
    ({"GCK_MOCK_INDEX": "1"}, rows(INDEX1), None),
    ({"GCK_MOCK_STATE_BYTES": "64"}, rows(GDN), None),
    ({"GCK_MOCK_STATE_BYTES": "64"}, lambda b: None, "a request or ring state the groups leave out"),
    ({"GCK_MOCK_INDEX": "1"}, rows(INDEX1, RING), None),                                      # each row's own chunk split runs and passes
    ({}, rows(INDEX1), "a paged row the runtime does not hold"),   # opens (the rows cover the pool), but holds 1 B a token less
    ({"GCK_MOCK_INDEX": "4"}, rows(INDEX1), None),                # 1 B per 4 tokens priced at 1 B a token (rounded up): not a missing row
    ({"GCK_MOCK_INDEX": "4"}, row(0, format="fp4_e4m3_b16", bytes=5), None),   # 4.25 B a token priced at 5: an unsized format may round
    ({"GCK_MOCK_CHUNK_SKEW": "1"}, rows(RING), "across the ring of state group ngram_ids"),
    ({"GCK_MOCK_NBLK": "600"}, rows(dict(RING, rows=1024)), None),
    ({"GCK_MOCK_CHUNK_SKEW": "1", "GCK_MOCK_NBLK": "600"}, rows(dict(RING, rows=1024)), "in chunks of 1025, across the ring"),   # the prompt runs past a long ring
    ({"GCK_MOCK_INDEX": "1"}, rows(dict(INDEX1, ratio=1 << 20)), "declares state group index, which no pack check proof ran for"),   # no prompt crosses its row
])
def test_pack_check_proves_each_state_row(tmp_path, key, mocklib, monkeypatch, env, edit, failure):
    """pack check: the runtime's KV pool and per-sequence state fit what the rows price, and each compressed or ring row's chunked
    prefill (split inside a compressed row, across the ring) equals the whole one."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(edit))
    fs = CK.check(pack, w, trusted=(key.kid,), sku="mock")["failures"]
    assert (not fs) if failure is None else any(failure in f for f in fs), fs
