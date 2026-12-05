"""Pack ABI minor 5: the day-one fields every bucket writes (platform, mesh; on targets every spec_caps key, invariant_over, io.bounds,
kv_groups), refused when absent or inconsistent, honoured by params.check and checked against the runtime's layout at open; minor 6:
image input, declared whole or refused."""
import pytest

from goethe_engine import build as B, gc_c, pack as P, params
from goethe_engine.errors import InvalidParameter
from goethe_engine.gc_c import GcBackend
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
        P.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(P.PackError, match=refused):
            P.verify(pack, trusted=(key.kid,))


def test_a_minor_5_drafter_writes_platform_and_mesh_only_and_an_older_minor_needs_none(tmp_path, key, mocklib):
    def fields(m):
        minor_fields(m)
        m["buckets"][1].pop("platform")
    pack, _, _ = toy_pack(str(tmp_path / "a"), key, mocklib, abi="3.5.0", spec=True, mutate=fields)
    with pytest.raises(P.PackError, match="drafter.mock.K1.1.256: from pack abi minor 5"):
        P.verify(pack, trusted=(key.kid,))
    pack, _, _ = toy_pack(str(tmp_path / "b"), key, mocklib, abi="3.5.0", spec=True, mutate=minor_fields)
    assert P.verify(pack, trusted=(key.kid,))["buckets"][1].get("spec_caps") is not None


def test_a_bucket_whose_checkpoints_value_this_engine_does_not_know_is_skipped(tmp_path, key, mocklib):
    def fields(m):
        minor_fields(m)
        m["buckets"][1]["spec_caps"]["checkpoints"] = "a_later_minor"
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", mutate=fields)
    m = P.verify(pack, trusted=(key.kid,))
    assert P.usable(m, m["buckets"][1]) == "checkpoints a_later_minor" and P.select(m, sku="mock", B=2)["ncol"] == 2
    with pytest.raises(P.PackError, match="checkpoints a_later_minor"):
        P.select(m, sku="mock", B=8)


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
        with pytest.raises(P.PackError, match=refused):
            GcBackend(pack, w, sku="mock", trusted=(key.kid,), **kw)


def test_a_kv_dtype_this_engine_does_not_know_is_refused_never_read_as_another(toy, key, monkeypatch):
    monkeypatch.setattr(gc_c, "KV_DTYPE", {1: "fp8"})     # the mock reports GC_KV_F16 (0): unknown to this table
    with pytest.raises(P.PackError, match="KV dtype 0 is not one this engine knows"):
        GcBackend(toy[0], toy[1], sku="mock", trusted=(key.kid,), B=2)


@pytest.mark.parametrize("checkpoints,pages", [("none", 0), ("turn", 4)])
def test_a_bucket_without_checkpoints_gets_no_snapshot_pages(tmp_path, key, mocklib, checkpoints, pages):
    def fields(m):
        minor_fields(m)
        for b in m["buckets"]:
            b["spec_caps"]["checkpoints"] = checkpoints
            b["invariant_over"] = P.invariant_over(b)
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
    monkeypatch.setitem(P.FEATURES, "image", "0.3.21")
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi=abi, mutate=lambda m: (image_fields(m), edit(m)))
    if refused is None:
        P.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(P.PackError, match=refused):
            P.verify(pack, trusted=(key.kid,))


def test_this_engine_refuses_a_pack_that_requires_image(tmp_path, key, mocklib):
    """No image input is served yet: a pack that requires image is refused by name (fail closed), never loaded as text only."""
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=image_fields)
    with pytest.raises(P.PackError, match=r"requires \['image'\], which goethe-engine"):
        P.verify(pack, trusted=(key.kid,))


def minor6(edit):
    """The toy pack at minor 6 (host_bytes 0, every kv group's kind and compress_ratio), then edit applied to its target bucket."""
    from test_pack import minor_fields
    return lambda m: (minor_fields(m), edit(m["buckets"][0]))


@pytest.mark.parametrize("edit,refused", [
    (lambda b: None, None),
    (lambda b: b["kv_groups"].append(dict(INDEX1)), None),                                   # an index cache beside the K + V group
    (lambda b: b.update(host_bytes=1 << 30), None),
    (drop("host_bytes"), "host_bytes, the host bytes its handle pins or maps"),
    (lambda b: b.update(host_bytes=-1), "host_bytes, the host bytes its handle pins or maps"),
    (lambda b: b["kv_groups"][0].pop("kind"), "writes kind"),
    (lambda b: b["kv_groups"][0].pop("compress_ratio"), "writes kind"),
    (lambda b: b["kv_groups"].append(dict(INDEX1, kind="a_later_kind")), "writes kind"),     # a kind changes the sizing: never guessed
    (lambda b: b["kv_groups"].append(dict(INDEX1, compress_ratio=0)), "writes kind"),
    (lambda b: b["kv_groups"].append(dict(INDEX1, layers=[1])), r"index groups' layers \[1\] must name attention layers"),
    (lambda b: b["kv_groups"].extend([dict(INDEX1), dict(INDEX1)]), r"index groups' layers \[0, 0\]"),
    (lambda b: b["kv_groups"].append(dict(INDEX1, bytes_per_token=4)), r"is not K of its 1 layers .* / compress_ratio 4, rounded up"),
    (lambda b: b["kv_groups"].append(dict(INDEX1, compress_ratio=3, bytes_per_token=2)), None),   # 4 B / 3, rounded up
])
def test_minor_6_declares_host_bytes_and_each_kv_group_s_kind(tmp_path, key, mocklib, edit, refused):
    """Minor 6: every bucket declares host_bytes (0 for none) and every kv group its kind (kv: K + V; index: K only, on kv layers, at
    most once a layer) and compress_ratio, which bytes_per_token divides (rounded up); else refused naming the field."""
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(edit))
    if refused is None:
        P.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(P.PackError, match=refused):
            P.verify(pack, trusted=(key.kid,))


def test_host_bytes_are_planned_checked_at_open_and_never_exceeded(tmp_path, key, mocklib, monkeypatch):
    """pack plan reports a variant's host bytes; an open refuses when the host has less available, and a runtime that holds more than its
    buckets declare is refused (the open pack check makes is the proof)."""
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(lambda b: b.update(host_bytes=4096)))
    assert {v["id"]: v["host_bytes"] for v in P.plan(P.verify(pack, trusted=(key.kid,)))} == {"q4": 4096}
    GcBackend(pack, w, sku="mock", trusted=(key.kid,)).close()
    monkeypatch.setattr(P, "host_free", lambda: 4095)
    with pytest.raises(P.PackError, match="needs 0.00 GB of host memory"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,))
    monkeypatch.setattr(P, "host_free", lambda: None)   # a platform that does not say: no check
    monkeypatch.setenv("GCK_MOCK_HOST_BYTES", "4097")
    with pytest.raises(P.PackError, match="the runtime holds 4097 host bytes, its buckets declare 4096"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,))


@pytest.mark.parametrize("index,declared,ok", [(False, False, True), (True, True, True), (True, False, False)])
def test_pack_check_proves_the_kv_pool_is_priced_by_kv_groups(tmp_path, key, mocklib, monkeypatch, index, declared, ok):
    """A runtime with an index cache beside its K + V cache passes pack check only when kv_groups declare it: the KV pool's bytes are at
    most its tokens times the groups' bytes_per_token."""
    if index:
        monkeypatch.setenv("GCK_MOCK_INDEX", "1")
    def fields(m):
        minor6(lambda b: None)(m)
        for b in m["buckets"]:
            b["kv_groups"] += [dict(INDEX1)] if declared and b["role"] == "target" else []
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=fields)
    bad = [f for f in B.check(pack, w, trusted=(key.kid,), sku="mock")["failures"] if "kv_groups price" in f]
    assert not bad if ok else bad, bad
