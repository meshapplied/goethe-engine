"""Host/paged weight tier: pack.fit, pack.plan, pack runs, GcBackend open and gc_layout.host_bytes validation on generic toy packs."""
import ctypes as C
import json

import pytest

from goethe_engine import check as CK
from goethe_engine.backends.gc import abi as GA
from goethe_engine.pack import fit as PF, manifest as PM, select as PS, verify as PV
from goethe_engine import cli
from goethe_engine.pack import sign
from goethe_engine.core.errors import OutOfMemory
from goethe_engine.backends.gc.backend import GcBackend
from test_day_one import minor6, rows
from test_pack import minor_fields
from toypack import KV1, STATE1, toy_pack

G = 10 ** 9
W_HOST = dict(name="weights.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=48 * G)
E_CACHE = dict(name="experts.cache", addressing="global", residency="device", format="nvfp4", layers=[0], bytes=8 * G)


def tier_bucket(ncol=8, *, wparts=None, fixed=256 * 10 ** 6, scratch=512 * 10 ** 6, slot=0, block=10 ** 6, block_rows=16,
                maxctx=4096, role="target", variant="v0", host_rows=(W_HOST,), dev_rows=(E_CACHE,)):
    res = dict(fixed=fixed, scratch=scratch, slot=slot, slots=ncol, block=block, block_rows=block_rows)
    if wparts is not None:
        res["wparts"] = dict(wparts)
    else:
        res.update(wset=variant, weights=12 * G)
    return dict(id=f"{role}.sku.K1.{ncol}.{maxctx}", role=role, variant=variant, sku="sku", ncol=ncol, batch=True,
                lanes=ncol, maxctx=maxctx, resident=res, state_groups=list(STATE1) + list(dev_rows) + list(host_rows))


@pytest.mark.parametrize("wparts,free,hf,want_ok,want_base,err", [
    # 12 GB device weights (4 GB shared + 8 GB hot cache) + 48 GB host weights: device fit ignores the 48 GB host tier
    ({"shared": 4 * G, "hot_cache": 8 * G}, 24 * G, 64 * G, True, 12 * G + 768 * 10 ** 6, None),
    # Insufficient host RAM refuses even when device VRAM has plenty of headroom
    ({"shared": 4 * G, "hot_cache": 8 * G}, 24 * G, 32 * G, False, None, r"48\.00 GB of host memory .* 32\.00 GB available"),
    # Unknown host RAM (None) skips the host check and sizes device VRAM only
    ({"shared": 4 * G, "hot_cache": 8 * G}, 24 * G, None, True, 12 * G + 768 * 10 ** 6, None),
    # All weights on host (empty device wparts): device weight bytes are 0, host RAM is still enforced
    ({}, 4 * G, 64 * G, True, 768 * 10 ** 6, None),
    ({}, 4 * G, 16 * G, False, None, r"48\.00 GB of host memory .* 16\.00 GB available"),
    # Device VRAM too small for the 12 GB hot cache + shared weights refuses on device memory
    ({"shared": 4 * G, "hot_cache": 8 * G}, 12 * G, 64 * G, False, None, r"on the device \(weights 12\.00 GB"),
])
def test_fit_separates_device_resident_from_host_tier(wparts, free, hf, want_ok, want_base, err):
    b = tier_bucket(wparts=wparts)
    if want_ok:
        pb, res = PF.fit([b], 0, free, margin=G, host_free=hf)
        assert res is not None and want_base < res <= free - G
        if pb is not None:
            assert res == want_base + pb * b["resident"]["block"]
    else:
        with pytest.raises(PM.PackError, match=err):
            PF.fit([b], 0, free, margin=G, host_free=hf)


def test_fit_checks_host_memory_without_resident_and_host_need_sums_by_variant_and_role():
    b_no_res = dict(tier_bucket(), resident=None)
    assert PF.fit([b_no_res], 0, None, host_free=64 * G) == (None, None)
    with pytest.raises(PM.PackError, match="of host memory"):
        PF.fit([b_no_res], 0, None, host_free=16 * G)
    # Two buckets of the same (variant, role) deduplicate global host weights; a drafter sharing the variant sums its own
    t2 = tier_bucket(ncol=2, variant="v0", role="target")
    t8 = tier_bucket(ncol=8, variant="v0", role="target")
    d1 = tier_bucket(ncol=1, variant="v0", role="drafter",
                     host_rows=(dict(name="draft.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=2 * G),))
    assert PF.host_need([t2, t8]) == 48 * G
    assert PF.host_need([t2, t8, d1]) == 50 * G


def _multi_sku_manifest(tmp_path, key, mocklib):
    def mut(m):
        minor_fields(m)
        for b in m["buckets"]:
            if b["role"] == "target":
                b["resident"] = dict(wparts={"shared": 4 * G, "hot_cache": 8 * G}, fixed=256 * 10 ** 6, scratch=512 * 10 ** 6,
                                     slot=0, slots=b["ncol"], block=10 ** 6, block_rows=16)
                b["state_groups"] = list(STATE1) + [dict(E_CACHE), dict(W_HOST)]
        full_req = dict(m["buckets"][0]["requires"], arch="sm_90a", cc="9.0", sms=132, name="card_full")
        full_bs = []
        for b in list(m["buckets"]):
            if b["role"] == "target":
                fb = dict(b, id=b["id"].replace(".mock.", ".full."), sku="full", requires=full_req, maxctx=512,
                          resident=dict(wparts={"all": 60 * G}, fixed=128 * 10 ** 6, scratch=256 * 10 ** 6,
                                        slot=0, slots=b["ncol"], block=10 ** 6, block_rows=16),
                          state_groups=list(STATE1))
                full_bs.append(fb)
        m["buckets"] += full_bs
        m["arches"] = {"sm_120a": dict(platform="cuda", cc="12.0"), "sm_90a": dict(platform="cuda", cc="9.0")}
        m["hw"]["full"] = m["hw"]["mock"]
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=mut)
    return pack, PV.verify(pack, trusted=(key.kid,))


@pytest.mark.parametrize("cc,sms,hf,runs,weights,host_fixed,max_ctx,why", [
    # Tiered SKU: reports 12 GB device resident weights and 48 GB host weights, runs with 64 GB RAM
    ("12.0", 170, 64 * G, True, 12 * G, 48 * G, 256, None),
    # Tiered SKU: refused when available host RAM is below 48 GB
    ("12.0", 170, 32 * G, False, 12 * G, 48 * G, 256, "of host memory"),
    # Full-device SKU: does not inherit the tiered SKU's 48 GB host need and runs on 8 GB RAM
    ("9.0", 132, 8 * G, True, 60 * G, 0, 512, None),
    # No device queried: reports union maxima across SKUs with runs=None
    (None, None, None, None, 60 * G, 48 * G, 512, None),
])
def test_plan_reports_resident_and_sku_scoped_host_tier(tmp_path, key, mocklib, cc, sms, hf, runs, weights, host_fixed, max_ctx, why):
    _, m = _multi_sku_manifest(tmp_path, key, mocklib)
    dev = None if cc is None else dict(name="toy", cc=cc, sms=sms, smem_block=101376, cuda="12.8", arch_ok=PS.cuda_arch_ok)
    q4 = next(v for v in PS.plan(m, dev, host_free=hf) if v["id"] == "q4")
    assert q4["runs"] is runs and q4["max_ctx"] == max_ctx
    assert q4["resident"]["weights"] == weights and q4["state"]["host"]["fixed"] == host_fixed
    assert (q4["why"] is None) if why is None else (why in q4["why"])


def test_pack_runs_enforces_host_memory(tmp_path, key, mocklib, monkeypatch, capsys):
    pack, _ = _multi_sku_manifest(tmp_path, key, mocklib)
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    monkeypatch.setattr(PS, "device", lambda i=None: dict(platform="cuda", name="card", cc="12.0", sms=170, smem_block=1,
                                                         cuda="12.8", arch_ok=PS.cuda_arch_ok))
    monkeypatch.setattr(PF, "host_free", lambda: 64 * G)
    with pytest.raises(SystemExit) as ok:
        cli.main(["pack", "runs", pack])
    assert ok.value.code == 0 and json.loads(capsys.readouterr().out)["runs"] is True
    monkeypatch.setattr(PF, "host_free", lambda: 16 * G)
    with pytest.raises(SystemExit) as no:
        cli.main(["pack", "runs", pack])
    j = json.loads(capsys.readouterr().out)
    assert no.value.code == 3 and j["runs"] is False and "of host memory" in j["why"]


def test_open_steps_down_on_host_memory_and_refuses_before_extracting_blobs(tmp_path, key, mocklib, monkeypatch):
    h_glob = dict(name="weights.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=4096)
    h_req = dict(name="host.req", addressing="request", residency="host", format="f32", layers=[0], bytes=1024)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(rows(h_glob, h_req)))
    # ncol=8 needs 4096 + 8*1024 = 12288 B; ncol=2 needs 4096 + 2*1024 = 6144 B
    monkeypatch.setenv("GCK_MOCK_HOST_BYTES", "4096")
    monkeypatch.setattr(PF, "host_free", lambda: 16384)
    be = GcBackend(pack, w, B=8, sku="mock", trusted=(key.kid,))
    assert be.bucket["ncol"] == 8 and be.host_bytes == 4096
    be.close()

    monkeypatch.setattr(PF, "host_free", lambda: 8192)
    be2 = GcBackend(pack, w, B=8, sku="mock", trusted=(key.kid,))
    assert be2.bucket["ncol"] == 2 and be2.host_bytes == 4096
    be2.close()

    # Too little host RAM for any width: PackError (not OutOfMemory), refused before extracting blobs
    ensured = []
    monkeypatch.setattr(PV.Staged, "ensure", lambda self, bs: ensured.append(bs))
    monkeypatch.setattr(PF, "host_free", lambda: 4095)
    with pytest.raises(PM.PackError, match="of host memory") as exc:
        GcBackend(pack, w, B=8, sku="mock", trusted=(key.kid,))
    assert not isinstance(exc.value, OutOfMemory) and exc.value.code == "refused" and ensured == []


def test_spec_pair_falls_back_to_target_alone_when_pair_exceeds_host_memory(tmp_path, key, mocklib, monkeypatch):
    h_t = dict(name="weights.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=4096)
    h_d = dict(name="draft.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=4096)

    def mut(m):
        m["buckets"].append(dict(m["buckets"][0], id="target.mock.K1.2.256", ncol=2, batch=True, io=None))
        minor6(rows(h_t))(m)
        for b in m["buckets"]:
            if b["role"] == "drafter":
                b["state_groups"] = [dict(h_d)]
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", spec=True, mutate=mut)
    monkeypatch.setattr(PF, "host_free", lambda: 6000)   # fits target alone (4096), not target + drafter (8192)
    be = GcBackend(pack, w, drafter_weights=dw, B=1, sku="mock", trusted=(key.kid,))
    try:
        assert not be.spec and be.spec_note and "of host memory" in be.spec_note
    finally:
        be.close()


@pytest.mark.parametrize("mock_bytes,lib_kind,refused", [
    ("4096", "17", None),
    ("4097", "17", "the runtime holds 4097 host bytes, its buckets declare 4096"),
    ("0", "12", r"cannot report host_bytes \(needs gc\.h 1\.6\+"),
])
def test_declared_validates_host_bytes_and_requires_abi_1_6(tmp_path, key, mocklib, mocklib12, monkeypatch, mock_bytes, lib_kind, refused):
    h_glob = dict(name="weights.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=4096)
    lib = mocklib if lib_kind == "17" else mocklib12
    pack, w, _ = toy_pack(str(tmp_path), key, lib, abi="3.6.0", mutate=minor6(rows(h_glob)))
    monkeypatch.setenv("GCK_MOCK_HOST_BYTES", mock_bytes)
    monkeypatch.setattr(PF, "host_free", lambda: 1 << 30)
    if refused is None:
        be = GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)
        assert be.host_bytes == 4096 and be.layout.host_bytes == 4096
        be.close()
    else:
        with pytest.raises(PM.PackError, match=refused):
            GcBackend(pack, w, sku="mock", trusted=(key.kid,), B=2)


def test_declared_refuses_truncated_pre_1_6_layout_when_host_declared():
    b = dict(id="t", role="target", variant="v0", kv="f16", spec_caps=dict(paged_kv=True),
             state_groups=list(STATE1) + [dict(name="weights.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=4096)])
    lo = GA.Layout(size=176, layers=1, kv_heads=1, head_dim=1, block_size=4, num_blocks=4, kv_bytes=64, host_bytes=0)
    with pytest.raises(PM.PackError, match=r"cannot report host_bytes \(needs gc\.h 1\.6\+"):
        GA.declared(lo, [b], paged=True, host=4096, minor=6, abi_minor=6)
    lo.size = C.sizeof(GA.Layout)
    lo.host_bytes = 4096
    GA.declared(lo, [b], paged=True, host=4096, minor=6, abi_minor=6)


def test_pack_check_passes_with_host_weights_and_device_global_cache(tmp_path, key, mocklib, monkeypatch):
    h_glob = dict(name="weights.host", addressing="global", residency="host", format="nvfp4", layers=[0], bytes=4096)
    d_glob = dict(name="experts.cache", addressing="global", residency="device", format="nvfp4", layers=[0], bytes=2048)
    monkeypatch.setenv("GCK_MOCK_HOST_BYTES", "4096")
    monkeypatch.setattr(PF, "host_free", lambda: 1 << 30)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, abi="3.6.0", mutate=minor6(rows(h_glob, d_glob)))
    r = CK.check(pack, w, trusted=(key.kid,), sku="mock")
    assert r["targets"] and not r["failures"], r
    # Minor 5 pack without resident keeps plan resident=None
    m5 = dict(buckets=[dict(id="t", role="target", variant="q4", sku="mock", maxctx=256, ncol=2, batch=True, kv_groups=KV1)],
              variants=dict(q4=dict(weights=[0])), model=dict(weights=[dict(file="w.gguf", bytes=100)]))
    assert PS.plan(m5)[0]["resident"] is None
