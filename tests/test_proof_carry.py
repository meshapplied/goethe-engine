"""Per-bucket proof carry in pack check: deterministic bucket_proof_key, skipping unchanged buckets, fail-closed invalidation and
backward compatibility with index build, api.Model, pack verify and --cells."""
import json
import os
import shutil

import pytest

from goethe_engine.pack import build as B
from goethe_engine import check as CK
from goethe_engine.pack import cli as PC, manifest as PM, verify as PV
from goethe_engine import __version__, api
from goethe_engine.pack import index as I, sign
from toypack import DRAFT, KV1, TARGET, gguf

CAPS = dict(verify=["linear"], tree_mask=False, verify_widths=[4], max_nodes=4, max_beam=1, recurrent_commit=[],
            accept=["exact"], round_step=False, state_restore=False, paged_kv=False, checkpoints="none")
NO_SPEC = dict(CAPS, verify=[], verify_widths=[], max_nodes=1, accept=[], paged_kv=True)
BASE_T = dict(prefill_invariant=True, determinism="batch_invariant", act="a8", kv="f16", io=dict(bounds={}), variant_of=None, klass=None,
              variants=[], platform="cuda", mesh={}, kv_groups=KV1)


def build_toy(d, key, mocklib, *, plans=None, spec_pairs=False, policy_k="3", policy_k2="3"):
    """Build a signed minor-5 toy pack with separate per-bucket plan blobs so tests can mutate one bucket by 1 byte."""
    d = str(d)
    os.makedirs(d, exist_ok=True)
    shutil.copy(mocklib, os.path.join(d, "libgck.so"))
    w, dw = os.path.join(d, "w.gguf"), os.path.join(d, "d.gguf")
    gguf(w, TARGET)
    gguf(dw, DRAFT)
    ps = dict(p2='{"b":2}', p8='{"b":8}')
    if spec_pairs:
        ps.update(pv='{"b":"v"}', pw='{"b":"w"}', pd='{"b":"d"}')
    if plans:
        ps.update(plans)
    plan_files = {}
    for name, body in ps.items():
        fn = f"{name}.json"
        open(os.path.join(d, fn), "w").write(body)
        plan_files[name] = fn
    buckets = [
        dict(BASE_T, suffix="2.256", role="target", variant="q4", contract="K1", ncol=2, lanes=2, batch=True, maxctx=256,
             plan="p2", spec_caps=NO_SPEC, invariant_over=["batch", "chunk"]),
        dict(BASE_T, suffix="8.256", role="target", variant="q4", contract="K1", ncol=8, lanes=8, batch=True, maxctx=256,
             plan="p8", spec_caps=NO_SPEC, invariant_over=["batch", "chunk"]),
    ]
    variants = [dict(id="q4", quant="q4_k_m", source=dict(hf_repo="org/toy-GGUF", revision="0" * 40),
                     files=["w.gguf"], keys=["general.architecture"])]
    spec_entries = []
    if spec_pairs:
        variants.append(dict(id="d", quant="q8_0", source=dict(hf_repo="org/toy-GGUF", revision="0" * 40),
                             files=["d.gguf"], keys=["general.architecture"]))
        buckets += [
            dict(BASE_T, suffix="4v.256", role="target", variant="q4", contract="K1", ncol=4, lanes=1, batch=False, maxctx=256,
                 plan="pv", spec_caps=CAPS, invariant_over=["chunk"]),
            dict(BASE_T, suffix="4w.256", role="target", variant="q4", contract="K1", ncol=4, lanes=1, batch=False, maxctx=256,
                 plan="pw", spec_caps=CAPS, invariant_over=["chunk"]),
            dict(BASE_T, suffix="1.256", role="drafter", variant="d", contract="K1", ncol=1, lanes=1, batch=False, maxctx=256,
                 plan="pd", spec_caps=NO_SPEC, invariant_over=[]),
        ]
        spec_entries = [
            dict(name="ar-v", target="K1.4v.256", drafter="K1.1.256", policy=dict(kind="ar", K=policy_k)),
            dict(name="ar-w", target="K1.4w.256", drafter="K1.1.256", policy=dict(kind="ar", K=policy_k2)),
        ]
    spec = dict(
        abi="3.5.0",
        requires=[],
        model=dict(name="org/toy", type="decoder"),
        runtime=dict(kind="gc-c", version=1),
        contracts=["K1"],
        skus=[dict(sku="mock", arch="sm_120a", cc="12.0", lib="libgck.so", requires=dict(sms=170, smem_block=1, name="toy"))],
        variants=variants,
        plans=plan_files,
        buckets=buckets,
        spec=spec_entries,
    )
    sp = os.path.join(d, "spec.json")
    json.dump(spec, open(sp, "w"))
    out = os.path.join(d, "toy.gcpack")
    B.build(sp, out, key.priv, cuda="12.8")
    return out, w, dw


def spy_opens(monkeypatch):
    """Record every api.Model open (drafter is not None, numerics, B, bucket, spec)."""
    opened, init = [], api.Model.__init__

    def wrap(self, *a, **k):
        opened.append((k.get("drafter") is not None, k.get("numerics"), k.get("B"), k.get("bucket"), k.get("spec")))
        return init(self, *a, **k)

    monkeypatch.setattr(api.Model, "__init__", wrap)
    return opened


@pytest.mark.parametrize("spec_pairs", [False, True])
def test_unchanged_buckets_carry_proof_and_skip_rerunning(tmp_path, key, mocklib, monkeypatch, capsys, spec_pairs):
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    pack, w, dw = build_toy(tmp_path / "p1", key, mocklib, spec_pairs=spec_pairs)
    w_args = [w, dw] if spec_pairs else [w]
    with pytest.raises(SystemExit) as first:
        PC.main(["check", pack, "--weights", *w_args, "--sku", "mock"])
    assert first.value.code == 0
    r1 = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    want_buckets = sorted(set(r1["targets"]) | set(r1["pairs"]))
    assert r1["carried_buckets"] == []
    assert set(r1["bucket_proof_keys"]) == set(want_buckets)
    assert all(PM.HEX.match(v) for v in r1["bucket_proof_keys"].values())

    # Re-running pack check beside the existing PACK.check.json carries every bucket and opens 0 handles.
    opened = spy_opens(monkeypatch)
    capsys.readouterr()
    with pytest.raises(SystemExit) as second:
        PC.main(["check", pack, "--weights", *w_args, "--sku", "mock"])
    err = capsys.readouterr().err
    r2 = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert second.value.code == 0 and opened == [] and "opened the pack 0 times" in err
    assert r2["carried_buckets"] == want_buckets
    assert r2["bucket_proof_keys"] == r1["bucket_proof_keys"]
    assert {k: r2[k] for k in ("targets", "pairs", "proved", "failures")} == {k: r1[k] for k in ("targets", "pairs", "proved", "failures")}


def test_tolerance_bucket_requires_a_carried_kl_result(monkeypatch):
    bid = "target.mock.K1.8.256"
    bucket = dict(id=bid, role="target", requires={"arch": "sm_120a"}, batch=True, lanes=8, determinism="tolerance", act="a8", kv="f16",
                  invariant_over=[], spec_caps={})
    m = {"buckets": [bucket], "spec": []}
    monkeypatch.setattr(CK, "bucket_proof_key", lambda *args, **kwargs: "f" * 64)
    prior = dict(targets=[bid], pairs=[], bucket_proof_keys={bid: "f" * 64}, proved={})

    assert CK._carryable(prior, m, "sm_120a") == {}
    prior["tol"] = {bid: CK.TOL_KL + 0.01}
    assert CK._carryable(prior, m, "sm_120a") == {}
    prior["tol"] = {bid: 0.0}
    assert CK._carryable(prior, m, "sm_120a") == {bid: "f" * 64}

    # Paired tolerance buckets and batch_invariant buckets do not record tol and must still carry without it.
    prior_no_tol = dict(targets=[bid], pairs=[], bucket_proof_keys={bid: "f" * 64}, proved={})
    assert CK._carryable(prior_no_tol, {"buckets": [bucket], "spec": [{"target": bid}]}, "sm_120a") == {bid: "f" * 64}
    inv_bucket = dict(bucket, prefill_invariant=True, determinism="batch_invariant", invariant_over=["batch"])
    prior_inv = dict(targets=[bid], pairs=[], bucket_proof_keys={bid: "f" * 64}, proved={bid: ["batch"]})
    assert CK._carryable(prior_inv, {"buckets": [inv_bucket], "spec": []}, "sm_120a") == {bid: "f" * 64}


def test_one_byte_change_invalidates_only_changed_bucket_and_carries_untouched(tmp_path, key, mocklib, monkeypatch):
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))

    # 1. Target-only pack: flip 1 byte in K1.8.256's plan -> K1.2.256 carries, K1.8.256 re-runs.
    p1, w1, _ = build_toy(tmp_path / "t1", key, mocklib)
    with pytest.raises(SystemExit) as e1:
        PC.main(["check", p1, "--weights", w1, "--sku", "mock"])
    assert e1.value.code == 0
    prior = p1 + ".check.json"
    k1 = json.load(open(prior))["arches"]["sm_120a"]["bucket_proof_keys"]

    p2, w2, _ = build_toy(tmp_path / "t2", key, mocklib, plans=dict(p8='{"b":9}'))
    opened = spy_opens(monkeypatch)
    with pytest.raises(SystemExit) as e2:
        PC.main(["check", p2, "--weights", w2, "--sku", "mock", "--prior", prior])
    assert e2.value.code == 0
    r2 = json.load(open(p2 + ".check.json"))["arches"]["sm_120a"]
    assert r2["carried_buckets"] == ["target.mock.K1.2.256"]
    assert r2["bucket_proof_keys"]["target.mock.K1.2.256"] == k1["target.mock.K1.2.256"]
    assert r2["bucket_proof_keys"]["target.mock.K1.8.256"] != k1["target.mock.K1.8.256"]
    assert any(b == 8 for _, _, b, _, _ in opened) and not any(b == 2 for _, _, b, _, _ in opened), opened

    # Prove K1.8.256 genuinely re-runs device checks (catches a batch skew).
    monkeypatch.setenv("GCK_MOCK_BATCH_SKEW", "1")
    r_skew = CK.check(p2, w2, trusted=(key.kid,), sku="mock", prior=prior)
    assert any("not batch invariant" in f and "K1.8.256" in f for f in r_skew["failures"]), r_skew
    monkeypatch.delenv("GCK_MOCK_BATCH_SKEW")

    # 2. Paired pack: flip 1 byte in pair K1.4w.256's plan -> K1.4v.256, K1.2.256, K1.8.256 all carry; only K1.4w.256 re-runs.
    sp1, sw1, sdw1 = build_toy(tmp_path / "s1", key, mocklib, spec_pairs=True)
    r_sp1 = CK.check(sp1, sw1, sdw1, trusted=(key.kid,), sku="mock")
    assert not r_sp1["failures"]

    sp2, sw2, sdw2 = build_toy(tmp_path / "s2", key, mocklib, spec_pairs=True, plans=dict(pw='{"b":"W"}'))
    opened = spy_opens(monkeypatch)
    r_sp2 = CK.check(sp2, sw2, sdw2, trusted=(key.kid,), sku="mock", prior=r_sp1)
    assert not r_sp2["failures"]
    assert r_sp2["carried_buckets"] == ["target.mock.K1.2.256", "target.mock.K1.4v.256", "target.mock.K1.8.256"]
    pair_opens = [bkt for is_pair, _, _, bkt, _ in opened if is_pair]
    assert pair_opens == ["target.mock.K1.4w.256"], opened
    assert not any(not is_pair and b in (2, 8) for is_pair, _, b, _, _ in opened), opened

    # 3. Pair spec policy change (same files): invalidates only that pair bucket.
    sp3, sw3, sdw3 = build_toy(tmp_path / "s3", key, mocklib, spec_pairs=True, policy_k2="2")
    opened = spy_opens(monkeypatch)
    r_sp3 = CK.check(sp3, sw3, sdw3, trusted=(key.kid,), sku="mock", prior=r_sp1)
    assert not r_sp3["failures"]
    assert r_sp3["carried_buckets"] == ["target.mock.K1.2.256", "target.mock.K1.4v.256", "target.mock.K1.8.256"]
    assert [bkt for is_pair, _, _, bkt, _ in opened if is_pair] == ["target.mock.K1.4w.256"]

    # 4. Changing base ladder bucket K1.2.256 invalidates both K1.2.256 and K1.8.256 (which loads K1.2.256 in its ladder),
    # while untouched speculative pairs still carry.
    sp4, sw4, sdw4 = build_toy(tmp_path / "s4", key, mocklib, spec_pairs=True, plans=dict(p2='{"b":22}'))
    r_sp4 = CK.check(sp4, sw4, sdw4, trusted=(key.kid,), sku="mock", prior=r_sp1)
    assert not r_sp4["failures"]
    assert r_sp4["carried_buckets"] == ["target.mock.K1.4v.256", "target.mock.K1.4w.256"]


@pytest.mark.parametrize("case,want_carried", [
    ("engine", []),
    ("arch", []),
    ("failed", []),
    ("missing_keys", []),
    ("malformed_all_keys", []),
    ("malformed_one_key", ["target.mock.K1.2.256"]),
    ("missing_proved", ["target.mock.K1.2.256"]),
    ("bad_json", []),
    ("bad_sig", []),
])
def test_mismatch_or_malformed_prior_fails_closed(tmp_path, key, mocklib, monkeypatch, case, want_carried):
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    pack, w, _ = build_toy(tmp_path / "p", key, mocklib)
    with pytest.raises(SystemExit) as e:
        PC.main(["check", pack, "--weights", w, "--sku", "mock"])
    assert e.value.code == 0
    prior_path = str(tmp_path / "prior.check.json")
    doc = json.load(open(pack + ".check.json"))
    rec = doc["arches"]["sm_120a"]
    if case == "engine":
        rec["engine"] = "0.0.0-old"
    elif case == "arch":
        doc["arches"] = {"sm_90a": rec}
    elif case == "failed":
        rec["failures"] = ["prior failure"]
    elif case == "missing_keys":
        rec.pop("bucket_proof_keys")
    elif case == "malformed_all_keys":
        rec["bucket_proof_keys"] = "not-a-dict"
    elif case == "malformed_one_key":
        rec["bucket_proof_keys"]["target.mock.K1.8.256"] = "not-a-sha256"
    elif case == "missing_proved":
        rec["proved"]["target.mock.K1.8.256"] = []
    if case == "bad_json":
        open(prior_path, "w").write("{broken json")
    else:
        raw = json.dumps(doc).encode()
        open(prior_path, "wb").write(raw)
        if case == "bad_sig":
            open(prior_path + ".sig", "wb").write(key.sign(raw + b"tamper"))

    opened = spy_opens(monkeypatch)
    r = CK.check(pack, w, trusted=(key.kid,), sku="mock", prior=prior_path)
    assert not r["failures"]
    assert r["carried_buckets"] == want_carried
    assert len(opened) > 0, f"{case}: fail-closed check must run uncarried buckets on the device"


def test_tampered_pack_blob_or_missing_signature_is_refused_before_carry(tmp_path, key, mocklib):
    pack, w, _ = build_toy(tmp_path / "p", key, mocklib)
    r1 = CK.check(pack, w, trusted=(key.kid,), sku="mock")
    assert not r1["failures"]
    # Flip 1 byte in the trailing blob bytes of the container without touching the manifest.
    raw = bytearray(open(pack, "rb").read())
    raw[-1] ^= 0xFF
    bad_pack = str(tmp_path / "bad.gcpack")
    open(bad_pack, "wb").write(raw)
    shutil.copy(pack + ".sig", bad_pack + ".sig")
    with pytest.raises(PM.PackError):
        CK.check(bad_pack, w, trusted=(key.kid,), sku="mock", prior=r1)
    os.remove(bad_pack + ".sig")
    with pytest.raises(PM.PackError, match="no signature"):
        CK.check(bad_pack, w, trusted=(key.kid,), sku="mock", prior=r1)


def test_backward_compatible_with_index_model_verify_and_cells(tmp_path, key, mocklib, monkeypatch):
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    pack, w, dw = build_toy(tmp_path / "p", key, mocklib, spec_pairs=True)
    with pytest.raises(SystemExit) as e1:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock"])
    assert e1.value.code == 0
    # Second run carries all buckets from existing PACK.check.json.
    with pytest.raises(SystemExit) as e2:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock"])
    assert e2.value.code == 0
    rec = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert rec["engine"] == __version__ and len(rec["carried_buckets"]) == 4

    # pack verify, index build, api.Model and --cells all work cleanly on the carried record.
    assert PV.verify(pack, trusted=(key.kid,))["arch"] == "sm_120a"
    ix = I.build([pack], 1, "2099-01-01T00:00:00Z", key.priv, str(tmp_path / "site"), trusted=(key.kid,))
    assert len(ix["entries"]) == 1 and ix["entries"][0]["arch"] == "sm_120a"
    with api.Model(pack, w, drafter=dw, sku="mock", trusted=(key.kid,)) as mo:
        assert mo.backend.record(pack)["carried_buckets"] == rec["carried_buckets"]
    with pytest.raises(SystemExit) as e3:
        PC.main(["check", pack, "--weights", w, dw, "--sku", "mock", "--cells"])
    assert e3.value.code == 0
    rec_cells = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert rec_cells["cells"] is True and "spec" in rec_cells and "ttft" in rec_cells
    assert rec_cells["bucket_proof_keys"] == rec["bucket_proof_keys"]
    assert rec_cells["carried_buckets"] == rec["carried_buckets"]
