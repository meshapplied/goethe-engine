"""Fail-closed load of a signed v3 pack: manifest signature, pinned key, blob hashes, variants, ABI, arch, runtime, partial files."""
import json
import os

import pytest

from goethe_engine.pack import branch as PB, cli as PC, fit as PF, manifest as PM, select as PS, verify as PV
from goethe_engine.pack import sign
from toypack import day1, toy_pack


def test_loader_is_the_pinned_abi():
    assert PM.ABI == "3.0.0" and PM.MAGIC == b"GCPACK3\n" and PM.SCHEMA == "gc-pack" and list(PM.RUNTIMES) == ["gc-c"]


def test_caps_and_numerics_of_a_bucket(toy, key):
    m = PV.verify(toy[0], trusted=(key.kid,))
    b = PS.select(m, sku="mock", B=8)
    assert PM.numerics_of(m, b) == dict(contract="K1", bodies={}, desc=None, determinism=b["determinism"])
    assert PM.caps_of_bucket(b)["tree"] and PM.caps_of_bucket(b)["taps"] == {"result_norm": 4}


def test_other_majors_refused_newer_minor_read():
    with pytest.raises(PM.PackError, match="major"):
        PM.validate(dict(schema=PM.SCHEMA, abi="2.1.0"))
    with pytest.raises(PM.PackError):
        PM.validate(dict(schema="other", abi="3.0.0"))
    with pytest.raises(PM.PackError, match="lacks"):
        PM.validate(dict(schema=PM.SCHEMA, abi="3.7.0"))  # a newer minor parses; this one lacks its fields


def minor_fields(m):
    """The fields every published minor requires (model.name from 1, desc.quant and source from 2, requires from 3, buckets' lanes from 4,
    the day-one fields from 5)."""
    m["model"]["name"] = "toy"
    for v in m["variants"].values():
        v.update(desc=dict(quant="q4_0"), source=dict(hf_repo="org/toy", revision="0" * 40))
    m["requires"] = []
    for b in m["buckets"]:
        b["lanes"] = PS.lanes(b)
    if PM.semver(m["abi"])[1] >= 5:
        day1(m)


@pytest.mark.parametrize("abi", ["3.0.0", "3.1.0", "3.2.0", "3.3.0", "3.4.0", "3.5.0", "3.6.0"])
def test_every_published_abi_minor_still_loads(tmp_path, key, mocklib, abi):
    """Each ABI 3 minor a published pack uses (a new published minor is added here); a reader that stops loading one fails."""
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi=abi, mutate=minor_fields)
    assert PV.verify(pack, trusted=(key.kid,))["abi"] == abi


@pytest.mark.parametrize("abi,requires,refused", [
    ("3.3.0", ["no_such_feature"], "no_such_feature"),     # a feature this engine lacks: refused, named
    ("3.3.0", sorted(PM.FEATURES), None),                   # every feature it implements: loads
    ("3.3.0", [], None),                                   # [] declares none
    ("3.3.0", None, "required from minor 3"),              # absent from minor 3: refused
    ("3.3.0", "round_step", "list of engine features"),    # not a list
    ("3.2.0", None, None),                                 # absent before minor 3: no requirement
    ("3.2.0", ["no_such_feature"], "no_such_feature"),     # listed at an older minor: still honoured
])
def test_requires_refuses_a_feature_this_engine_lacks(tmp_path, key, mocklib, abi, requires, refused):
    def fields(m):
        minor_fields(m)
        m.pop("requires") if requires is None else m.update(requires=requires)
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi=abi, mutate=fields)
    if refused is None:
        PV.verify(pack, trusted=(key.kid,))
    else:
        with pytest.raises(PM.PackError, match=refused):
            PV.verify(pack, trusted=(key.kid,))


@pytest.mark.parametrize("abi,lanes,want", [
    ("3.4.0", 3, 3),                          # the field, not ncol 2 of a batch bucket
    ("3.4.0", None, "required from minor 4"),  # absent from minor 4: refused, never derived from ncol or the id
    ("3.4.0", 0, "required from minor 4"),
    ("3.4.0", True, "required from minor 4"),
    ("3.2.0", None, 2),                       # before minor 4: derived, a batch bucket's columns
    ("3.2.0", 3, 3),
])
def test_lanes_is_the_buckets_field_from_minor_4(tmp_path, key, mocklib, abi, lanes, want):
    def fields(m):
        minor_fields(m)
        b = m["buckets"][0]
        b.pop("lanes") if lanes is None else b.update(lanes=lanes)
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, abi=abi, mutate=fields)
    if isinstance(want, str):
        with pytest.raises(PM.PackError, match=want):
            PV.verify(pack, trusted=(key.kid,))
    else:
        assert PS.lanes(PV.verify(pack, trusted=(key.kid,))["buckets"][0]) == want


def test_manifest_model_must_be_an_object(tmp_path, key, mocklib):
    # A manifest whose top-level "model" field is present but not an object (a fuzz-found
    # shape: the model.weights check used to call .get() on it unconditionally and crash
    # with an AttributeError instead of a PackError).
    def fields(m):
        minor_fields(m)
        m["model"] = 0
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, mutate=fields)
    with pytest.raises(PM.PackError, match="model is not an object"):
        PV.verify(pack, trusted=(key.kid,))


def test_manifest_buckets_and_spec_entries_must_be_objects(tmp_path, key, mocklib):
    # Fuzz-found: buckets[] and spec[] entries were read with .get()/indexing before
    # anything checked they were objects, so a scalar in either position crashed with an
    # AttributeError/TypeError instead of a clean PackError.
    def bad_bucket(m):
        minor_fields(m)
        m["buckets"][0] = 0
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, mutate=bad_bucket)
    with pytest.raises(PM.PackError, match="bucket is not an object"):
        PV.verify(pack, trusted=(key.kid,))

    def bad_spec(m):
        minor_fields(m)
        m["spec"] = [0]
    pack, _, _ = toy_pack(str(tmp_path / "b"), key, mocklib, mutate=bad_spec)
    with pytest.raises(PM.PackError, match="spec entry is not an object"):
        PV.verify(pack, trusted=(key.kid,))


def test_bucket_and_variant_sub_objects_must_be_objects(tmp_path, key, mocklib):
    # Same bug class as the two tests above, found by extending the fuzz coverage past the
    # fields it had already caught: every bucket sub-field read with .get()/indexing as an
    # object (requires, files, io, spec_caps, mesh) and a variant's desc could each be a
    # scalar and crash the loader with AttributeError/TypeError instead of a clean refusal.
    for key_name, bad in (
        ("requires", "requires is not an object"),
        ("files", "files is not an object"),
        ("io", "io is not an object"),
        ("spec_caps", "spec_caps is not an object"),
        ("mesh", "mesh is not an object"),
    ):
        def fields(m, key_name=key_name):
            minor_fields(m)
            m["buckets"][0][key_name] = "not-an-object"
        pack, _, _ = toy_pack(str(tmp_path / key_name), key, mocklib, mutate=fields)
        with pytest.raises(PM.PackError, match=bad):
            PV.verify(pack, trusted=(key.kid,))

    def bad_desc(m):
        minor_fields(m)
        next(iter(m["variants"].values()))["desc"] = "not-an-object"
    pack, _, _ = toy_pack(str(tmp_path / "desc"), key, mocklib, mutate=bad_desc)
    with pytest.raises(PM.PackError, match="desc is not an object"):
        PV.verify(pack, trusted=(key.kid,))

    def bad_policy(m):
        minor_fields(m)
        m["spec"] = [{"target": "x", "drafter": "y", "policy": "not-an-object"}]
    pack, _, _ = toy_pack(str(tmp_path / "policy"), key, mocklib, mutate=bad_policy)
    with pytest.raises(PM.PackError, match="policy is not an object"):
        PV.verify(pack, trusted=(key.kid,))


# --- fail-closed load: signature, key, hashes, ABI, arch, runtime

def test_toy_pack_loads_and_verifies(toy, key):
    m = PV.verify(toy[0], trusted=(key.kid,), arch="sm_120a")
    assert m["runtime"]["kind"] == "gc-c"


def test_default_allow_list_is_pinned_and_refuses(toy):
    assert isinstance(sign.TRUSTED_KEY_IDS, tuple)
    with pytest.raises(PM.PackError, match="allow-list"):
        PV.verify(toy[0])


def test_missing_and_bad_signature_refused(toy, key):
    sig = toy[0] + ".sig"
    good = open(sig, "rb").read()
    j = json.loads(good)
    j["sig"] = j["sig"][:-8] + "AAAAAAA="
    open(sig, "wb").write(json.dumps(j).encode())
    with pytest.raises(PM.PackError, match="does not verify|malformed"):
        PV.verify(toy[0], trusted=(key.kid,))
    os.remove(sig)
    with pytest.raises(PM.PackError, match="no signature"):
        PV.verify(toy[0], trusted=(key.kid,))


def _rewrite(pack, edit):
    """Re-write the pack file with (header, manifest bytes, blobs) edited by edit(hdr, manifest, blobs) -> (hdr or None, manifest, blobs)."""
    raw = open(pack, "rb").read()
    n = int.from_bytes(raw[8:16], "little")
    hdr = json.loads(raw[16:16 + n])
    base = 16 + n
    man = raw[base + hdr["manifest"][0]:base + hdr["manifest"][0] + hdr["manifest"][1]]
    blobs = {h: raw[base + o:base + o + l] for h, (o, l, *_) in hdr["blobs"].items()}
    man, blobs = edit(man, blobs)
    PV.frame(pack, man, blobs)


def test_altered_manifest_refused(toy, key):
    _rewrite(toy[0], lambda man, blobs: (man.replace(b'"ncol": 8', b'"ncol": 9'), blobs))
    with pytest.raises(PM.PackError, match="does not verify"):
        PV.verify(toy[0], trusted=(key.kid,))


def test_swapped_manifest_signature_refused(tmp_path, key, mocklib):
    a = toy_pack(str(tmp_path / "a"), key, mocklib)[0]
    b = toy_pack(str(tmp_path / "b"), key, mocklib, mutate=lambda m: m["compiler"].update(commit="1" * 40))[0]
    os.replace(b + ".sig", a + ".sig")                 # a valid signature of another manifest
    with pytest.raises(PM.PackError, match="does not verify"):
        PV.verify(a, trusted=(key.kid,))


def test_altered_container_header_refused(toy, key):
    raw = bytearray(open(toy[0], "rb").read())
    n = int.from_bytes(raw[8:16], "little")
    hdr = json.loads(bytes(raw[16:16 + n]))
    h = sorted(hdr["blobs"])[0]
    hdr["blobs"][h][0] += 1                            # an altered offset: the bytes read no longer hash to the blob's name
    hb = json.dumps(hdr).encode()
    open(toy[0], "wb").write(raw[:8] + len(hb).to_bytes(8, "little") + hb + raw[16 + n:])
    with pytest.raises(PM.PackError, match="does not hash|out of range|truncated"):
        PV.verify(toy[0], trusted=(key.kid,))


def test_a_v2_container_is_not_a_pack(tmp_path, key):
    f = str(tmp_path / "x.gcpack")
    open(f, "wb").write(b"GCPACK2\n" + (2).to_bytes(8, "little") + b"{}")
    with pytest.raises(PM.PackError, match="magic"):
        PV.verify(f, trusted=(key.kid,))


def test_unpinned_key_refused(toy, key):
    with pytest.raises(PM.PackError, match="allow-list"):
        PV.verify(toy[0], trusted=("0" * 64,))


def test_blob_not_hashing_to_its_name_refused_even_if_signed(tmp_path, key, mocklib):
    pack = toy_pack(str(tmp_path), key, mocklib)[0]

    def flip(man, blobs):
        h = sorted(blobs)[0]
        return man, dict(blobs, **{h: blobs[h] + b"x"})
    _rewrite(pack, flip)
    with pytest.raises(PM.PackError, match="does not hash"):
        PV.verify(pack, trusted=(key.kid,))

    def drop(man, blobs):
        return man, {k: v for k, v in blobs.items() if k != sorted(blobs)[0]}
    _rewrite(pack, drop)
    with pytest.raises(PM.PackError, match="missing"):
        PV.verify(pack, trusted=(key.kid,))


def test_not_a_gcpack_refused(tmp_path, key):
    f = str(tmp_path / "x.gcpack")
    open(f, "wb").write(b"not a pack at all")
    with pytest.raises(PM.PackError, match="magic"):
        PV.verify(f, trusted=(key.kid,))


def test_arch_abi_runtime_refused(tmp_path, key, mocklib):
    t = (key.kid,)
    d = str(tmp_path / "a")
    os.makedirs(d)
    pack = toy_pack(d, key, mocklib)[0]
    with pytest.raises(PM.PackError, match="arch"):
        PV.verify(pack, trusted=t, arch="sm_90a")
    for kw, pat in ((dict(abi="2.0.0"), "major"), (dict(runtime="mystery-rt"), "runtime")):
        d = str(tmp_path / pat)
        os.makedirs(d)
        with pytest.raises(PM.PackError, match=pat):
            PV.verify(toy_pack(d, key, mocklib, **kw)[0], trusted=t)


def test_unsigned_pack_is_refused_even_with_env_override(toy, monkeypatch):
    os.remove(toy[0] + ".sig")
    monkeypatch.setenv("GOETHE_ENGINE_ALLOW_UNSIGNED", "1")
    with pytest.raises(PM.PackError, match="no signature"):
        PV.verify(toy[0])


def test_write_is_the_only_writer():
    # write (checked) and frame (raw container, for tests of refused packs) are the one way to make a pack; no builder-side helpers.
    assert callable(PV.write) and callable(PV.frame)
    assert not any(hasattr(mod, n) for mod in (PM, PV, PS, PF, PB, PC) for n in ("add_blob", "bucket_entry", "bucket_files", "RUNTIME", "load", "blobs"))


# --- staging: verify then load the same bytes

def test_stage_is_private_and_independent_of_the_source(toy, key):
    import stat, hashlib
    st = PV.stage(toy[0], trusted=(key.kid,))
    assert stat.S_IMODE(os.stat(st.dir).st_mode) == 0o700
    assert st.keyid == key.kid and len(st.manifest_sha256) == 64
    open(toy[0], "ab").write(b"tamper")   # the source changes after staging
    h = sorted(os.listdir(os.path.join(st.dir, "blobs")))[0]
    assert hashlib.sha256(open(os.path.join(st.dir, "blobs", h), "rb").read()).hexdigest() == h
    d = PB.materialize(st, PS.select(st.manifest, sku="mock", B=2))
    assert d.startswith(st.dir)
    st.close()
    assert not os.path.exists(st.dir or "/nonexistent-dir")


def test_failed_stage_leaves_no_dir(toy, key, tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile
    tempfile.tempdir = None
    os.remove(toy[0] + ".sig")
    with pytest.raises(PM.PackError):
        PV.stage(toy[0], trusted=(key.kid,))
    assert [d for d in os.listdir(tmp_path) if d.startswith("goethe-engine-")] == []
    tempfile.tempdir = None


def test_symlinks_refused(toy, key, tmp_path):
    os.symlink(toy[0], str(tmp_path / "l.gcpack"))
    os.symlink(toy[0] + ".sig", str(tmp_path / "l.gcpack.sig"))
    with pytest.raises(PM.PackError, match="symlink"):
        PV.stage(str(tmp_path / "l.gcpack"), trusted=(key.kid,))
    os.rename(toy[0] + ".sig", str(tmp_path / "s"))
    os.symlink(str(tmp_path / "s"), toy[0] + ".sig")
    with pytest.raises(PM.PackError, match="symlink"):
        PV.stage(toy[0], trusted=(key.kid,))


def test_overlong_component_refused_before_the_filesystem_sees_it(tmp_path, key, mocklib):
    """A path component over MAX_NAME bytes is a pack-format refusal (safe_rel), not an uncaught ENAMETOOLONG from
    materialize()'s os.link when a staged pack is later run."""
    def bad(m):
        for b in m["buckets"]:
            b["files"]["a" * 300] = b["files"]["libgck.so"]
    with pytest.raises(PM.PackError, match="bad file entry"):
        PV.verify(toy_pack(str(tmp_path), key, mocklib, mutate=bad)[0], trusted=(key.kid,))
    assert PM.safe_rel("a" * 255) and not PM.safe_rel("a" * 256), "the cap is exactly MAX_NAME bytes per component"


@pytest.mark.parametrize("name", ["../x", "/abs/x", "a/../b", "a//b", "./a", "a/./b", "a\\b", "", "a\0b", "a\ud800b"])
def test_traversal_names_refused(tmp_path, key, mocklib, name):
    def bad(m):
        for b in m["buckets"]:
            b["files"][name] = b["files"]["libgck.so"]
    with pytest.raises(PM.PackError, match="bad file entry"):
        PV.verify(toy_pack(str(tmp_path), key, mocklib, mutate=bad)[0], trusted=(key.kid,))


def test_oversized_json_refused_before_parsing(toy, key, monkeypatch):
    monkeypatch.setattr(PM, "MAX_JSON", 100)
    with pytest.raises(PM.PackError, match="larger than"):
        PV.stage(toy[0], trusted=(key.kid,))
    monkeypatch.undo()
    open(toy[0] + ".sig", "ab").write(b" " * sign.MAX_SIG)
    with pytest.raises(PM.PackError, match="larger than|too large"):
        PV.stage(toy[0], trusted=(key.kid,))


def test_cli_verify_prints_json(toy, key, monkeypatch, capsys):
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    PC.main(["verify", toy[0], "--arch", "sm_120a"])
    j = json.loads(capsys.readouterr().out)
    assert j["ok"] and j["keyid"] == key.kid and j["buckets"] == 2 and len(j["manifest_sha256"]) == 64 and j["variants"] == ["alt", "d", "q4"]
    with pytest.raises(SystemExit, match="REFUSED"):
        PC.main(["verify", toy[0], "--arch", "sm_90a"])


def test_weights_must_not_be_world_writable(toy, key):
    m = PS.for_variant(PV.verify(toy[0], trusted=(key.kid,)), "q4")
    PS.check_weights(m, [toy[1]])
    os.chmod(toy[1], 0o666)
    with pytest.raises(PM.PackError, match="world-writable"):
        PS.check_weights(m, [toy[1]])


def test_the_weights_choose_the_variant_by_structure(tmp_path, key, mocklib):
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, alt=True)
    m = PV.verify(pack, trusted=(key.kid,))
    alt = str(tmp_path / "alt.gguf")
    assert PS.pick_variant(m, [w]) == "q4" and PS.pick_variant(m, [alt]) == "alt"
    from toypack import gguf
    gguf(str(tmp_path / "other.gguf"), [("a.weight", [64, 9], 12), ("b.weight", [64], 0)])      # another tensor type: no variant
    with pytest.raises(PM.PackError, match="a.weight"):
        PS.pick_variant(m, [str(tmp_path / "other.gguf")])
    mv = PS.for_variant(m, "alt")
    assert {b["variant"] for b in mv["buckets"]} == {"alt"} and PS.select(mv, sku="mock", B=2)["id"].endswith(".alt")
    with pytest.raises(PM.PackError, match="not the structure"):                      # the other variant's model under this variant
        PS.check_weights(PS.for_variant(m, "q4"), [alt])


def test_a_pair_has_a_variant_per_role(tmp_path, key, mocklib):
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True)
    m = PV.verify(pack, trusted=(key.kid,))
    assert PS.pick_variant(m, [w]) == "q4" and PS.pick_variant(m, [dw], "drafter") == "d"
    mv = PS.for_variant(m, "q4", "d")
    assert len(mv["buckets"]) == 2 and len(mv["spec"]) == 1
    PS.check_weights(mv, [w], [dw])
    with pytest.raises(PM.PackError, match="drafter weight files are needed"):
        PS.check_weights(mv, [w])


# --- partial files: only the chosen branch's blobs are read

def _hole(pack, blob_hash):
    """Zero the bytes of one blob in place (a download hole)."""
    raw = bytearray(open(pack, "rb").read())
    n = int.from_bytes(raw[8:16], "little")
    o, l = json.loads(bytes(raw[16:16 + n]))["blobs"][blob_hash]
    raw[16 + n + o:16 + n + o + l] = b"\0" * l
    open(pack, "wb").write(raw)


def test_partial_file_serves_the_branch_whose_blobs_are_present(tmp_path, key, mocklib):
    import hashlib
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, alt=True)
    _hole(pack, hashlib.sha256(b"alt-plan").hexdigest())                 # the alt branch's own blob is a hole
    with pytest.raises(PM.PackError, match="does not hash"):              # the full check refuses the file
        PV.verify(pack, trusted=(key.kid,))
    st = PV.stage(pack, trusted=(key.kid,), defer=True)                   # the q4 branch does not touch it
    m = PS.for_variant(st.manifest, "q4")
    st.ensure(PS.ladder(m, PS.select(m, sku="mock", B=8)))
    with pytest.raises(PM.PackError, match="does not hash"):
        st.ensure([b for b in st.manifest["buckets"] if b["variant"] == "alt"])
    st.close()


def test_pack_need_lists_exactly_the_branch_ranges(tmp_path, key, mocklib, capsys):
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, alt=True)
    raw = open(pack, "rb").read()
    n = int.from_bytes(raw[8:16], "little")
    hdr = json.loads(raw[16:16 + n])
    end = 16 + n + hdr["manifest"][0] + hdr["manifest"][1]
    prefix = tmp_path / "prefix"
    prefix.write_bytes(raw[:end])                                       # only the header and the manifest were downloaded
    d = tmp_path / "model"
    d.mkdir()
    os.link(w, d / "w.gguf")
    PC.main(["need", str(prefix), "--model-dir", str(d), "--sku", "mock"])
    j = json.loads(capsys.readouterr().out)
    import hashlib
    assert j["prefix"] == dict(off=0, len=end) and len(j["manifest_sha256"]) == 64
    assert all(hashlib.sha256(raw[r["off"]:r["off"] + r["len"]]).hexdigest() == r["sha256"] for r in j["ranges"]) and j["ranges"]
    # a model whose structure no variant has is refused
    from toypack import gguf
    gguf(str(tmp_path / "x.gguf"), [("zzz", [1], 0)])
    (tmp_path / "bad").mkdir()
    os.link(tmp_path / "x.gguf", tmp_path / "bad" / "x.gguf")
    with pytest.raises(SystemExit, match="not a model this pack was compiled for"):
        PC.main(["need", str(prefix), "--model-dir", str(tmp_path / "bad"), "--sku", "mock"])


def test_verify_partial_checks_the_manifest_signature_and_the_branch(tmp_path, key, mocklib, monkeypatch, capsys):
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib)
    d = tmp_path / "m"
    d.mkdir()
    os.link(w, d / "w.gguf")
    PC.main(["verify", pack, "--partial", "--model-dir", str(d), "--sku", "mock"])
    j = json.loads(capsys.readouterr().out)
    assert j["ok"] and j["weights"] == ["w.gguf"]
    h = sorted(PV.stage(pack, trusted=(key.kid,), defer=True).blobs)[0]
    _hole(pack, h)
    with pytest.raises(SystemExit, match="does not hash"):
        PC.main(["verify", pack, "--partial", "--model-dir", str(d), "--sku", "mock"])


def test_verify_and_need_without_sku_take_every_sku_of_the_branch(tmp_path, key, mocklib, monkeypatch, capsys):
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))

    def two_skus(m):
        m["buckets"] += [dict(b, id=b["id"] + "_2", sku="mock2") for b in m["buckets"] if b["variant"] == "q4"]
        m["hw"]["mock2"] = m["hw"]["mock"]
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, mutate=two_skus)
    d = tmp_path / "m"
    d.mkdir()
    os.link(w, d / "w.gguf")
    PC.main(["verify", pack, "--partial", "--model-dir", str(d)])
    assert json.loads(capsys.readouterr().out)["weights"] == ["w.gguf"]
    raw = open(pack, "rb").read()
    n = int.from_bytes(raw[8:16], "little")
    hdr = json.loads(raw[16:16 + n])
    prefix = tmp_path / "prefix"
    prefix.write_bytes(raw[:16 + n + hdr["manifest"][0] + hdr["manifest"][1]])
    PC.main(["need", str(prefix), "--model-dir", str(d)])
    every = {r["sha256"] for r in json.loads(capsys.readouterr().out)["ranges"]}
    PC.main(["need", str(prefix), "--model-dir", str(d), "--sku", "mock"])
    assert {r["sha256"] for r in json.loads(capsys.readouterr().out)["ranges"]} <= every


def test_pinned_key_is_the_release_key():
    pem = ("-----BEGIN PUBLIC KEY-----\nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEcvBeilUyHdQbvn9eHVjUZkn0Og4n\n"
           "QvHAoaZr1KzcHGsBptYLZktabraS2V1K6eC6lDlagNe/6mOmPCcYLkK4kg==\n-----END PUBLIC KEY-----\n")
    assert sign.key_id(pem.encode()) in sign.TRUSTED_KEY_IDS


def test_contract_and_body_labels_are_opaque():
    def bk(i, c, **kw):
        return dict(id=i, role="target", sku="s", contract=c, ncol=1, batch=False, maxctx=8, bodies=kw.get("bodies"))
    m = dict(contracts=["Zq", "Yp"], runtime=dict(kind="gc-c", version=1), buckets=[bk("a", "Yp"), bk("b", "Zq", bodies={"f": "w9"})],
             contract_desc={"Zq": "text"})
    b = PS.select(m, sku="s")
    assert b["id"] == "b"                                    # default = first label the pack lists, any string
    assert PS.select(m, sku="s", contract="Yp")["id"] == "a"  # exact-string match
    assert PM.numerics_of(m, b) == dict(contract="Zq", bodies={"f": "w9"}, desc="text", determinism=None)
    assert PS.usable(m, b) == ""


def test_pair_target_advertises_device_acceptance_by_io_or_spec_caps(tmp_path, key, mocklib):
    """gc-c buckets carry no io: the pair's target says it through spec_caps.accept (pack ABI 1.1, additive)."""
    def via(how):
        def mut(m):
            t = m["buckets"][0]
            t["io"] = None
            t["spec_caps"] = dict(t["spec_caps"], accept=how)
        return mut
    for i, (how, ok) in enumerate((([], False), (["exact"], True))):
        pack, _, _ = toy_pack(str(tmp_path / str(i)), key, mocklib, spec=True, mutate=via(how))
        if ok:
            assert PV.verify(pack, trusted=(key.kid,))["spec"]
        else:
            with pytest.raises(PM.PackError, match="device acceptance"):
                PV.verify(pack, trusted=(key.kid,))


def test_prefill_bucket_is_beside_the_ladder_never_in_it(tmp_path, key, mocklib):
    """A non-batch W column bucket marked "prefill" is found by PS.prefill (widest wins) and is not a ladder step or a
    selectable decode bucket."""
    def mut(m):
        b = dict(m["buckets"][1], id="target.mock.K1.8v.256", batch=False, prefill=8)
        w = dict(m["buckets"][1], id="target.mock.K1.32v.256", ncol=32, batch=False, prefill=32)
        m["buckets"] += [b, w]
    pack, _, _ = toy_pack(str(tmp_path), key, mocklib, mutate=mut)
    m = PV.verify(pack, trusted=(key.kid,))
    b = PS.select(m, sku="mock", B=8)
    assert b["id"] == "target.mock.K1.8.256"
    assert [x["id"] for x in PS.ladder(m, b)] == ["target.mock.K1.2.256", "target.mock.K1.8.256"]
    assert PS.prefill(m, b)["id"] == "target.mock.K1.32v.256"
    assert PS.prefill(m, dict(b, maxctx=512)) is None


def test_prefill_bucket_is_the_cheapest_total_for_the_prompt_length():
    """Several priced prefill buckets: the least sum of chunk prices (step_us_kv by KV extent over
    step_us) for the prompt length the handle opens for; one unpriced candidate or no plen: the widest (the one-bucket behavior)."""
    base = dict(sku="s", contract="c", role="target", maxctx=8192, batch=False, ncol=1)
    w64 = dict(base, id="w64", prefill=64, step_us=2500.0)                                 # 25.6k tok/s
    w512 = dict(base, id="w512", prefill=512, step_us=32600.0, step_us_kv=[[1024, 8150.0]])  # 15.7k at L128, 63k at L1k
    b = dict(base, id="bi8", batch=True, ncol=8)
    m = dict(buckets=[b, w64, w512])
    assert PS.prefill(m, b, 128)["id"] == "w64"
    assert PS.prefill(m, b, 1000)["id"] == "w512"
    assert PS.prefill(m, b)["id"] == "w512"
    assert PS.prefill_us(w512, 1024) == 2 * 8150.0 and PS.prefill_us(w512, 1536) == 2 * 8150.0 + 32600.0
    m["buckets"][1] = {k: v for k, v in w64.items() if k != "step_us"}
    assert PS.prefill(m, b, 128)["id"] == "w512"
    assert PS.prefill(m, dict(b, batch=False), 128) is None


def test_single_stream_bucket_is_the_cheapest_predicted_step_of_any_contract():
    """B 1 takes the bucket of least step_us among the contracts' B 1 buckets (names opaque); without prices a 1 column non-batch
    bucket; a batch bucket is never one by shape alone."""
    def bk(i, c, n, batch, us=None):
        return dict(id=i, role="target", sku="s", contract=c, ncol=n, batch=batch, maxctx=8, **({"step_us": us} if us else {}))
    m = dict(contracts=["Zq", "Yp"], runtime=dict(kind="gc-c", version=1),
             buckets=[bk("z2", "Zq", 2, True, 900.0), bk("z8", "Zq", 8, True, 950.0), bk("y1", "Yp", 1, False, 700.0)])
    assert PS.single_stream(m, sku="s")["id"] == "y1"
    m["buckets"][2]["step_us"] = 1000.0
    assert PS.single_stream(m, sku="s")["id"] == "z2"           # priced: the cheaper contract wins, whatever its shape
    m["buckets"][0].pop("step_us")
    assert PS.single_stream(m, sku="s")["id"] == "y1"           # an unpriced bucket is not ranked
    m["buckets"][0]["step_us"] = 900.0
    assert PS.single_stream(m, sku="s", contract="Yp")["id"] == "y1"
    for b in m["buckets"]:
        b.pop("step_us")
    assert PS.single_stream(m, sku="s")["id"] == "y1"           # unpriced: the 1 column bucket
    m["buckets"].pop()
    assert PS.single_stream(m, sku="s") is None
    assert PS.select(m, sku="s", B=2)["id"] == "z2"


def test_numerics_request_selects_by_capability_records():
    """--numerics / --act / --kv pick buckets from their determinism, act and kv records (opaque contract names); no match names the
    missing capability."""
    def bk(i, c, n, det, act, batch=True, kv="f16"):
        return dict(id=i, role="target", sku="s", contract=c, ncol=n, batch=batch, maxctx=8, determinism=det, act=act, kv=kv)
    m = dict(contracts=["Hh", "Aa", "Ee"], runtime=dict(kind="gc-c", version=1),
             buckets=[bk("h2", "Hh", 2, "batch_invariant", "a16"), bk("a2", "Aa", 2, "batch_invariant", "a8"),
                      bk("e1", "Ee", 1, "exact", None, batch=False)])
    pick = lambda B, **kw: PS.select(m, sku="s", B=B, want=PS.wanted(single=B == 1, **kw))["id"]
    assert pick(2) == "h2"                          # default tolerance: an invariant bucket meets it, a16 where a bucket has it
    assert pick(2, act="a8") == "a2"
    assert PS.single_stream(m, sku="s", want=PS.wanted("reference", single=True))["id"] == "e1"
    assert PS.select(m, sku="s", B=2, want=PS.wanted("tolerance"))["id"] == "h2"
    m["contracts"].append("Tt")                   # a tolerance contract, listed last: only a tolerance request reaches it
    m["buckets"].append(bk("t2", "Tt", 2, "tolerance", "a8"))
    assert PS.select(m, sku="s", B=2, want=PS.wanted("tolerance"))["id"] == "h2"        # unpriced: the pack's order
    m["buckets"][-1]["step_us"], m["buckets"][0]["step_us"] = 5.0, 9.0
    assert PS.select(m, sku="s", B=2, want=PS.wanted("tolerance"))["id"] == "t2"        # the fastest bucket that meets it
    assert PS.select(m, sku="s", B=2, want=PS.wanted("invariant"))["id"] == "h2"        # invariant is opt-in and never the tolerance bucket
    assert PS.select(m, sku="s", B=2)["id"] == "h2"
    only = dict(m, contracts=["Tt"], buckets=[m["buckets"][-1]])
    with pytest.raises(PM.PackError):
        PS.select(only, sku="s", B=2)               # never implicit, even as the only bucket
    assert PS.select(only, sku="s", B=2, contract="Tt")["id"] == "t2"
    with pytest.raises(PM.PackError, match="kv=fp8.*the pack has"):
        PS.need_bucket(m, "s", PS.wanted(kv="fp8"), "kv=fp8")
    with pytest.raises(PM.PackError, match="act"):
        PS.wanted(act="a4")

    # single_stream: a tolerance request takes the priced-fastest bucket that meets it; unpriced, the pack's order
    m_ss = dict(contracts=["Hh", "Tt"], runtime=dict(kind="gc-c", version=1),
                buckets=[bk("h1", "Hh", 1, "batch_invariant", "a16", batch=False),
                         bk("t1", "Tt", 1, "tolerance", "a8", batch=False)])
    assert PS.single_stream(m_ss, sku="s", want=PS.wanted("invariant", single=True))["id"] == "h1"
    assert PS.single_stream(m_ss, sku="s", want=PS.wanted("tolerance", single=True))["id"] == "h1"
    m_ss["buckets"][1]["step_us"], m_ss["buckets"][0]["step_us"] = 3.0, 4.0
    assert PS.single_stream(m_ss, sku="s", want=PS.wanted("tolerance", single=True))["id"] == "t1"

    # kv=auto prefers f16 when both exist and falls back to fp8 on fp8-only packs; explicit kv stays strict
    m_both = dict(contracts=["Hh"], runtime=dict(kind="gc-c", version=1),
                  buckets=[bk("a_fp8", "Hh", 1, "batch_invariant", "a16", batch=False, kv="fp8"),
                           bk("z_f16", "Hh", 1, "batch_invariant", "a16", batch=False, kv="f16")])   # fp8 first by id and order
    assert PS.select(m_both, sku="s", B=1, want=PS.wanted(kv="auto", single=True))["id"] == "z_f16"
    assert PS.single_stream(m_both, sku="s", want=PS.wanted(kv="auto", single=True))["id"] == "z_f16"
    assert PS.select(m_both, sku="s", B=1, want=PS.wanted(kv="fp8", single=True))["id"] == "a_fp8"
    m_fp8 = dict(contracts=["Hh"], runtime=dict(kind="gc-c", version=1),
                 variants=dict(v=dict(structure=dict(kv={}, tensors=[]), weights=[0])),
                 buckets=[dict(bk("h_fp8", "Hh", 1, "batch_invariant", "a16", batch=False, kv="fp8"), variant="v")])
    assert PS.select(m_fp8, sku="s", B=1, want=PS.wanted(kv="auto", single=True))["id"] == "h_fp8"
    assert PS.single_stream(m_fp8, sku="s", want=PS.wanted(kv="auto", single=True))["id"] == "h_fp8"
    with pytest.raises(PM.PackError, match="kv=f16.*the pack has"):
        PS.need_bucket(m_fp8, "s", PS.wanted(kv="f16"), "kv=f16")
    both = m_both["buckets"]
    assert [b["id"] for b in PS.auto_kv(both, "auto")] == ["z_f16"], "kv=auto fetches only what select runs"
    assert PS.auto_kv(m_fp8["buckets"], "auto") == m_fp8["buckets"] and PS.auto_kv(both, "fp8") == both



def test_backend_runs_the_variant_the_weights_choose_and_refuses_other_weights(tmp_path, key, mocklib):
    from goethe_engine.backends.gc.backend import GcBackend
    from toypack import gguf
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, alt=True)
    for weights, want in ((w, "q4"), (str(tmp_path / "alt.gguf"), "alt")):
        be = GcBackend(pack, weights, B=2, sku="mock", trusted=(key.kid,))
        assert be.bucket["variant"] == want and be.m["variants"][want]["weights"]
        be.close()
    gguf(str(tmp_path / "other.gguf"), [("a.weight", [64, 8], 12), ("b.weight", [64], 0)])
    with pytest.raises(PM.PackError, match="not a model this pack was compiled for"):
        GcBackend(pack, str(tmp_path / "other.gguf"), B=2, sku="mock", trusted=(key.kid,))


def test_weight_files_may_be_resharded_reordered_and_are_found_by_tensor_name(tmp_path, key, mocklib):
    """The same tensors in two files, in the other order, give the structure the pack was compiled for; a missing, an extra and a duplicated
    tensor are refused naming it."""
    from toypack import TARGET, gguf
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib)
    m = PS.for_variant(PV.verify(pack, trusted=(key.kid,)), "q4")
    a, b = str(tmp_path / "s-b.gguf"), str(tmp_path / "s-a.gguf")
    gguf(a, TARGET[1:])                                       # b.weight alone
    gguf(b, TARGET[:1])                                       # a.weight alone
    PS.check_weights(m, [a, b])                                # shard count and order do not matter
    PS.check_weights(m, [b, a])
    with pytest.raises(PM.PackError, match="b.weight.*missing from this model"):
        PS.check_weights(m, [b])
    gguf(str(tmp_path / "extra.gguf"), [("c.weight", [4], 0)])
    with pytest.raises(PM.PackError, match="c.weight.*missing from the model the pack was compiled for"):
        PS.check_weights(m, [a, b, str(tmp_path / "extra.gguf")])
    with pytest.raises(PM.PackError, match="occurs twice"):
        PS.check_weights(m, [a, b, w])


# --- xz blobs: [off, len, "xz"], name = sha256 of the raw bytes

def _xz(pack, key, how, pin=True):
    """Re-write the toy pack with its first blob stored by how(raw) -> (stored bytes, codec), its raw size pinned and re-signed."""
    h0 = []

    def edit(man, blobs):
        h0.append(sorted(blobs)[0])
        if pin:
            m = json.loads(man)
            m["blob_raw"] = {h0[0]: len(blobs[h0[0]])}
            man = json.dumps(m, indent=1, sort_keys=True).encode() + b"\n"
        return man, dict(blobs, **{h0[0]: how(blobs[h0[0]])})
    _rewrite(pack, edit)
    key.sign_pack(pack)
    return h0[0]


def test_xz_blob_loads_with_a_pin_and_stored_still_does(tmp_path, key, mocklib):
    import lzma
    pack = toy_pack(str(tmp_path), key, mocklib)[0]
    _xz(pack, key, lambda b: (lzma.compress(b), "xz"))
    st = PV.stage(pack, trusted=(key.kid,))
    st.ensure(None)
    assert PV.verify(pack, trusted=(key.kid,))
    st.close()


def test_xz_bomb_refused_with_bounded_memory(tmp_path, key, mocklib, monkeypatch):
    import lzma, resource
    pack = toy_pack(str(tmp_path), key, mocklib)[0]
    z = lzma.LZMACompressor(lzma.FORMAT_XZ, preset=1)
    zero, bomb = bytes(1 << 24), []
    for _ in range(64):                                  # 1 GiB of zeros in a few KiB
        bomb.append(z.compress(zero))
    bomb.append(z.flush())
    monkeypatch.setattr(PM, "MAX_RAW", 256 << 20)
    _xz(pack, key, lambda b: (b"".join(bomb), "xz"))
    r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with pytest.raises(PM.PackError, match="inflates past"):
        PV.verify(pack, trusted=(key.kid,))
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0 < 200 * 1024     # KiB: far below the 1 GiB output


def test_xz_memlimit_truncated_and_wrong_codec_refused(tmp_path, key, mocklib, monkeypatch):
    import lzma
    big = lzma.compress(b"x" * 100, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 24}])
    for i, (how, err) in enumerate([(lambda b: (big, "xz"), "xz"), (lambda b: (lzma.compress(b)[:-9], "xz"), "xz"),
                                    (lambda b: (b, "gzip"), "codecs")]):
        pack = toy_pack(str(tmp_path / str(i)), key, mocklib)[0]
        _xz(pack, key, how)
        monkeypatch.setattr(PM, "XZ_MEM", 1 << 16 if i == 0 else 64 << 20)    # i = 0: the dictionary needs more than the limit
        with pytest.raises(PM.PackError, match=err):
            PV.verify(pack, trusted=(key.kid,))


def test_blob_raw_size_pin_is_signed_and_bounds_the_decode(tmp_path, key, mocklib, monkeypatch):
    import lzma
    pack = toy_pack(str(tmp_path), key, mocklib)[0]
    raw = open(pack, "rb").read()
    n = int.from_bytes(raw[8:16], "little")
    hdr = json.loads(raw[16:16 + n])
    h = sorted(hdr["blobs"])[0]
    o, l = hdr["blobs"][h][:2]
    b = raw[16 + n + o:16 + n + o + l]

    def build(pin, pack_):
        def edit(man, blobs):
            m = json.loads(man)
            m["blob_raw"] = {h: pin}
            return json.dumps(m, indent=1, sort_keys=True).encode() + b"\n", dict(blobs, **{h: (lzma.compress(b), "xz")})
        _rewrite(pack_, edit)
        sign_pack(pack_)
    sign_pack = key.sign_pack
    build(len(b), pack)
    PV.verify(pack, trusted=(key.kid,))                      # exact pin: loads
    build(len(b) - 1, pack)
    with pytest.raises(PM.PackError, match="inflates past"):
        PV.verify(pack, trusted=(key.kid,))
    build(len(b) + 1, pack)
    with pytest.raises(PM.PackError, match="pins"):
        PV.verify(pack, trusted=(key.kid,))


def test_xz_blob_without_a_signed_raw_size_is_refused_but_stored_unpinned_loads(tmp_path, key, mocklib):
    import lzma
    pack = toy_pack(str(tmp_path), key, mocklib)[0]
    PV.verify(pack, trusted=(key.kid,))                      # stored blobs, no `blobs` field: loads
    _xz(pack, key, lambda b: (lzma.compress(b), "xz"), pin=False)
    with pytest.raises(PM.PackError, match="without a raw size"):
        PV.verify(pack, trusted=(key.kid,))


def test_b1_takes_the_batch_ladder_when_only_it_has_a_prefill_bucket():
    """a 1 column stream bucket without a prompt chain yields to a batch bucket of the pack that has one (B 1 prompts run W tokens a launch)."""
    def bk(i, c, n, batch, **kw):
        return dict(id=i, role="target", sku="s", contract=c, ncol=n, batch=batch, maxctx=8, **kw)
    m = dict(contracts=["BI", "E0"], runtime=dict(kind="gc-c", version=1),
             buckets=[bk("bi2", "BI", 2, True), bk("e1", "E0", 1, False, step_us=700.0), bk("bi16", "BI", 16, False, prefill=16)])
    s = PS.single_stream(m, sku="s")
    assert s["id"] == "e1" and PS.prefill(m, s) is None
    assert PS.with_prefill(m, s, sku="s")["id"] == "bi2"
    m["buckets"].pop()                                          # no prefill bucket anywhere: the stream bucket stays
    assert PS.with_prefill(m, s, sku="s")["id"] == "e1"


def test_b1_non_batch_stream_of_the_prefill_contract_takes_the_batch_ladder():
    """a 1 column non-batch stream bucket of the same contract as the prefill chain has no chain of its own (the runtime refuses a
    chain beside a non-batch bucket): B 1 opens the 2 column batch bucket and its chain; without a batch bucket, no chain."""
    def bk(i, n, batch, **kw):
        return dict(id=i, role="target", sku="s", contract="BIH", ncol=n, batch=batch, maxctx=8, **kw)
    m = dict(contracts=["BIH"], runtime=dict(kind="gc-c", version=1),
             buckets=[bk("h1", 1, False), bk("h2", 2, True), bk("h128v", 128, False, prefill=128)])
    s = PS.single_stream(m, sku="s")
    assert s["id"] == "h1" and PS.prefill(m, s) is None
    b = PS.with_prefill(m, s, sku="s")
    assert b["id"] == "h2" and PS.prefill(m, b)["id"] == "h128v"
    assert [x["id"] for x in PS.ladder(m, b)] == ["h2"]
    m["buckets"].pop(1)                                         # no batch bucket: the stream bucket opens alone, no chain
    assert PS.with_prefill(m, s, sku="s")["id"] == "h1" and PS.prefill(m, s) is None


def test_numerics_keywords_resolve_and_the_default_is_tolerance():
    """four keywords; no old aliases (no released goethe passes them); the default is the tolerance tier."""
    from goethe_engine.core import numerics as NK
    assert [NK.resolve(k)[0] for k in NK.KEYWORDS] == ["tolerance", "invariant", "invariant", "reference"] and NK.DEFAULT == "tolerance"
    assert NK.resolve("invariant-hp") == ("invariant", "a16") and NK.resolve("invariant-hp", "a8") == ("invariant", "a8")
    for bad in ("bogus", "fast", "exact", "deterministic"):
        with pytest.raises(ValueError):
            NK.resolve(bad)
    assert callable(PS.wanted("reference")) and callable(PS.wanted("invariant-hp")) and callable(PS.wanted())


def test_manifest_limits_desc_broken_and_name(tmp_path, key, mocklib):
    """model.limits refuses a longer context with its why and caps the handle; a variant marked broken refuses unless allow_broken;
    a no-match refusal names each variant's desc and where other weights go; model.name is required from abi minor 1."""
    from goethe_engine.backends.gc.backend import GcBackend

    def mut(m):
        m["abi"] = "3.1.0"
        m["model"].update(name="toy", limits=[dict(maxctx=100, why="sparse FA not yet implemented: ctx > 100")])
        m["variants"]["q4"]["desc"] = dict(format="gguf", quant="q4_0", registry_key="toy")
    pack, w, dw = toy_pack(str(tmp_path / "a"), key, mocklib, mutate=mut)
    with pytest.raises(PM.PackError, match="context 200 > 100: sparse FA not yet implemented"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,), ctx=200)
    be = GcBackend(pack, w, sku="mock", trusted=(key.kid,))
    assert be.max_len == 100 and be.limit[0] == 100
    be.close()
    with pytest.raises(PM.PackError, match=r"variant q4 \[gguf q4_0 \(toy\)\].*build a variant for them"):
        GcBackend(pack, dw, sku="mock", trusted=(key.kid,))

    def broken(m):
        mut(m)
        m["variants"]["q4"]["desc"]["broken"] = "binding fix pending"
    pack, w, _ = toy_pack(str(tmp_path / "b"), key, mocklib, mutate=broken)
    with pytest.raises(PM.PackError, match="marked broken: binding fix pending"):
        GcBackend(pack, w, sku="mock", trusted=(key.kid,))
    GcBackend(pack, w, sku="mock", trusted=(key.kid,), allow_broken=True).close()

    def noname(m):
        mut(m)
        del m["model"]["name"]
    pack, _, _ = toy_pack(str(tmp_path / "c"), key, mocklib, mutate=noname)
    with pytest.raises(PM.PackError, match="model.name"):
        PV.verify(pack, trusted=(key.kid,))


def test_manifest_schema_describes_the_packs_the_loader_reads(tmp_path, key, mocklib):
    """spec/manifest.schema.json accepts the manifests the loader accepts (toy packs: decoder, spec pair) and catches a broken one."""
    import json as J
    import os as O
    from goethe_engine.core import params
    sch = J.load(open(O.path.join(O.path.dirname(PM.__file__), "schema", "manifest.schema.json")))
    for spec in (False, True):
        pack, _, _ = toy_pack(str(tmp_path / str(spec)), key, mocklib, spec=spec)
        m = PV.verify(pack, trusted=(key.kid,))
        assert params.errors(sch, m, "m") == []
    bad = dict(m, buckets=[dict(m["buckets"][0], files={"lib": "nothex"})])
    assert any("must match" in e for e in params.errors(sch, bad, "m"))


def test_device_refuses_an_empty_nvidia_smi_answer(monkeypatch):
    """nvidia-smi exiting 0 with nothing on stdout (no such device id) is a typed refusal, not an IndexError."""
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="", stderr=""))
    with pytest.raises(PM.PackError, match="nvidia-smi"):
        PS.device(0)
