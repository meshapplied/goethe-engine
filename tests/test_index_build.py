"""index build: one entry per (arch, target variant) whose model is that variant's source and files, the paired drafter under model.with;
the written index verifies and matches; a pack without per-variant sources is refused."""
import json
import math
import os
import shutil

import pytest

from goethe_engine.pack import build as B
from goethe_engine import check as CK
from goethe_engine.pack import cli as PC, manifest as PM, select as PS, verify as PV
from goethe_engine.pack import index as I, sign
from test_build import spec_dir
from test_pack import minor_fields
from toypack import parts, toy_pack

EXPIRES = "2099-01-01T00:00:00Z"


def spec_pack(tmp_path, key, lib, arches=(("mock", "sm_120a", "12.0"),), unpaired_target=False, attested=True, revision=None, requires=None,
              alone=False, second_pair=False):
    """A built, signed pack with target q4 (a verify bucket accepting drafts), drafter d and one speculative pair, on arches;
    unpaired_target adds target q8 with no pair (its source at revision when given); requires: the spec's requires list; alone: a
    2-lane q4 batch target alone (pack check runs it); second_pair: a second q4 pair on another target, after the first (a loader picks the first)."""
    sp = spec_dir(str(tmp_path / "s"), lib)
    spec = json.load(open(sp))
    if requires is not None:
        spec["requires"] = requires
    spec["skus"] = [dict(spec["skus"][0], sku=s, arch=a, cc=cc) for s, a, cc in arches]
    spec["buckets"] = [dict(spec["buckets"][1], suffix="8v.256", io=dict(accept=True), batch=False),
                       dict(spec["buckets"][0], suffix="1.256", role="drafter", variant="d", ncol=1, batch=False)] + ([spec["buckets"][0]] if alone else [])
    spec["spec"] = [dict(name="ar", target="K1.8v.256", drafter="K1.1.256", policy=dict(kind="ar", K="3"))]
    if second_pair:
        spec["buckets"].append(dict(spec["buckets"][0], suffix="8w.256"))
        spec["spec"].append(dict(spec["spec"][0], name="ar2", target="K1.8w.256"))
    if unpaired_target:
        q4 = next(v for v in spec["variants"] if v["id"] == "q4")
        spec["variants"].append(dict(q4, id="q8", quant="q8_0", files=[q4["files"][0].replace("w.gguf", "w8.gguf")],
                                     source=dict(q4["source"], **({} if revision is None else {"revision": revision}))))
        open(os.path.join(tmp_path / "s", spec["variants"][-1]["files"][0]), "wb").write(open(os.path.join(tmp_path / "s", q4["files"][0]), "rb").read() + b"\0")
        spec["buckets"].append(dict(spec["buckets"][0], suffix="8v.256.q8", variant="q8"))
    json.dump(spec, open(sp, "w"))
    out = str(tmp_path / "toy.gcpack")
    B.build(sp, out, key.priv, cuda="12.8")
    if attested:
        attest(out)
    return out, tmp_path / "s"


def test_entries_per_arch_and_target_with_the_drafter_and_the_index_verifies_and_matches(tmp_path, key, mocklib):
    pack, d = spec_pack(tmp_path, key, mocklib, arches=(("a", "sm_120a", "12.0"), ("b", "sm_89", "8.9")))
    ix = I.build([pack], 9, EXPIRES, key.priv, str(tmp_path / "site"), trusted=(key.kid,))
    assert [(e["arch"], e["model"]["structure"][0]["variant"]) for e in ix["entries"]] == [("sm_120a", "q4"), ("sm_89", "q4")]
    m = ix["entries"][0]["model"]
    assert (m["hf_repo"], m["format"], [f["name"] for f in m["files"]]) == ("org/toy-GGUF", "gguf", ["w.gguf"])
    assert [(w["role"], w["variant"], [f["name"] for f in w["files"]]) for w in m["with"]] == [("drafter", "d", ["d.gguf"])]
    raw, sig = (open(tmp_path / "site" / n, "rb").read() for n in ("index.json", "index.sig"))
    vix, _ = I.verify(raw, sig, trusted=(key.kid,))
    hit = I.match_dir(vix, str(d), "sm_120a")
    assert hit and hit[0]["variant"] == "q4" and hit[0]["file"] == "toy.gcpack"
    pl = {x["id"]: x for x in PS.plan(PV.check_manifest(PV._open_signed(pack, None, None, (key.kid,))[4]))}["q4"]
    assert [(e["max_ctx"], e["lanes"]) for e in vix["entries"]] == [(pl["max_ctx"], pl["lanes"])] * 2, "each entry carries its variant's plan numbers"
    with pytest.raises(I.IndexError_, match="max_ctx and lanes"):
        I.validate_entry(dict(vix["entries"][0], lanes=0), 0)


def test_an_entry_carries_the_spec_cell_of_each_pair_its_record_measured(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib)
    r = json.load(open(pack + ".check.json"))
    cell = dict(b=[1, 8], on_tok_s=[90.0, 400.0], off_tok_s=[50.0, 420.0])
    r["arches"]["sm_120a"]["spec"] = {t: cell for t in r["arches"]["sm_120a"]["pairs"]}
    json.dump(r, open(pack + ".check.json", "w"))
    es = I.entries(pack, trusted=(key.kid,))
    assert [e["spec"] for e in es] == [{"target.mock.K1.8v.256": cell}], es
    I.validate_entry(es[0], 0)


def test_a_target_lists_only_the_drafters_paired_with_it(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib, unpaired_target=True)
    assert {e["model"]["structure"][0]["variant"]: [w["variant"] for w in e["model"].get("with", [])] for e in I.entries(pack, trusted=(key.kid,))} == \
        {"q4": ["d"], "q8": []}


def test_a_pack_without_sources_is_refused_and_nothing_is_written(tmp_path, key, mocklib):
    m, data = parts(toy_pack(str(tmp_path / "src"), key, mocklib, sign=False)[0])
    old = str(tmp_path / "old.gcpack")
    PV.write(old, m, data.values())
    key.sign_pack(old)
    with pytest.raises(I.IndexError_, match="no source"):
        I.build([old], 9, EXPIRES, key.priv, str(tmp_path / "site"), trusted=(key.kid,))
    assert not os.path.exists(tmp_path / "site")


def test_model_with_must_name_drafters_with_their_files(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib)
    e = I.entries(pack, trusted=(key.kid,))[0]
    I.validate_entry(e, 0)
    bad = dict(e, model=dict(e["model"], **{"with": [dict(e["model"]["with"][0], role="projector")]}))
    with pytest.raises(I.IndexError_, match="model.with"):
        I.validate_entry(bad, 0)


def test_index_build_cli_then_verify(tmp_path, key, mocklib, capsys):
    pack, _ = spec_pack(tmp_path, key, mocklib)
    site = str(tmp_path / "site")
    assert I.main(["build", "--pack", pack, "--serial", "9", "--expires", EXPIRES, "--key", key.priv, "--out", site], trusted=(key.kid,)) == 0
    assert json.loads(capsys.readouterr().out)["entries"] == 1
    assert I.main(["verify", "--index", os.path.join(site, "index.json"), "--sig", os.path.join(site, "index.sig")], trusted=(key.kid,)) == 0


def test_a_pack_not_signed_by_a_trusted_key_is_refused(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib)
    with pytest.raises(PM.PackError, match="key"):
        I.entries(pack, trusted=("0" * 16,))
    open(pack + ".sig", "w").write("{}")
    with pytest.raises(PM.PackError):
        I.entries(pack, trusted=(key.kid,))



def test_a_current_index_keeps_its_other_entries_and_the_serial_must_go_up(tmp_path, key, mocklib):
    toy, _ = spec_pack(tmp_path, key, mocklib)
    other = str(tmp_path / "other.gcpack")
    for ext in ("", ".sig", ".check.json"):
        shutil.copy(toy + ext, other + ext)
    I.build([other, toy], 9, EXPIRES, key.priv, str(tmp_path / "v9"), trusted=(key.kid,))
    base = tuple(open(tmp_path / "v9" / n, "rb").read() for n in ("index.json", "index.sig"))
    ix = I.build([toy], 10, EXPIRES, key.priv, str(tmp_path / "v10"), trusted=(key.kid,), base=base)
    assert sorted(e["file"] for e in ix["entries"]) == ["other.gcpack", "toy.gcpack"], "the rebuilt pack's entry is replaced, the other kept"
    with pytest.raises(I.IndexError_, match="not above"):
        I.build([toy], 9, EXPIRES, key.priv, str(tmp_path / "v9b"), trusted=(key.kid,), base=base)
    with pytest.raises(I.IndexError_):
        I.build([toy], 11, EXPIRES, key.priv, str(tmp_path / "v11"), trusted=(key.kid,), base=(base[0] + b" ", base[1]))
    assert not os.path.exists(tmp_path / "v9b") and not os.path.exists(tmp_path / "v11")


def test_pack_sign_writes_a_signature_that_verifies(tmp_path, key, mocklib, capsys):
    toy, _ = spec_pack(tmp_path, key, mocklib)
    os.remove(toy + ".sig")
    PC.main(["sign", toy, "--key", key.priv])
    assert json.loads(capsys.readouterr().out)["keyid"] == key.kid
    PV.verify(toy, trusted=(key.kid,))



def attest(pack, failures=(), arches=None, engine=None):
    """A pack check record for each arch of the pack (or those given), as pack check writes it on each arch's device (engine: the
    goethe-engine that ran it; records from before 0.3.12 name none)."""
    import hashlib
    raw = PV.read_container_v(open(pack, "rb"), os.path.getsize(pack))[3]
    m = json.loads(raw)
    rec = {b["requires"]["arch"]: dict(pairs=[s["target"] for s in m["spec"]], failures=list(failures), **({"engine": engine} if engine else {}))
           for b in m["buckets"] if arches is None or b["requires"]["arch"] in arches}
    open(pack + ".check.json", "w").write(json.dumps(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), arches=rec)))


def test_a_spec_pack_is_listed_only_on_the_arches_its_check_passed(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib, arches=(("a", "sm_120a", "12.0"), ("b", "sm_89", "8.9")), attested=False)
    for fails in (None, ["t: seeds give the same tokens"]):
        if fails:
            attest(pack, fails)
        with pytest.raises(I.IndexError_, match="nothing to list"):
            I.entries(pack, trusted=(key.kid,))
    attest(pack, arches=("sm_120a",))
    left = []
    assert [e["arch"] for e in I.entries(pack, trusted=(key.kid,), left=left)] == ["sm_120a"] and left == ["q4 on sm_89: no passing pack check"]
    assert [(e["arch"], e["tier"]) for e in I.entries(pack, trusted=(key.kid,), untested=True)] == [("sm_120a", "base"), ("sm_89", "untested")]
    attest(pack, ["t: seeds give the same tokens"], arches=("sm_89",))
    assert [(e["arch"], e["tier"]) for e in I.entries(pack, trusted=(key.kid,), untested=True)] == [("sm_120a", "untested")], "a failed check is never listed"


def test_min_engine_is_raised_to_the_first_engine_with_every_required_feature(tmp_path, key, mocklib):
    f = sorted(PM.FEATURES)[0]
    assert {e["min_engine"] for e in I.entries(spec_pack(tmp_path / "a", key, mocklib, requires=[f])[0], trusted=(key.kid,), min_engine="0.3.0")} \
        == {PM.FEATURES[f]}, "an engine before the feature ignores requires: never offered the pack"
    assert {e["min_engine"] for e in I.entries(spec_pack(tmp_path / "b", key, mocklib, requires=[])[0], trusted=(key.kid,), min_engine="0.3.0")} \
        == {"0.3.0"}, "requires [] needs nothing"


def test_min_engine_is_never_below_the_engine_that_ran_the_pack_check(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib, attested=False)
    attest(pack, engine="0.3.12")
    with pytest.raises(I.IndexError_, match="below goethe-engine 0.3.12, which ran its pack check on sm_120a"):
        I.entries(pack, trusted=(key.kid,), min_engine="0.3.11")
    assert {e["min_engine"] for e in I.entries(pack, trusted=(key.kid,), min_engine="0.3.12")} == {"0.3.12"}
    attest(pack)
    assert {e["min_engine"] for e in I.entries(pack, trusted=(key.kid,), min_engine="0.3.0")} == {"0.3.0"}, "a record naming no engine leaves the flag"


def test_pack_check_records_the_engine_that_ran_it(tmp_path, key, mocklib, monkeypatch):
    from goethe_engine import __version__
    pack, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True)
    monkeypatch.setattr(CK, "check", lambda *a, **k: dict(arch="sm_120a", pairs=["t"], failures=[]))
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", w, dw])
    assert done.value.code == 0
    assert json.load(open(pack + ".check.json"))["arches"]["sm_120a"] == dict(pairs=["t"], failures=[], engine=__version__)


def test_a_variant_whose_source_pins_no_revision_is_left_out(tmp_path, key, mocklib):
    pack, _ = spec_pack(tmp_path, key, mocklib, unpaired_target=True, revision="")
    left = []
    assert [e["model"]["structure"][0]["variant"] for e in I.entries(pack, trusted=(key.kid,), left=left)] == ["q4"]
    assert left == ["q8: org/toy-GGUF pins no revision"]


def test_a_dropped_pack_leaves_the_index_and_a_drop_must_name_one_of_it(tmp_path, key, mocklib):
    old, _ = spec_pack(tmp_path / "o", key, mocklib)
    new, _ = spec_pack(tmp_path / "n", key, mocklib)
    os.rename(new, str(tmp_path / "n" / "new.gcpack"))
    for ext in (".sig", ".check.json"):
        os.rename(new + ext, str(tmp_path / "n" / "new.gcpack") + ext)
    new = str(tmp_path / "n" / "new.gcpack")
    I.build([old], 9, EXPIRES, key.priv, str(tmp_path / "v9"), trusted=(key.kid,))
    base = tuple(open(tmp_path / "v9" / n, "rb").read() for n in ("index.json", "index.sig"))
    ix = I.build([new], 10, EXPIRES, key.priv, str(tmp_path / "v10"), trusted=(key.kid,), base=base, drop=["toy.gcpack"])
    assert {e["file"] for e in ix["entries"]} == {"new.gcpack"}
    with pytest.raises(I.IndexError_, match="not in the current index"):
        I.build([new], 10, EXPIRES, key.priv, str(tmp_path / "v10b"), trusted=(key.kid,), base=base, drop=["nope.gcpack"])


@pytest.mark.parametrize("mode,ok", [("sample", True), ("argmax", False), (None, False)])
def test_pack_check_passes_a_round_that_samples_and_fails_one_that_ignores_or_refuses_it(tmp_path, key, mocklib, monkeypatch, mode, ok):
    if mode:
        monkeypatch.setenv("GCK_MOCK_SPEC", mode)
    alone = lambda m: m["buckets"].append(dict(m["buckets"][0], id="target.mock.K1.2.256", ncol=2, batch=True, io=None))
    p, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True, mutate=alone)
    r = CK.check(p, w, dw, trusted=(key.kid,), sku="mock")
    assert r["pairs"] and (not r["failures"]) == ok, r


@pytest.mark.parametrize("env,declare,fails", [
    ({"GCK_MOCK_CHUNK_SKEW": "1"}, False, "16-token chunks"),
    ({"GCK_MOCK_SPEC_STATE": "1"}, True, None),
    ({"GCK_MOCK_SPEC_STATE": "1", "GCK_MOCK_RESTORE_SKEW": "1"}, True, "restored"),
    ({"GCK_MOCK_SPEC_STATE": "1", "GCK_MOCK_LAZY_RESTORE": "1"}, True, "continues unlike a cold one"),   # passes without another conversation between
    ({"GCK_MOCK_SPEC_STATE": "2"}, True, "restored no snapshot"),   # two pages: the other conversation evicts turn 1's snapshot
])
def test_pack_check_proves_a_chunked_prefill_and_a_declared_restore(tmp_path, key, mocklib, monkeypatch, env, declare, fails):
    for k, v in dict(env, GCK_MOCK_SPEC="sample").items():
        monkeypatch.setenv(k, v)

    def mutate(m):
        m["buckets"].append(dict(m["buckets"][0], id="target.mock.K1.2.256", ncol=2, batch=True, io=None))
        if declare:
            m["buckets"][0]["spec_caps"] = dict(m["buckets"][0]["spec_caps"], state_restore=True)
    p, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True, mutate=mutate)
    f = CK.check(p, w, dw, trusted=(key.kid,), sku="mock")["failures"]
    assert (not f) if fails is None else any(fails in x for x in f), f


def test_a_refused_decode_class_costs_only_its_class(tmp_path, key, mocklib, monkeypatch):
    """A decode class whose requests the engine refuses (ValueError) is a named failure; the other classes are still recorded."""
    from goethe_engine.core.engine import Engine
    add = Engine.add_request

    def refuse(self, rid, prompt, params, *a, **kw):
        if params.temperature == 0.7:
            raise ValueError("refused")
        return add(self, rid, prompt, params, *a, **kw)
    monkeypatch.setattr(Engine, "add_request", refuse)
    sp, pack = spec_dir(str(tmp_path / "s"), mocklib), str(tmp_path / "toy.gcpack")
    B.build(sp, pack, key.priv, cuda="12.8")
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    with pytest.raises(SystemExit):
        PC.main(["check", pack, "--weights", str(tmp_path / "s" / "w.gguf"), "--sku", "mock", "--cells"])
    r = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert any("temperature 0.7" in f and "refused" in f for f in r["failures"]), r["failures"]
    assert all([c["temperature"] for c in x["by"]] == [1.0, 0.0] for x in r["decode"].values()), r["decode"]


@pytest.mark.parametrize("env,lanes,fails,cells", [
    *[(e, n, f, c) for e, n, f in (({}, None, None),
                                   ({"GCK_MOCK_CHUNK_SKEW": "1"}, None, "16-token chunks"),
                                   ({"GCK_MOCK_BATCH_SKEW": "1"}, None, "not batch invariant"),
                                   ({}, 128, "lanes is 128, the runtime serves max_seqs=64")) for c in (True, False)],   # proofs: caught either way
    ({"GCK_MOCK_SERIAL_PREFILL": "1"}, None, None, True),   # a speed measurement, never a failure: listed with its low gain
    ({"GCK_MOCK_DECODE_US": "2000"}, None, None, True),
    ({"GCK_MOCK_DECODE_US": "2000", "GCK_MOCK_SERIAL_DECODE": "1"}, None, None, True),   # a serial decode loop: recorded, never a failure
])
def test_pack_check_proves_a_pack_without_pairs_and_index_build_lists_it_only_when_it_passes(tmp_path, key, mocklib, monkeypatch, env, lanes, fails, cells):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sp = spec_dir(str(tmp_path / "s"), mocklib)   # two batch targets (2 and 8 lanes), no drafter
    if lanes:
        spec = json.load(open(sp))
        spec["buckets"][1]["lanes"] = lanes
        json.dump(spec, open(sp, "w"))
    pack = str(tmp_path / "toy.gcpack")
    B.build(sp, pack, key.priv, cuda="12.8")
    assert I.entries(pack, trusted=(key.kid,)), "a pack without pairs and without a record is listed, as before pack check covered it"
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", str(tmp_path / "s" / "w.gguf"), "--sku", "mock", "--cells" if cells else "--no-cells"])
    r = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert done.value.code == int(bool(fails)) and r["pairs"] == [] and r["targets"] == ["target.mock.K1.2.256", "target.mock.K1.8.256"], r
    assert (not r["failures"]) if fails is None else any(fails in f for f in r["failures"]), r
    if not cells:   # the record says so and carries no cell; index build lists the entry without one and names them left out
        assert r["cells"] is False and not {"ttft", "decode", "prefix", "spec"} & set(r), r
        left = []
        if not fails:
            es = I.entries(pack, trusted=(key.kid,), left=left)
            assert [(e["arch"], e["tier"]) for e in es] == [("sm_120a", "base")] and not set(I.CELLS) & set(es[0]), es
            assert left == ["the cells of q4 on sm_120a: its pack check ran without --cells"], left
        return
    assert r["cells"] is True, r
    # the TTFT cell: every batch target's gain and times recorded; the mock's prefill step costs 5 ms once batched and once per prompt
    # serialized, so the gain is about B (2, 8) batched and about 1 serialized
    serial = "GCK_MOCK_SERIAL_PREFILL" in env
    assert lanes or sorted(r["ttft"]) == r["targets"] and all((x["gain"] < 1.5) == serial and x["gain"] == pytest.approx(x["serial_ms"] / x["batch_ms"], abs=0.01)
                                                              for x in r["ttft"].values()), r
    # the decode cell: a decode step of 2 ms once per step (batched, gain about B) or once per sequence (a serial loop, gain about 1)
    timed, serial = "GCK_MOCK_DECODE_US" in env, "GCK_MOCK_SERIAL_DECODE" in env
    assert lanes or sorted(r["decode"]) == r["targets"] and all(x["lanes"] in (2, 8) and (not timed or (x["gain"] < 1.5) == serial)
                                                                and x["gain"] == pytest.approx(x["batch_tok_s"] / x["one_tok_s"], abs=0.01)
                                                                for x in r["decode"].values()), r
    # its classes: sampled at T 0.7 and 1.0, and greedy behind a long prompt (cut to the pool), each with the same gain rule
    assert lanes or all([(c["temperature"], c["ctx"] > 8) for c in x["by"]] == [(0.7, False), (1.0, False), (0.0, True)]
                        and all((not timed or (c["gain"] < 1.5) == serial) and c["gain"] == pytest.approx(c["batch_tok_s"] / c["one_tok_s"], abs=0.01)
                                for c in x["by"]) for x in r["decode"].values()), r
    # the shared-prefix cell: B prompts behind one cached prefix, every one a hit of its whole blocks (the mock's are 4 rows)
    assert lanes or sorted(r["prefix"]) == r["targets"] and all(x["shared"] >= 8 and x["shared"] % 4 == 0
                                                                and x["gain"] == pytest.approx(x["cold_ms"] / x["hit_ms"], abs=0.01)
                                                                for x in r["prefix"].values()), r
    if fails:
        with pytest.raises(I.IndexError_, match="q4 on sm_120a: no passing pack check"):
            I.entries(pack, trusted=(key.kid,), untested=True)
    else:
        es = I.entries(pack, trusted=(key.kid,))
        assert [(e["arch"], e["tier"], e["ttft"], e["decode"], e["prefix"]) for e in es] == [
            ("sm_120a", "base", r["ttft"]["target.mock.K1.8.256"], r["decode"]["target.mock.K1.8.256"], r["prefix"]["target.mock.K1.8.256"])], "the widest cells"
        I.validate_entry(es[0], 0)


@pytest.mark.parametrize("a,b,kl", [({1: 0.6, 2: 0.3}, {1: 0.6, 2: 0.3}, 0.0),
                                     ({1: 0.5}, {1: 0.25}, 0.5 * math.log(4 / 3)),   # the token and the rest bin
                                     ({1: 0.5, 2: 0.49}, {1: 0.49, 2: 0.5}, 0.01 * math.log(50 / 49)),   # a near tie flips
                                     ({1: 0.9, 2: 0.05}, {3: 0.9, 2: 0.05}, math.inf),   # a top token the other does not list
                                     ({1: 0.9}, {}, math.inf)])
def test_tol_kl_is_the_kl_of_the_tokens_both_list_and_the_rest(a, b, kl):
    lg = lambda d: {k: math.log(v) for k, v in d.items()}
    assert CK.tol_kl(lg(a), lg(b)) == pytest.approx(kl, abs=1e-12)


@pytest.mark.parametrize("env,fails", [({}, False), ({"GCK_MOCK_BATCH_NOISE": "1"}, False), ({"GCK_MOCK_ROW0": "1"}, True)])
def test_pack_check_proves_each_lane_of_a_tolerance_batch_reads_its_own_state(tmp_path, key, mocklib, monkeypatch, env, fails):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sp = spec_dir(str(tmp_path / "s"), mocklib)
    spec = json.load(open(sp))
    for b in spec["buckets"]:
        b["determinism"] = "tolerance"
    json.dump(spec, open(sp, "w"))
    pack = str(tmp_path / "toy.gcpack")
    B.build(sp, pack, key.priv, cuda="12.8")
    r = CK.check(pack, str(tmp_path / "s" / "w.gguf"), trusted=(key.kid,), sku="mock")
    assert r["targets"] == ["target.mock.K1.2.256", "target.mock.K1.8.256"] and sorted(r["tol"]) == r["targets"], r
    assert bool(r["failures"]) == fails and all("a lane computes on state that is not its own" in f for f in r["failures"]), r
    assert all((x > CK.TOL_KL) == fails for x in r["tol"].values()) and (fails or "GCK_MOCK_BATCH_NOISE" not in env or max(r["tol"].values()) > 0), r


def test_pack_check_of_a_paired_pack_needs_its_drafter(tmp_path, key, mocklib):
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, spec=True)
    with pytest.raises(SystemExit, match="TARGET DRAFTER for a pack with speculative pairs"):
        PC.main(["check", pack, "--weights", w])


def day_one_pack(tmp_path, key, mocklib, spec=False, **caps):
    """A minor 5 toy pack: two batch targets (2 and 8 lanes), or with spec a pair beside a 2-lane target alone; caps set on every
    target's spec_caps (with spec: the pair's), its invariant_over following them."""
    def mutate(m):
        if spec:
            m["buckets"].append(dict(m["buckets"][0], id="target.mock.K1.2.256", ncol=2, batch=True, io=None))
        minor_fields(m)
        for b in m["buckets"]:
            if b["role"] == "target" and (not spec or b["id"] == m["spec"][0]["target"]):
                b["spec_caps"].update(caps)
                b["invariant_over"] = PM.invariant_over(b)
    return toy_pack(str(tmp_path), key, mocklib, abi="3.5.0", spec=spec, mutate=mutate)


@pytest.mark.parametrize("env,caps,fails,proved", [
    ({}, {}, [], {"target.mock.K1.2.256": ["batch", "chunk"], "target.mock.K1.8.256": ["batch", "chunk"]}),
    ({"GCK_MOCK_CHUNK_SKEW": "1"}, {}, ["target.mock.K1.2.256: a prompt continues differently whole and in 16-token chunks",
                                        "target.mock.K1.8.256: a prompt continues differently whole and in 16-token chunks"], None),
    ({"GCK_MOCK_BATCH_SKEW": "1"}, {}, ["not batch invariant"], None),
    ({"GCK_MOCK_EDIT_SKEW": "1"}, {}, ["sampling parameters applied on the device differ from the host sampler's"], None),
    ({}, dict(checkpoints="turn"), [], {"target.mock.K1.2.256": ["batch", "chunk", "restore"],
                                        "target.mock.K1.8.256": ["batch", "chunk", "restore"]}),
    ({}, dict(checkpoints="block"), ["K1.2.256: declares spec_caps.checkpoints block", "K1.8.256: declares spec_caps.checkpoints block"], None),
    ({}, dict(max_nodes=2, max_beam=2), ["K1.2.256: declares spec_caps.max_beam 2"], None),
])
def test_pack_check_proves_what_each_minor_5_target_declares(tmp_path, key, mocklib, monkeypatch, env, caps, fails, proved):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w, _ = day_one_pack(tmp_path, key, mocklib, **caps)
    r = CK.check(pack, w, trusted=(key.kid,), sku="mock")
    assert all(any(f in x for x in r["failures"]) for f in fails) and bool(r["failures"]) == bool(fails), r
    assert proved is None or r["proved"] == proved, r


@pytest.mark.parametrize("env,caps,fails,proved", [
    ({}, {}, [], ["chunk"]),
    ({"GCK_MOCK_CHUNK_SKEW": "1"}, {}, ["target.mock.K1.4v.256: a prompt continues differently whole and in 16-token chunks"], None),
    ({"GCK_MOCK_SPEC_STATE": "1"}, dict(state_restore=True, checkpoints="turn"), [], ["chunk", "restore"]),
    ({"GCK_MOCK_SPEC_STATE": "1", "GCK_MOCK_RESTORE_SKEW": "1"}, dict(state_restore=True, checkpoints="turn"), ["restored from its snapshot"], None),
    ({}, dict(checkpoints="turn"), ["K1.4v.256: declares invariant_over restore, spec_caps.checkpoints turn"], None),
    ({}, dict(round_step=True), [], ["chained_rounds", "chunk"]),
    ({"GCK_MOCK_SPEC": "argmax"}, dict(round_step=True), ["the round ignores sampling"], []),   # its proof ran and failed
])
def test_pack_check_proves_what_a_minor_5_pair_declares(tmp_path, key, mocklib, monkeypatch, env, caps, fails, proved):
    for k, v in dict({"GCK_MOCK_SPEC": "sample"}, **env).items():
        monkeypatch.setenv(k, v)
    pack, w, dw = day_one_pack(tmp_path, key, mocklib, spec=True, **caps)
    r = CK.check(pack, w, dw, trusted=(key.kid,), sku="mock")
    assert all(any(f in x for x in r["failures"]) for f in fails) and bool(r["failures"]) == bool(fails), r
    assert proved is None or r["proved"]["target.mock.K1.4v.256"] == proved, r


def test_a_minor_5_pack_without_pairs_is_listed_only_where_its_check_passed(tmp_path, key, mocklib):
    pack, _, _ = day_one_pack(tmp_path, key, mocklib)
    with pytest.raises(I.IndexError_, match="q4 on sm_120a: no passing pack check"):
        I.entries(pack, trusted=(key.kid,))
    attest(pack)
    assert [e["arch"] for e in I.entries(pack, trusted=(key.kid,))] == ["sm_120a"]


@pytest.mark.parametrize("spec,env,caps", [(True, {"GCK_MOCK_SPEC": "sample", "GCK_MOCK_SPEC_STATE": "1"}, dict(state_restore=True, checkpoints="turn")),
                                           (False, {}, dict(checkpoints="turn"))])
def test_pack_check_opens_the_pack_once_per_drafter_numerics_and_lanes(tmp_path, key, mocklib, monkeypatch, capsys, spec, env, caps):
    """Each open costs device seconds: the chunk and restore proofs reuse the handle their (drafter, numerics, B) opened, and a pack
    without tolerance buckets gets no tolerance pass (it would open the same buckets again)."""
    from goethe_engine import api
    seen, init = [], api.Model.__init__
    monkeypatch.setattr(api.Model, "__init__", lambda self, *a, **k: seen.append((k["drafter"], k["numerics"], k["B"])) or init(self, *a, **k))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w, dw = day_one_pack(tmp_path, key, mocklib, spec=spec, **caps)
    r = CK.check(pack, w, dw if spec else None, trusted=(key.kid,), sku="mock")
    assert not r["failures"] and len(seen) == len(set(seen)) and {x[1] for x in seen} == {"invariant"} and f"opened the pack {len(seen)} times" in capsys.readouterr().err, seen


def test_pack_check_reopens_a_handle_a_proof_left_with_a_request_in_flight(monkeypatch):
    from goethe_engine import api
    opened = []

    class Handle:
        def __init__(self, *a, **k):
            opened.append(k["B"])
            self.runner = self.backend = self
            self.busy = False
        has_work = lambda self: self.busy
        with_config = lambda self, config: self
        __exit__ = lambda self, *a: None
    monkeypatch.setattr(api, "Model", Handle)
    with CK.handles("p", "w", None, None) as model:
        with model(None, "invariant") as mo:
            mo.busy = True   # a failed proof's requests stay queued on this handle's runner
        for _ in range(2):
            with model(None, "invariant"):
                pass
    assert opened == [1, 1]


@pytest.mark.parametrize("env,split", [({"GCK_MOCK_TAIL_SKEW": "1"}, "split before its last token"),
                                       ({"GCK_MOCK_EDGE_SKEW": "1"}, "split at its last block boundary")])
def test_pack_check_splits_a_prompt_before_its_last_token_and_at_its_last_block_boundary(tmp_path, key, mocklib, monkeypatch, env, split):
    """A runtime that reads a 1-token last chunk, or a last chunk of at most one block starting on a block boundary, wrong passes the
    16-token chunks and fails the split that runs that chunk."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    pack, w, _ = day_one_pack(tmp_path, key, mocklib)
    r = CK.check(pack, w, trusted=(key.kid,), sku="mock")
    split = [f"{t}: a prompt continues differently whole and {split} (invariant numerics)" for t in r["targets"]]
    assert set(split) <= set(r["failures"]) and not any("16-token chunks" in f for f in r["failures"]), r


@pytest.mark.parametrize("second,bad", [(False, False), (True, False), (True, True)])
def test_pack_check_runs_every_pair_of_the_arch_and_a_broken_second_pair_fails(tmp_path, key, mocklib, monkeypatch, second, bad):
    """pack check runs the pair the loader picks, then every other pair of the arch opened by its target, so one check lists a variant
    whose client may get either; a second pair whose runtime is wrong (the loader never picks it) fails the check itself."""
    monkeypatch.setenv("GCK_MOCK_SPEC", "sample")
    if bad:
        monkeypatch.setenv("GCK_MOCK_BAD_BUCKET", "target.mock.K1.8w.256")
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    pack, d = spec_pack(tmp_path, key, mocklib, attested=False, alone=True, second_pair=second)
    with pytest.raises(SystemExit) as done:
        PC.main(["check", pack, "--weights", str(d / "w.gguf"), str(d / "d.gguf"), "--sku", "mock"])
    r = json.load(open(pack + ".check.json"))["arches"]["sm_120a"]
    assert r["pairs"] == ["target.mock.K1.8v.256"] + ["target.mock.K1.8w.256"] * second, r
    assert done.value.code == bad and bool(r["failures"]) == bad and all(f.startswith("target.mock.K1.8w.256: ") for f in r["failures"]), r
    if bad:
        with pytest.raises(I.IndexError_, match="q4 on sm_120a: no passing pack check"):
            I.entries(pack, trusted=(key.kid,))
    else:
        assert [e["arch"] for e in I.entries(pack, trusted=(key.kid,))] == ["sm_120a"]
    if second and not bad:   # a record that ran only the loader's pick (an engine before every pair was opened) lists nothing of the variant
        rec = json.load(open(pack + ".check.json"))
        rec["arches"]["sm_120a"]["pairs"] = ["target.mock.K1.8v.256"]
        json.dump(rec, open(pack + ".check.json", "w"))
        with pytest.raises(I.IndexError_, match="q4 on sm_120a: no passing pack check of pair target.mock.K1.8w.256"):
            I.entries(pack, trusted=(key.kid,))


def test_a_pair_opens_by_its_target_bucket_and_a_bucket_that_is_no_target_is_refused(tmp_path, key, mocklib):
    from goethe_engine.api import Model, manifest
    pack, d = spec_pack(tmp_path, key, mocklib, attested=False, alone=True, second_pair=True)
    m, w, dw = manifest(pack), str(d / "w.gguf"), str(d / "d.gguf")
    alone = next(b["id"] for b in m["buckets"] if b["role"] == "target" and b["id"] not in {s["target"] for s in m["spec"]})
    with Model(pack, w, drafter=dw, sku="mock", trusted=(key.kid,), bucket="target.mock.K1.8w.256") as mo:
        assert mo.backend.spec and mo.backend.bucket["id"] == "target.mock.K1.8w.256"
    with pytest.raises(PM.PackError, match=f"no pair of target {alone} opens"):
        Model(pack, w, drafter=dw, sku="mock", trusted=(key.kid,), bucket=alone)


def test_pack_check_proves_a_prefix_hit_continues_as_cold(tmp_path, key, mocklib, monkeypatch):
    """A runtime that reads a sequence's cached prefix rows wrong passes every cold proof and fails the prefix-hit proof of each
    target, at B=1 and at B = min(8, lanes), with the first differing run named."""
    monkeypatch.setenv("GCK_MOCK_HIT_SKEW", "1")
    pack, w, _ = day_one_pack(tmp_path, key, mocklib)
    r = CK.check(pack, w, trusted=(key.kid,), sku="mock")
    hit = {f"target.mock.K1.{n}.256: a request that hits a cached prefix continues unlike it cold (B={b}, greedy)" for n in (2, 8) for b in (1, n)}
    assert hit <= set(r["failures"]) and not any("16-token chunks" in f or "split" in f for f in r["failures"]), r


@pytest.mark.parametrize("env,same", [({}, True), ({"GCK_MOCK_RESTORE_SKEW": "1"}, False)])
def test_a_turn_resumed_from_a_checkpoint_on_a_toy_pack_continues_as_cold(tmp_path, key, mocklib, monkeypatch, env, same):
    """The restore proof at a checkpoint (pack check's turn, one message replaced): turn 1 keeps its state where its last message starts,
    another conversation runs on the slot, turn 2 (turn 1 up to there, a new last message) resumes there and samples, greedy and seeded,
    what a cold run samples; a runtime that restores the state wrong differs."""
    from goethe_engine import Config, Engine, SamplingParams as SP
    from goethe_engine.backends.gc.backend import GcBackend
    for k, v in dict(env, GCK_MOCK_SPEC="sample", GCK_MOCK_SPEC_STATE="1").items():
        monkeypatch.setenv(k, v)
    p, w, dw = toy_pack(str(tmp_path), key, mocklib, spec=True, mutate=lambda m: m["buckets"][0]["spec_caps"].update(state_restore=True))
    be = GcBackend(p, w, drafter_weights=dw, sku="mock", trusted=(key.kid,))
    try:
        t1, c = [1 + i * 7 % 50 for i in range(40)], 29
        t2, ps = t1[:c] + [3, 1, 4, 1, 5], [SP(max_tokens=8)] + [SP(max_tokens=8, temperature=0.7, seed=s) for s in (1, 2)]
        warm, cold = (Engine(be, Config(max_model_len=120, prefix_cache=pc)) for pc in (True, False))
        warm.generate([(t1, SP(max_tokens=8, checkpoint=c))])
        warm.generate([([5] * 30, SP(max_tokens=8))])
        got = [warm.generate([(t2, ps[0])])[0]]
        assert warm.metrics()["prefix_hit_tokens"] == c
        got += [warm.generate([(t2, sp)])[0] for sp in ps[1:]]
        assert (got == [cold.generate([(t2, sp)])[0] for sp in ps]) == same
    finally:
        be.close()
