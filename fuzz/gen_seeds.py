#!/usr/bin/env python3
"""Build a seed corpus of real signed packs (v3 and v4) and a real index.json for the
fuzz harnesses, using the repo's own writer and test fixtures."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from goethe_engine.pack import manifest as PM, verify as PV  # noqa: E402
from goethe_engine.pack import index as I, sign  # noqa: E402
import toypack  # noqa: E402


def build_mocklib(d):
    out = os.path.join(d, "libgck.so")
    src = os.path.join(ROOT, "tests", "mock", "gck_mock.c")
    subprocess.run(["cc", "-std=c99", "-Wall", "-O1", "-shared", "-fPIC", "-o", out, src, "-lm"], check=True)
    return out


def main():
    d = tempfile.mkdtemp(prefix="gcseed-")
    key = toypack.Key(d)
    lib = build_mocklib(d)

    out_pack = os.path.join(HERE, "corpus_pack")
    out_index = os.path.join(HERE, "corpus_index")
    out_sign = os.path.join(HERE, "corpus_sign")
    for o in (out_pack, out_index, out_sign):
        os.makedirs(o, exist_ok=True)

    n = 0

    def save(dirn, data, name=None):
        nonlocal n
        n += 1
        with open(os.path.join(dirn, name or f"seed{n:03d}"), "wb") as f:
            f.write(data)

    # Plain v3 packs, various shapes.
    for kw, tag in [({}, "v3-basic"), (dict(alt=True), "v3-alt"), (dict(spec=True), "v3-spec"),
                     (dict(abi="3.1.0"), "v3-minor1"), (dict(abi="3.6.0"), "v3-minor6"),
                     (dict(sign=False), "v3-unsigned")]:
        p, w, dw = toypack.toy_pack(os.path.join(d, tag), key, lib, **kw)
        save(out_pack, open(p, "rb").read(), f"{tag}.gcpack")
        if os.path.exists(p + ".sig"):
            save(out_sign, open(p + ".sig", "rb").read(), f"{tag}.sig")

    # Pack 4 (store-backed): build manually by converting a v3 pack's manifest/blobs.
    pv3, _, _ = toypack.toy_pack(os.path.join(d, "v4src"), key, lib)
    manifest, blobs = toypack.parts(pv3)
    manifest = dict(manifest, abi="4.0.0")
    store = os.path.join(d, "store")
    v4path = os.path.join(d, "v4", "toy.gcpack")
    os.makedirs(os.path.dirname(v4path), exist_ok=True)
    try:
        raw = PV.write(v4path, manifest, list(blobs.values()), store=store)
        key.sign_pack(v4path)
        save(out_pack, open(v4path, "rb").read(), "v4-basic.gcpack")
        save(out_sign, open(v4path + ".sig", "rb").read(), "v4-basic.sig")
    except Exception as e:
        print("v4 build skipped:", e, file=sys.stderr)

    # Raw container fragments: magic + header only, no signature wrapper (what read_container_v sees).
    for magic in (PM.MAGIC, PM.MAGIC4):
        hdr = json.dumps({"manifest": [0, 2], "blobs": {}}).encode()
        save(out_pack, magic + len(hdr).to_bytes(8, "little") + hdr + b"{}", f"raw-{magic[:-1].decode()}.bin")

    # A real signed index.json.
    entry = dict(
        model=dict(hf_repo="org/model", revision="main", format="safetensors",
                    structure=[dict(variant="q4", sha256="0" * 64, keys=["a"])]),
        arch="sm_120a", abi_major=3, runtime=dict(kind="gc-c", version=1), tier="t1",
        file="toy.gcpack", manifest_sha256="1" * 64, sig=dict(schema=sign.SCHEMA, alg=sign.ALG, keyid="2" * 64,
                                                               pub="x", sig="eA=="),
        size=10, min_engine="0.3.0")
    ix = dict(schema=I.SCHEMA, version=I.VERSION, serial=1, issued="2026-01-01T00:00:00Z",
              expires="2099-01-01T00:00:00Z", entries=[entry])
    raw = json.dumps(ix).encode()
    sig = key.sign(raw)
    save(out_index, raw, "index-basic.json")
    save(out_sign, sig, "index-basic.sig")

    print(f"wrote {n} seeds under {HERE}")


if __name__ == "__main__":
    main()
