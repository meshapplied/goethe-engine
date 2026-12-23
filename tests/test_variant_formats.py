"""One pack, a GGUF variant and a safetensors checkpoint variant: the user's files choose the branch by structure (header reads)."""
import json
import os

import pytest

from goethe_engine.pack import cli as PC, manifest as PM, select as PS, verify as PV
from goethe_engine.pack import structure
from toypack import gguf, safetensors, toy_pack

CK = {"a.weight": ("U8", [8, 32]), "a.weight_scale": ("F32", [8]), "b.weight": ("BF16", [64])}




def checkpoint(d, algo="NVFP4"):
    """A two-shard checkpoint dir: shards, config.json, hf_quant_config.json. Returns its shard files."""
    os.makedirs(d, exist_ok=True)
    names = list(CK)
    safetensors(os.path.join(d, "model-00001-of-00002.safetensors"), {n: CK[n] for n in names[:2]})
    safetensors(os.path.join(d, "model-00002-of-00002.safetensors"), {n: CK[n] for n in names[2:]})
    json.dump({"text_config": {"rope_theta": 1e6}}, open(os.path.join(d, "config.json"), "w"))
    json.dump({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": algo}}, open(os.path.join(d, "hf_quant_config.json"), "w"))
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".safetensors"))


def test_gguf_and_checkpoint_variants_of_one_pack(tmp_path, key, mocklib):
    shards = checkpoint(str(tmp_path / "ck"))

    def st_variant(m):          # variant "alt" is the checkpoint's (a pack built with a GGUF and a safetensors variant)
        m["variants"]["alt"]["structure"] = structure.describe(shards, ["rope_theta"])
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, alt=True, mutate=st_variant)
    m = PV.verify(pack, trusted=(key.kid,))
    assert PS.pick_variant(m, [w]) == "q4"                     # the user holds the GGUF
    assert PS.pick_variant(m, shards) == "alt"                 # the user holds the checkpoint
    assert PS.pick_variant(m, shards[::-1]) == "alt"           # shard order does not matter
    v, bs = PS.branch(m, shards, sku="mock")
    assert v == "alt" and {b["variant"] for b in bs} == {"alt"}
    PS.check_weights(PS.for_variant(m, "alt"), shards)
    with pytest.raises(PM.PackError, match="not the structure"):
        PS.check_weights(PS.for_variant(m, "alt"), [w])         # the GGUF under the checkpoint's variant
    other = checkpoint(str(tmp_path / "ck2"), algo="FP8")      # same tensors, another quantization config: no variant
    with pytest.raises(PM.PackError, match="not a model this pack was compiled for"):
        PS.pick_variant(m, other)
    gguf(str(tmp_path / "x.gguf"), [("a.weight", [64, 8], 8), ("b.weight", [64], 0)])   # another GGUF type table: no variant
    with pytest.raises(PM.PackError, match="not a model this pack was compiled for"):
        PS.pick_variant(m, [str(tmp_path / "x.gguf")])


def test_a_checkpoint_with_its_mtp_drafter_in_one_folder_binds_both(tmp_path, key, mocklib, monkeypatch, capsys):
    # A downloaded repo keeps model shards and mtp.safetensors side by side: the shards bind the target, mtp.safetensors the drafter.
    from goethe_engine.pack import sign
    d = tmp_path / "m"
    d.mkdir()
    safetensors(str(d / "model-00001-of-00001.safetensors"), {"a.weight": ("BF16", [64, 8]), "b.weight": ("BF16", [64])})
    safetensors(str(d / "mtp.safetensors"), {"mtp.weight": ("BF16", [32, 8])})

    def st(m):
        m["variants"]["q4"]["structure"] = structure.describe([str(d / "model-00001-of-00001.safetensors")], [])
        m["variants"]["d"]["structure"] = structure.describe([str(d / "mtp.safetensors")], [])
    pack, _, _ = toy_pack(str(tmp_path / "p"), key, mocklib, spec=True, mutate=st)
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid,))
    PC.main(["verify", pack, "--partial", "--model-dir", str(d)])
    out = json.loads(capsys.readouterr().out)
    assert (out["weights"], out["drafter"]) == (["model-00001-of-00001.safetensors"], ["mtp.safetensors"])
