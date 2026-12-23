import json

import pytest

from goethe_engine.pack import sign
from toypack import Key


def test_good_signature_verifies(key):
    assert sign.verify(b"data", key.sign(b"data"), (key.kid,)) == key.kid


def test_refusals(key, tmp_path):
    s = key.sign(b"data")
    with pytest.raises(sign.SignatureError, match="does not verify"):
        sign.verify(b"datb", s, (key.kid,))
    with pytest.raises(sign.SignatureError, match="no signature"):
        sign.verify(b"data", None, (key.kid,))
    with pytest.raises(sign.SignatureError, match="malformed"):
        sign.verify(b"data", b"not json", (key.kid,))
    with pytest.raises(sign.SignatureError, match="allow-list"):
        sign.verify(b"data", s, ())
    other = Key(str(tmp_path))
    j = json.loads(s)
    j["pub"] = other.pem   # claims our key id, carries another key
    with pytest.raises(sign.SignatureError, match="does not match"):
        sign.verify(b"data", json.dumps(j).encode(), (key.kid,))
    j = json.loads(other.sign(b"data"))
    with pytest.raises(sign.SignatureError, match="allow-list"):   # a valid signature by an unpinned key
        sign.verify(b"data", json.dumps(j).encode(), (key.kid,))
    j = json.loads(s)
    j["alg"] = "rsa"
    with pytest.raises(sign.SignatureError, match="algorithm"):
        sign.verify(b"data", json.dumps(j).encode(), (key.kid,))


def test_the_pinned_list_takes_a_second_key_for_a_rotation_and_still_refuses_any_other(key, tmp_path, monkeypatch):
    (tmp_path / "next").mkdir()
    (tmp_path / "outsider").mkdir()
    nxt, outsider = Key(str(tmp_path / "next")), Key(str(tmp_path / "outsider"))
    monkeypatch.setattr(sign, "TRUSTED_KEY_IDS", (key.kid, nxt.kid))   # the product default, as a release listing both ids pins it
    assert [sign.verify(b"data", k.sign(b"data")) for k in (key, nxt)] == [key.kid, nxt.kid]
    with pytest.raises(sign.SignatureError, match="allow-list"):
        sign.verify(b"data", outsider.sign(b"data"))


def test_non_p256_key_refused(tmp_path):
    import subprocess
    k, pub = str(tmp_path / "r.pem"), str(tmp_path / "rp.pem")
    subprocess.run(["openssl", "ecparam", "-name", "secp384r1", "-genkey", "-noout", "-out", k], check=True, capture_output=True)
    subprocess.run(["openssl", "ec", "-in", k, "-pubout", "-out", pub], check=True, capture_output=True)
    with pytest.raises(sign.SignatureError, match="P-256"):
        sign.key_id(open(pub, "rb").read())


def test_allow_unsigned_env_cannot_bypass_verify(key, tmp_path, monkeypatch):
    monkeypatch.setenv("GOETHE_ENGINE_ALLOW_UNSIGNED", "1")
    assert not hasattr(sign, "ALLOW_UNSIGNED_ENV")
    with pytest.raises(sign.SignatureError, match="no signature"):
        sign.verify(b"data", None, (key.kid,))
    with pytest.raises(sign.SignatureError, match="malformed"):
        sign.verify(b"data", b"not json", (key.kid,))
    (tmp_path / "other").mkdir()
    other = Key(str(tmp_path / "other"))
    with pytest.raises(sign.SignatureError, match="allow-list"):
        sign.verify(b"data", other.sign(b"data"), (key.kid,))
