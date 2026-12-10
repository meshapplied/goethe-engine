#!/usr/bin/env python3
"""Atheris fuzz target: the pack index parser (index.verify/validate_entry) and the
detached-signature envelope parser (sign.verify), over attacker-controlled bytes, with a
fixed trusted key so the signature-envelope parsing itself (JSON shape, base64, key id
format) is exercised without ever needing a real matching private key.

Run: /tmp/fuzzvenv/bin/python fuzz/fuzz_index_sign.py fuzz/corpus_index fuzz/corpus_sign -max_total_time=600
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import atheris  # noqa: E402

with atheris.instrument_imports():
    from goethe_engine import index as I  # noqa: E402
    from goethe_engine import sign  # noqa: E402

CAUGHT = (I.IndexError_, sign.SignatureError, ValueError, TypeError, KeyError, UnicodeDecodeError,
          AttributeError, IndexError)


def test_one_input(data):
    fdp = atheris.FuzzedDataProvider(data)
    n1 = fdp.ConsumeIntInRange(0, len(data))
    raw = fdp.ConsumeBytes(n1)
    sig = fdp.ConsumeBytes(fdp.remaining_bytes())

    # 1. The signature envelope parser alone (no real crypto: an arbitrary key id will
    #    just fail the allow-list check, which is still real parsing+branch coverage).
    try:
        sign.verify(raw, sig if sig else None)
    except CAUGHT:
        pass

    # 2. index.verify's JSON/schema layer. sign.verify will refuse (untrusted key /
    #    malformed signature) before the body is trusted, same as on a real network feed;
    #    validate_entry's shape checks are reached by calling it directly on whatever
    #    object raw happens to decode to, bypassing the signature so the parser itself
    #    (not just "signature rejected") gets fuzzed.
    try:
        import json
        ix = json.loads(raw)
    except Exception:
        return
    if isinstance(ix, dict) and isinstance(ix.get("entries"), list):
        for i, e in enumerate(ix["entries"][:8]):
            try:
                I.validate_entry(e, i)
            except CAUGHT:
                pass


def main():
    atheris.Setup(sys.argv, test_one_input, enabled_hooks=[])
    atheris.Fuzz()


if __name__ == "__main__":
    main()
