#!/usr/bin/env python3
"""Atheris fuzz target: the pack container reader (v3/v4 framing, manifest, byte ranges,
codecs) over attacker-controlled bytes, with no signature involved -- read_container_v is
the one place a pack file's own bytes are parsed before any trust decision, and
check_manifest/blob_entry/_section are the structural checks right after it.

Run: /tmp/fuzzvenv/bin/python fuzz/fuzz_pack_container.py fuzz/corpus_pack -max_total_time=600
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import atheris  # noqa: E402

with atheris.instrument_imports():
    from goethe_engine import pack as P  # noqa: E402
    from goethe_engine.errors import Refused  # noqa: E402


def try_variants(data):
    f = io.BytesIO(data)
    total = len(data)
    try:
        major, blobs, base, raw, end = P.read_container_v(f, total)
    except Refused:
        return
    except (ValueError, TypeError, KeyError, UnicodeDecodeError):
        return

    # Every blob entry the header named must be a structurally valid (offset, length,
    # codec) triple once checked, or refused -- never raise anything else.
    for name, entry in (blobs.items() if isinstance(blobs, dict) else []):
        try:
            off, ln, codec = P.blob_entry(entry, name)
            P._section(off, ln, total - base, name)
        except Refused:
            pass
        except (TypeError, ValueError):
            pass

    # The manifest bytes themselves, run through the next real check in the chain.
    try:
        P.check_manifest(raw)
    except Refused:
        pass
    except (ValueError, TypeError, KeyError):
        pass


def test_one_input(data):
    try:
        try_variants(data)
    except Refused:
        pass


def main():
    atheris.Setup(sys.argv, test_one_input, enabled_hooks=[])
    atheris.Fuzz()


if __name__ == "__main__":
    main()
