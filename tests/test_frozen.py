"""Published types stay frozen: every gc.h / gcm.h struct field keeps its offset and size (and the engine's ctypes mirror agrees with the C
compiler), every manifest schema field keeps its type and its enum values; a new field or value is free. tests/frozen.json is the golden:
`python tests/test_frozen.py` writes the current layout to it, once a change is meant to be published."""
import json
import os
import re
import subprocess
import sys

from goethe_engine import embed, gc_c, media, params

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen.json")
MIRRORS = [("gc_open_params", gc_c.OpenParams), ("gc_layout", gc_c.Layout), ("gc_layout", embed.Layout12), ("gc_work", gc_c.Work),
           ("gc_batch_flat", gc_c.BatchFlat), ("gc_step_in", gc_c.StepIn), ("gc_step_out", gc_c.StepOut),
           ("gc_embed_out", embed.EmbedOut), ("gcm_chunk", media.Chunk)]   # C struct, the engine's ctypes mirror


def c_layout(tmp):
    """{struct: {field: [offset, size]}} of the headers as the C compiler lays them out. O(fields)."""
    fields = {}
    for s, m in MIRRORS:
        fields.setdefault(s, {}).update(dict.fromkeys(f for f, _ in m._fields_))
    body = "".join(f'printf("{s} {f} %zu %zu\\n", offsetof({s}, {f}), sizeof((({s} *)0)->{f}));' for s, fs in fields.items() for f in fs)
    src, exe = os.path.join(tmp, "probe.c"), os.path.join(tmp, "probe")
    with open(src, "w") as f:
        f.write(f'#include <stddef.h>\n#include <stdio.h>\n#include "gc.h"\n#include "gcm.h"\nint main(void) {{ {body} return 0; }}\n')
    subprocess.run(["cc", "-std=c99", "-I", os.path.join(ROOT, "abi"), "-o", exe, src], check=True)
    out = {}
    for line in subprocess.run([exe], check=True, capture_output=True, text=True).stdout.splitlines():
        s, f, off, size = line.split()
        out.setdefault(s, {})[f] = [int(off), int(size)]
    return out


def schema_types(node, path="", out=None):
    """{json path: {type, enum}} of every field the manifest schema declares. O(schema nodes)."""
    out = {} if out is None else out
    out[path or "."] = {k: node[k] for k in ("type", "enum") if k in node}
    for k, v in node.get("properties", {}).items():
        schema_types(v, f"{path}.{k}", out)
    for key, mark in (("items", "[]"), ("additionalProperties", ".*")):
        if isinstance(node.get(key), dict):
            schema_types(node[key], path + mark, out)
    for i, v in enumerate(node.get("anyOf", [])):
        schema_types(v, f"{path}|{i}", out)
    return out


def current(tmp):
    with open(os.path.join(params.SPEC, "manifest.schema.json")) as f:
        return {"abi": c_layout(tmp), "manifest": schema_types(json.load(f))}


def test_the_ctypes_mirrors_lay_out_as_the_headers(tmp_path):
    c = c_layout(str(tmp_path))
    for s, m in MIRRORS:
        got = {f: [getattr(m, f).offset, getattr(m, f).size] for f, _ in m._fields_}
        assert got == {f: c[s][f] for f in got}, (s, m.__name__)


def test_published_fields_keep_their_layout_and_type(tmp_path):
    with open(GOLDEN) as f:
        gold = json.load(f)
    now = current(str(tmp_path))
    moved = [(s, f, v, now["abi"].get(s, {}).get(f)) for s, fs in gold["abi"].items() for f, v in fs.items() if now["abi"].get(s, {}).get(f) != v]
    assert not moved, f"published struct fields moved or changed size (struct, field, was, now): {moved}"
    for p, v in gold["manifest"].items():
        n = now["manifest"].get(p)
        assert n is not None and n.get("type") == v.get("type") and set(map(json.dumps, v.get("enum", []))) <= set(map(json.dumps, n.get("enum", []))), \
            f"manifest field {p}: was {v}, now {n} (a published field keeps its type and its enum values)"


if __name__ == "__main__":   # the golden's generator: run after a change that is meant to be published
    import tempfile
    with tempfile.TemporaryDirectory() as d, open(GOLDEN, "w") as f:
        f.write(re.sub(r"\[\s+(\d+),\s+(\d+)\s+\]", r"[\1, \2]", json.dumps(current(d), indent=1, sort_keys=True)) + "\n")   # [offset, size]
    print(f"wrote {GOLDEN}", file=sys.stderr)
