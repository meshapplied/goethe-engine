"""Published types stay frozen: every gc.h / gcm.h struct field keeps its offset and size (and the engine's ctypes mirror agrees with the C
compiler) and every constant its value; every manifest schema field keeps its type and its enum values, and an object's required fields
may only shrink; a new field, constant or value is free. tests/frozen.json is the golden: `python tests/test_frozen.py` merges the current
layout into it once a change is meant to be published, and refuses one that moves or retypes a published entry."""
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
           ("gc_embed_out", embed.EmbedOut), ("gcm_chunk", media.Chunk), ("gc_media_in", gc_c.MediaIn), ("gc_media_out", gc_c.MediaOut)]   # C struct, the engine's ctypes mirror


def constants():
    """The headers' enumerators and numeric defines (the ABI minor excepted: it moves with every minor). O(header bytes)."""
    text = "".join(open(os.path.join(ROOT, "abi", h)).read() for h in ("gc.h", "gcm.h"))
    names = re.findall(r"\b(GCM?_[A-Z0-9_]+)\s*=(?!=)", text) + re.findall(r"#define (GCM?_[A-Z0-9_]+)\s+-?\d", text)
    return sorted({n for n in names if not n.endswith("ABI_MINOR")})


def c_layout(tmp):
    """({struct: {field: [offset, size]}}, {constant: value}) of the headers as the C compiler reads them. O(fields + constants)."""
    fields = {}
    for s, m in MIRRORS:
        fields.setdefault(s, {}).update(dict.fromkeys(f for f, _ in m._fields_))
    body = "".join(f'printf("{s} {f} %zu %zu\\n", offsetof({s}, {f}), sizeof((({s} *)0)->{f}));' for s, fs in fields.items() for f in fs)
    body += "".join(f'printf("= {c} %lld\\n", (long long)({c}));' for c in constants())
    src, exe = os.path.join(tmp, "probe.c"), os.path.join(tmp, "probe")
    with open(src, "w") as f:
        f.write(f'#include <stddef.h>\n#include <stdio.h>\n#include "gc.h"\n#include "gcm.h"\nint main(void) {{ {body} return 0; }}\n')
    subprocess.run(["cc", "-std=c99", "-I", os.path.join(ROOT, "abi"), "-o", exe, src], check=True)
    out, consts = {}, {}
    for line in subprocess.run([exe], check=True, capture_output=True, text=True).stdout.splitlines():
        s, f, *v = line.split()
        if s == "=":
            consts[f] = int(v[0])
        else:
            out.setdefault(s, {})[f] = [int(x) for x in v]
    return out, consts


def schema_types(node, path="", out=None):
    """{json path: {type, enum, required}} of every field the manifest schema declares. O(schema nodes)."""
    out = {} if out is None else out
    out[path or "."] = {k: node[k] for k in ("type", "enum") if k in node} | ({"required": node.get("required", [])} if "properties" in node else {})
    for k, v in node.get("properties", {}).items():
        schema_types(v, f"{path}.{k}", out)
    for key, mark in (("items", "[]"), ("additionalProperties", ".*")):
        if isinstance(node.get(key), dict):
            schema_types(node[key], path + mark, out)
    for i, v in enumerate(node.get("anyOf", [])):
        schema_types(v, f"{path}|{i}", out)
    return out


def current(tmp):
    abi, consts = c_layout(tmp)
    with open(os.path.join(params.SPEC, "manifest.schema.json")) as f:
        return {"abi": abi, "constants": consts, "manifest": schema_types(json.load(f))}


def broken(gold, now):
    """What a change did to the published golden: a struct field moved or resized, a constant changed, a manifest field retyped, an enum
    value dropped or a required field added. O(golden entries)."""
    out = [f"struct field {s}.{f} was {v}, now {now['abi'].get(s, {}).get(f)}" for s, fs in gold["abi"].items() for f, v in fs.items()
           if now["abi"].get(s, {}).get(f) != v]
    out += [f"constant {c} was {v}, now {now['constants'].get(c)}" for c, v in gold.get("constants", {}).items() if now["constants"].get(c) != v]
    for p, v in gold["manifest"].items():
        n = now["manifest"].get(p) or {}
        if p not in now["manifest"] or n.get("type") != v.get("type") or not set(map(json.dumps, v.get("enum", []))) <= set(map(json.dumps, n.get("enum", []))):
            out.append(f"manifest field {p} was {v}, now {n or None} (it keeps its type and its enum values)")
        if "required" in v and not set(n.get("required", [])) <= set(v["required"]):   # absent: a golden from before required was kept
            out.append(f"manifest object {p} requires {sorted(set(n['required']) - set(v.get('required', [])))} newly (required only shrinks)")
    return out


def test_the_ctypes_mirrors_lay_out_as_the_headers(tmp_path):
    c = c_layout(str(tmp_path))[0]
    for s, m in MIRRORS:
        got = {f: [getattr(m, f).offset, getattr(m, f).size] for f, _ in m._fields_}
        assert got == {f: c[s][f] for f in got}, (s, m.__name__)


def test_published_fields_keep_their_layout_and_type(tmp_path):
    with open(GOLDEN) as f:
        gold = json.load(f)
    bad = broken(gold, current(str(tmp_path)))
    assert not bad, "a published entry changed:\n" + "\n".join(bad)


def test_the_golden_only_shrinks_required_and_keeps_every_constant():
    """broken() flags each kind of change it guards, on a toy golden."""
    gold = {"abi": {"s": {"f": [0, 4]}}, "constants": {"GC_X": 2}, "manifest": {".a": {"type": "object", "required": ["x"], "enum": [1]}}}
    same = json.loads(json.dumps(gold))
    assert broken(gold, same) == []
    for edit in (lambda n: n["abi"]["s"].update(f=[4, 4]), lambda n: n["constants"].update(GC_X=3), lambda n: n["constants"].pop("GC_X"),
                 lambda n: n["manifest"][".a"].update(type="array"), lambda n: n["manifest"][".a"].update(enum=[2]),
                 lambda n: n["manifest"][".a"].update(required=["x", "y"])):
        now = json.loads(json.dumps(gold))
        edit(now)
        assert broken(gold, now), now
    now = json.loads(json.dumps(gold))
    now["manifest"][".a"].update(required=[], enum=[1, 2])
    now["constants"]["GC_Y"] = 1
    assert broken(gold, now) == []   # required shrinks, a value or constant is added


if __name__ == "__main__":   # the golden's generator: merges the current layout in after a change meant to be published, never a breaking one
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        now = current(d)
    gold = json.load(open(GOLDEN)) if os.path.exists(GOLDEN) else {"abi": {}, "constants": {}, "manifest": {}}
    bad = broken(gold, now)
    if bad:
        sys.exit("refused: a published entry changed (the golden is kept):\n" + "\n".join(bad))
    merged = {k: {**gold.get(k, {}), **now[k]} for k in now}
    merged["abi"] = {s: {**gold["abi"].get(s, {}), **fs} for s, fs in now["abi"].items()}
    with open(GOLDEN, "w") as f:
        f.write(re.sub(r"\[\s+(\d+),\s+(\d+)\s+\]", r"[\1, \2]", json.dumps(merged, indent=1, sort_keys=True)) + "\n")   # [offset, size]
    print(f"merged into {GOLDEN}", file=sys.stderr)
