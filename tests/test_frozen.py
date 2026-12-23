"""Published types stay frozen: every gc.h / gcm.h struct field keeps its offset and size (and the engine's ctypes mirror agrees with the C
compiler) and every constant its value; every manifest schema field keeps its type and its enum values, and an object's required fields
may only shrink; every Python port name (python_surface) (the core and plugin ports) keeps its fields, their defaults, parameters and values, and each registry its entry-point group; a new field, constant, value, optional
parameter or method is free. tests/frozen.json is the golden: `python tests/test_frozen.py` merges the current
layout into it once a change is meant to be published, and refuses one that moves or retypes a published entry."""
import dataclasses
import inspect
import json
import os
import re
import subprocess
import sys

from goethe_engine.backends.gc import abi as GA
from goethe_engine.pack import manifest as PM
from goethe_engine.core import backend, engine, errors, numerics as numerics_kw, sampling, scheduler, spec
from goethe_engine.models import embed, media
from goethe_engine import plugins
from goethe_engine.modes import rl

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen.json")
MIRRORS = [("gc_open_params", GA.OpenParams), ("gc_layout", GA.Layout), ("gc_layout", embed.Layout12), ("gc_work", GA.Work),
           ("gc_batch_flat", GA.BatchFlat), ("gc_step_in", GA.StepIn), ("gc_step_out", GA.StepOut),
           ("gc_embed_out", embed.EmbedOut), ("gcm_chunk", media.Chunk), ("gc_media_in", GA.MediaIn), ("gc_media_out", GA.MediaOut)]   # C struct, the engine's ctypes mirror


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


PORTS = {"Engine": engine.Engine, "RequestOutput": engine.RequestOutput, "Backend": backend.Backend, "Caps": backend.Caps,
         "KVGeometry": backend.KVGeometry, "Work": backend.Work, "AsyncStep": backend.AsyncStep, "Snapshots": backend.Snapshots,
         "Verify": backend.Verify, "WarmBuckets": backend.WarmBuckets, "UpdateWeights": backend.UpdateWeights, "LogprobsOut": backend.LogprobsOut,
         "Tree": spec.Tree, "SamplingParams": sampling.SamplingParams, "Config": scheduler.Config,
         "Mode": engine.Mode, "Drafter": spec.Drafter, "Platform": plugins.Platform, "Table": plugins.Table, "Mesh": plugins.Mesh, "Update": rl.Update}
TABLES = {"PLATFORMS": plugins.PLATFORMS, "MODES": plugins.MODES, "MODEL_TYPES": plugins.MODEL_TYPES, "DRAFTERS": plugins.DRAFTERS}


def members(cls):
    """{name: what a caller binds}: a dataclass field {positional, required, default: its repr unless required}; a public method (and a plain class's __init__) its parameters
    [name, kind, required]; a property "property"; a declared Protocol attribute "attribute". O(members)."""
    out, dc = {}, dataclasses.is_dataclass(cls)
    fs = {f.name: f for f in dataclasses.fields(cls)} if dc else {}
    for n, f in fs.items():
        d = f.default if f.default_factory is dataclasses.MISSING else f.default_factory()
        out[n] = {"positional": not f.kw_only, "required": d is dataclasses.MISSING} | ({} if d is dataclasses.MISSING else {"default": repr(d)})
    for n in vars(cls).get("__annotations__", {}):
        if n not in fs and not n.startswith("_"):
            out[n] = "attribute"
    plain_init = not dc and not getattr(cls, "_is_protocol", False)
    for n, v in vars(cls).items():
        if n in fs or n.startswith("_") and not (n == "__init__" and plain_init):
            continue
        if isinstance(v, property):
            out[n] = "property"
        elif callable(v) or isinstance(v, (staticmethod, classmethod)):
            ps = inspect.signature(getattr(cls, n)).parameters.values()
            out[n] = [[p.name, p.kind.name, p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
                      for p in ps if p.name != "self"]
    return out


def python_surface():
    return {**{f"class {k}": members(getattr(sys.modules[c.__module__], c.__qualname__)) for k, c in PORTS.items()},   # as the module has it now
            "values entry_points": {k: t.group for k, t in TABLES.items()}, "values ACCEPT": list(PM.ACCEPT), "values ORDER": list(numerics_kw.ORDER),
            "values errors": {c.__name__: c.code for c in vars(errors).values() if isinstance(c, type) and issubclass(c, errors.EngineError)}}


def current(tmp):
    abi, consts = c_layout(tmp)
    with open(os.path.join(os.path.dirname(PM.__file__), "schema", "manifest.schema.json")) as f:
        return {"abi": abi, "constants": consts, "manifest": schema_types(json.load(f)), "python": python_surface()}


def broken_python(gold, now):
    """A port name renamed or removed, a field made keyword-only or required or given another default, a parameter dropped, renamed, moved, rekinded or made
    required, a required parameter or field added, a value dropped (ORDER: reordered), an error code changed. O(golden entries)."""
    out = []
    for k, g in gold.items():
        n = now.get(k)
        if k.startswith("values "):
            if isinstance(g, dict):
                ok = isinstance(n, dict) and all(n.get(c) == v for c, v in g.items())
            else:
                ok = isinstance(n, list) and all(x in n for x in g) and (k != "values ORDER" or [x for x in n if x in g] == g)
            out += [] if ok else [f"{k} was {g}, now {n}"]
            continue
        if n is None:
            out.append(f"{k} is gone")
            continue
        for m, v in g.items():
            w = n.get(m)
            if isinstance(v, dict):   # a field
                bad = not isinstance(w, dict) or w["positional"] != v["positional"] or w["required"] and not v["required"] \
                    or "default" in v and w.get("default") != v["default"]
            elif isinstance(v, list):   # a method: the golden parameters keep name, place and kind, none turns required; a new one is optional
                bad = not isinstance(w, list) or len(w) < len(v) or any(a[:2] != b[:2] or b[2] and not a[2] for a, b in zip(v, w)) \
                    or any(p[2] for p in w[len(v):])
            else:
                bad = w != v
            if bad:
                out.append(f"{k}.{m} was {v}, now {w}")
        out += [f"{k}.{m} is a new required field" for m, w in n.items() if m not in g and isinstance(w, dict) and w["required"]]
    return out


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
    return out + broken_python(gold.get("python", {}), now.get("python", {}))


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


def test_a_renamed_port_name_breaks_the_golden_and_an_added_one_does_not():
    """broken_python() on the live surface: renaming a field, a parameter, an error code or a tier fails; adding optional names passes."""
    gold = python_surface()
    assert broken_python(gold, python_surface()) == []
    renames = (lambda n: n["class Work"].update(greedy_=n["class Work"].pop("greedy")),
               lambda n: n["class Caps"].pop("paged"),
               lambda n: n["class Engine"]["add_request"][1].__setitem__(0, "tokens"),
               lambda n: n["class Engine"].pop("abort"),
               lambda n: n["class Work"]["want"].update(positional=False),
               lambda n: n["class Config"].update(new_knob={"positional": False, "required": True}),
               lambda n: n["class Engine"]["step"].append(["now", "KEYWORD_ONLY", True]),
               lambda n: n["values errors"].update(Refused="refusal"),
               lambda n: n["values ORDER"].reverse(),
               lambda n: n["values ACCEPT"].remove("rejection"),
               lambda n: n["class Caps"]["paged"].update(default="False"),
               lambda n: n["class SamplingParams"]["max_tokens"].update(default="17"),
               lambda n: n["values entry_points"].update(PLATFORMS="goethe_engine.devices"))
    for edit in renames:
        now = json.loads(json.dumps(gold))
        edit(now)
        assert broken_python(gold, now), edit
    now = json.loads(json.dumps(gold))
    now["class Caps"]["new_cap"] = {"positional": False, "required": False}
    now["class Engine"]["add_request"].append(["priority", "KEYWORD_ONLY", False])
    now["class Engine"]["drain"] = []
    now["values ACCEPT"].append("typical")
    now["values errors"]["Busy"] = "busy"
    now["values ORDER"].insert(1, "invariant-lite")
    assert broken_python(gold, now) == []



def test_the_golden_pins_every_plugin_port_its_entry_point_group_and_every_default():
    """critic-4 e5: the plugin axes, their entry-point group names and the defaults a plugin relies on were not pinned."""
    with open(GOLDEN) as f:
        gold = json.load(f)["python"]
    assert {f"class {n}" for n in ("Mode", "Platform", "Table", "Drafter", "Mesh", "Update", "WarmBuckets", "UpdateWeights", "LogprobsOut")} <= set(gold)
    assert gold["values entry_points"] == {"PLATFORMS": "goethe_engine.platforms", "MODES": "goethe_engine.modes",
                                           "MODEL_TYPES": "goethe_engine.model_types", "DRAFTERS": "goethe_engine.drafters"}
    for c in ("Caps", "Config", "SamplingParams"):
        assert all("default" in v for v in gold[f"class {c}"].values() if isinstance(v, dict) and not v["required"]), c


if __name__ == "__main__":   # the golden's generator: merges the current layout in after a change meant to be published, never a breaking one
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        now = current(d)
    gold = json.load(open(GOLDEN)) if os.path.exists(GOLDEN) else {"abi": {}, "constants": {}, "manifest": {}, "python": {}}
    bad = broken(gold, now)
    if bad:
        sys.exit("refused: a published entry changed (the golden is kept):\n" + "\n".join(bad))
    merged = {k: {**gold.get(k, {}), **now[k]} for k in now}
    merged["python"] = now["python"]   # broken() proved every golden name kept: the current surface is a superset
    merged["abi"] = {s: {**gold["abi"].get(s, {}), **fs} for s, fs in now["abi"].items()}
    with open(GOLDEN, "w") as f:
        text = re.sub(r"\[\s+(\d+),\s+(\d+)\s+\]", r"[\1, \2]", json.dumps(merged, indent=1, sort_keys=True))   # [offset, size]
        f.write(re.sub(r'\[\s+("\w+"),\s+("\w+"),\s+(true|false)\s+\]', r"[\1, \2, \3]", text) + "\n")   # [parameter, kind, required]
    print(f"merged into {GOLDEN}", file=sys.stderr)
