"""The package's layout is enforced, not reviewed. Layering: every import (lazy ones too) points down the layers: core imports only core,
numpy and the standard library; pack, text, backends, models and modes import core and the layers below them; only the cli modules
(cli and __main__: goethe_engine.cli, pack.cli, serve.cli) import anything, and nothing outside serve imports serve but goethe_engine.cli. Line budget: the
package's total lines may only go down (BUDGET, lowered as code goes), and a file over CAP lines is a listed waiver that may only shrink."""
import ast
import os
import sys

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goethe_engine")
ALLOWED = {"core": {"core"}, "pack": {"core", "pack"}, "text": {"core", "text"}, "backends": {"core", "pack", "backends"},
           "models": {"core", "pack", "text", "backends", "models"}, "modes": {"core", "modes"}}   # a layer -> what it may import
APP = {"api", "check", "conformance", "plugins"}   # the top modules: anything but serve
CORE_THIRD_PARTY = {"numpy"}
CAP, BUDGET = 500, 11343
WAIVED = {"check.py": 1012, "backends/gc/backend.py": 837, "core/engine.py": 863, "serve/handler.py": 541}   # file -> lines, only down


def modules():
    """{dotted module: (path, syntax tree)} of every file of the package. O(package bytes)."""
    out = {}
    for d, _, fs in os.walk(PKG):
        for f in fs:
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(d, f), PKG)[:-3].split(os.sep)
                name = ".".join(["goethe_engine"] + [p for p in rel if p != "__init__"])
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    out[name] = (rel, ast.parse(fh.read()))
    return out


def imports(name, rel, tree):
    """(absolute module, line) of every import statement in tree, at any depth."""
    pkg = name.split(".") if rel[-1] == "__init__" else name.split(".")[:-1]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            yield from ((a.name, n.lineno) for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = ".".join(pkg[:len(pkg) - n.level + 1] + ([n.module] if n.module else [])) if n.level else n.module
            if base == "goethe_engine" or (n.level and not n.module):   # `from . import x`: x may be a module
                yield from ((f"{base}.{a.name}", n.lineno) for a in n.names)
            else:
                yield base, n.lineno


def layer(mod):
    """The layer of a goethe_engine module: its subpackage, "cli" for an entry point, "app" for the other top modules, "root"."""
    parts = mod.split(".")
    if parts[-1] in ("cli", "__main__"):
        return "cli"
    if len(parts) == 1 or parts[1] == "__version__":
        return "root"
    return parts[1] if parts[1] in ALLOWED or parts[1] == "serve" else "app" if parts[1] in APP else "?" + parts[1]


def violations(mods):
    out = []
    for name, (rel, tree) in mods.items():
        src = layer(name)
        for target, line in imports(name, rel, tree):
            where = f"{'/'.join(rel)}.py:{line} imports {target}"
            top = target.split(".")[0]
            if top != "goethe_engine":
                if src == "core" and top not in CORE_THIRD_PARTY and top not in sys.stdlib_module_names:
                    out.append(f"{where}: core imports only numpy and the standard library")
                continue
            dst = layer(target)
            if dst.startswith("?"):
                out.append(f"{where}: an unknown layer")
            elif target.startswith("goethe_engine.serve") and not name.startswith("goethe_engine.serve") and name != "goethe_engine.cli":
                out.append(f"{where}: nothing imports serve but goethe_engine.cli")
            elif src in ALLOWED and dst not in ALLOWED[src] | {"root"}:
                out.append(f"{where}: {src} imports only {sorted(ALLOWED[src])}")
            elif src == "app" and dst == "cli":
                out.append(f"{where}: a cli is an entry point, nothing imports it")
    return out


def test_every_import_points_down_the_layers():
    mods = modules()
    assert {layer(m) for m in mods} <= set(ALLOWED) | {"serve", "app", "cli", "root"}, "a module outside every layer"
    bad = violations(mods)
    assert not bad, "\n".join(bad)


def test_the_layering_check_catches_each_kind_of_import():
    def one(name, src):
        rel = name.split(".")[1:] or ["__init__"]
        return violations({name: (rel, ast.parse(src))})
    assert one("goethe_engine.core.kv", "from .sampling import mix\nimport numpy\nimport heapq") == []
    assert one("goethe_engine.core.kv", "def f():\n    from ..pack import manifest")   # a lazy import counts
    assert one("goethe_engine.core.kv", "import torch")
    assert one("goethe_engine.pack.fit", "from ..backends import ref")
    assert one("goethe_engine.modes.rl", "from .. import plugins")
    assert one("goethe_engine.api", "from .serve import cli")
    assert one("goethe_engine.serve.cli", "from ..pack import manifest\nfrom .. import api") == []
    assert one("goethe_engine.cli", "from .serve import cli") == []


def lines():
    """{path relative to the package: lines} of every file of the package."""
    out = {}
    for d, _, fs in os.walk(PKG):
        for f in fs:
            if f.endswith(".py"):
                with open(os.path.join(d, f), "rb") as fh:
                    out[os.path.relpath(os.path.join(d, f), PKG).replace(os.sep, "/")] = fh.read().count(b"\n")
    return out


def test_the_package_only_shrinks():
    n = sum(lines().values())
    assert n <= BUDGET, f"the package has {n} lines, over its budget {BUDGET}: delete first, or raise BUDGET and say why in the PR"
    assert BUDGET - n < 200, f"the package shrank to {n} lines: lower BUDGET to {n}"


def test_a_file_over_the_cap_is_a_shrinking_waiver():
    ls = lines()
    over = {f: n for f, n in ls.items() if n > CAP and f not in WAIVED}
    assert not over, f"over {CAP} lines: {over} (split it by job)"
    grew = {f: (ls.get(f), n) for f, n in WAIVED.items() if ls.get(f, 0) > n}
    assert not grew, f"a waived file grew (now, waiver): {grew}"
    stale = sorted(f for f in WAIVED if ls.get(f, 0) <= CAP or WAIVED[f] - ls[f] >= 50)
    assert not stale, f"lower or drop these waivers: {stale}"
