"""The package's layout is enforced, not reviewed. Layering: every import (lazy and dynamic ones too, a root attribute, a path from
__file__ into another layer's directory) points down the layers: core imports only core; pack, text, backends, models and modes import
core and the layers below them; serve reaches a platform or a mode only through the app modules; only the cli modules (by full name:
goethe_engine.cli, pack.cli, serve.cli and the __main__s) import anything, and nothing outside serve imports serve but goethe_engine.cli.
Third parties: numpy and the standard library, and an optional extra only in the module listed for it. Line budget: the package's total
lines may only go down (BUDGET, lowered as code goes), and a file over CAP lines is a listed waiver that may only shrink."""
import ast
import os
import sys

import goethe_engine

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "goethe_engine")
ALLOWED = {"core": {"core"}, "pack": {"core", "pack"}, "text": {"core", "text"}, "backends": {"core", "pack", "backends"},
           "models": {"core", "pack", "text", "backends", "models"}, "modes": {"core", "modes"},
           "serve": {"core", "pack", "text", "models", "app", "serve"}}   # a layer -> what it may import
APP = {"api", "check", "conformance", "plugins"}   # the top modules: anything but serve
CLI = {"goethe_engine.cli", "goethe_engine.pack.cli", "goethe_engine.serve.cli", "goethe_engine.__main__", "goethe_engine.pack.__main__"}
THIRD_PARTY = {"numpy"}
EXTRAS = {"goethe_engine.backends.ref": {"torch"}, "goethe_engine.backends.ref_seq2seq": {"torch"}, "goethe_engine.models.embed": {"torch"},
          "goethe_engine.models.drafters": {"torch"}, "goethe_engine.models.media": {"jinja2"}, "goethe_engine.text.grammar": {"torch", "xgrammar"},
          "goethe_engine.text.tokenizer": {"transformers", "tokenizers", "jinja2"}}   # module -> the optional extras it imports lazily
DYNAMIC = {"goethe_engine": "its lazy names (_LAZY, checked to be core's)", "goethe_engine.conformance": "the factory its command line names"}
LAYERS = set(ALLOWED) | APP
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
    """(absolute module, line) of every import in tree, at any depth: statements, importlib.import_module / __import__ ("<dynamic>" where
    the name is no literal), goethe_engine.X attributes, and a layer directory named in a call that reads a path from __file__."""
    pkg = name.split(".") if rel[-1] == "__init__" else name.split(".")[:-1]
    up = lambda level, mod: ".".join(pkg[:len(pkg) - level + 1] + ([mod] if mod else []))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            yield from ((a.name, n.lineno) for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            base = up(n.level, n.module) if n.level else n.module
            if base == "goethe_engine" or (n.level and not n.module):   # `from . import x`: x may be a module; the root's x its lazy module
                yield from ((f"{base}.{goethe_engine._LAZY.get(a.name, a.name) if base == 'goethe_engine' else a.name}", n.lineno) for a in n.names)
            else:
                yield base, n.lineno
        elif isinstance(n, ast.Call) and ast.unparse(n.func) in ("importlib.import_module", "import_module", "__import__"):
            a = n.args[0] if n.args else None
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                lvl = len(a.value) - len(a.value.lstrip("."))
                yield (up(lvl, a.value[lvl:]) if lvl else a.value), n.lineno
            else:
                yield "<dynamic>", n.lineno
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "goethe_engine":
            yield f"goethe_engine.{n.attr}", n.lineno
        elif isinstance(n, ast.Call) and any(isinstance(x, ast.Name) and x.id == "__file__" for x in ast.walk(n)):
            yield from ((f"goethe_engine.{x.value}", n.lineno) for x in ast.walk(n) if isinstance(x, ast.Constant) and x.value in LAYERS)


def layer(mod):
    """The layer of a goethe_engine module: its subpackage, "cli" for an entry point, "app" for the other top modules, "root"."""
    parts = mod.split(".")
    if mod in CLI:
        return "cli"
    if len(parts) == 1 or parts[1] == "__version__":
        return "root"
    return parts[1] if parts[1] in ALLOWED else "app" if parts[1] in APP else "?" + parts[1]


def violations(mods):
    out = []
    for name, (rel, tree) in mods.items():
        src = layer(name)
        for target, line in imports(name, rel, tree):
            where = f"{'/'.join(rel)}.py:{line} imports {target}"
            top = target.split(".")[0]
            if target == "<dynamic>":
                out += [] if name in DYNAMIC else [f"{where}: a dynamic import the check cannot read (DYNAMIC lists the allowed ones)"]
                continue
            if top != "goethe_engine":
                if top not in THIRD_PARTY | EXTRAS.get(name, set()) and top not in sys.stdlib_module_names:
                    out.append(f"{where}: a third party outside numpy and the extras EXTRAS lists for this module")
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
    bad = violations(mods) + [f"the root's lazy name {k} is {v}: the root is reachable from every layer" for k, v in goethe_engine._LAZY.items()
                              if not v.startswith("core.")]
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
    # critic-4 e3: dynamic imports, the root's names, a path into another layer, a module named cli that is no entry point, third parties
    # outside core, and serve reaching past plugins into a platform or a mode
    assert len(one("goethe_engine.core.cli", "import torch\nfrom ..serve import server")) == 2
    assert len(one("goethe_engine.core.kv", "import importlib\nm = importlib.import_module('goethe_engine.serve.server')\nt = __import__('torch')")) == 2
    assert one("goethe_engine.core.kv", "import importlib\nm = importlib.import_module('..pack.fit', __package__)")
    assert one("goethe_engine.core.kv", "import importlib\nname = 'x'\nm = importlib.import_module(name)")   # one the check cannot read
    assert one("goethe_engine.core.kv", "import goethe_engine\nx = goethe_engine.plugins.PLATFORMS")
    assert one("goethe_engine.core.kv", "from goethe_engine import Engine") == []   # the root's lazy names are core's
    assert one("goethe_engine.core.kv", "import os\np = os.path.join(os.path.dirname(__file__), '..', 'pack', 'schema')")
    assert one("goethe_engine.pack.fit", "import torch")
    assert one("goethe_engine.text.tokenizer", "import tokenizers") == []   # a listed optional extra
    assert len(one("goethe_engine.serve.server", "from ..modes import rl\nfrom ..backends.gc import abi")) == 2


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
