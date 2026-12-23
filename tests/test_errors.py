"""goethe_engine.errors carries no class the package never raises or builds on, and pack/schema/errors.json names every class's code."""
import ast
import json
import os

from goethe_engine.core import errors, params

PKG = os.path.dirname(os.path.dirname(errors.__file__))


def _used_names():
    """Names the package raises (raise X, raise X(...), raise mod.X(...)) or subclasses, read from its syntax trees."""
    name = lambda n: n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else None
    used = set()
    for root, _, files in os.walk(PKG):
        for f in files:
            if f.endswith(".py") and os.path.join(root, f) != errors.__file__:
                for n in ast.walk(ast.parse(open(os.path.join(root, f)).read())):
                    if isinstance(n, ast.Raise) and n.exc is not None:
                        used.add(name(n.exc.func if isinstance(n.exc, ast.Call) else n.exc))
                    elif isinstance(n, ast.ClassDef):
                        used |= {name(b) for b in n.bases}
    return used


def test_every_error_class_is_raised_or_built_on_and_its_code_is_in_the_spec():
    classes = [c for c in vars(errors).values() if isinstance(c, type) and issubclass(c, errors.EngineError)]
    used = _used_names() | {c.__base__.__name__ for c in classes}
    assert [c.__name__ for c in classes if c.__name__ not in used] == [], "never raised"
    codes = json.load(open(os.path.join(params.SPEC, "errors.json")))["codes"]
    assert [c.code for c in classes if c is not errors.EngineError and c.code not in codes] == [], "not in pack/schema/errors.json"
