"""goethe_engine.errors carries no exception class that nothing in the package ever raises."""
import os

from goethe_engine import errors


def _subclasses(cls):
    for c in cls.__subclasses__():
        yield c
        yield from _subclasses(c)


def test_every_error_class_is_raised_somewhere_in_the_package():
    pkg_dir = os.path.dirname(errors.__file__)
    lines = []
    for root, _, files in os.walk(pkg_dir):
        for f in files:
            if f.endswith(".py") and f != "errors.py":
                lines += open(os.path.join(root, f)).readlines()
    src = "".join(l for l in lines if "class " not in l)
    for cls in _subclasses(errors.EngineError):
        if not cls.__subclasses__():   # a leaf: a base class need not be raised directly if a subclass is
            assert f"{cls.__name__}(" in src, f"{cls.__name__} is never raised"
