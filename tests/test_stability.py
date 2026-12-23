"""docs/STABILITY.md names every public name (stable, experimental or internal) and the frozen leftovers are gone: the speculative
algorithms are the pack's round kinds, and no test-only drafter is left in the package."""
import os
import re

from goethe_engine import Engine, errors, pack, ref, registry, spec
from goethe_engine.ref import RefModel, TorchBackend

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def test_spec_algorithms_are_the_pack_s_round_kinds():
    assert not hasattr(spec, "ALGOS")
    e = Engine(TorchBackend(RefModel(), 16, 4))
    algos = e.spec_algorithms()
    assert set(algos) == set(pack.POLICIES) and "mtp" in algos and all("device round" in r for r in algos.values())


def test_no_test_only_drafter_in_the_package():
    assert not hasattr(ref, "ModelDrafter")


def sections():
    text = open(os.path.join(ROOT, "docs", "STABILITY.md")).read()
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip().lower()
        elif cur:
            out[cur] = out.get(cur, "") + line + "\n"
    return out


def test_stability_lists_every_public_name_once():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_frozen import PORTS
    s = sections()
    assert set(s) >= {"stable", "experimental", "internal"}
    named = {k: set(re.findall(r"`([^`]+)`", v)) for k, v in s.items()}
    every = set().union(*named.values())
    import goethe_engine
    want = set(goethe_engine._LAZY) | set(PORTS) | {c.__name__ for c in vars(errors).values() if isinstance(c, type) and issubclass(c, errors.EngineError)}
    want |= {f"goethe_engine.{f[:-3]}" for f in os.listdir(os.path.join(ROOT, "goethe_engine")) if f.endswith(".py") and not f.startswith("_")}
    want |= {f"registry.{t}" for t in ("PLATFORMS", "MODES", "MODEL_TYPES", "DRAFTERS")} | {t.group for t in (registry.PLATFORMS, registry.MODES,
                                                                                                         registry.MODEL_TYPES, registry.DRAFTERS)}
    assert not want - every, f"STABILITY.md does not name {sorted(want - every)}"
    dup = [n for n in every if sum(n in v for v in named.values()) > 1]
    assert not dup, f"named in two lists: {dup}"
    assert {"Mode", "goethe_engine.rl", "goethe_engine.mesh", "goethe_engine.replicas", "receipt"} <= named["experimental"]
