"""Entry-point discovery: a plugin package installed in its own venv adds a platform, a mode, a model type and a drafter by name, with no
edit to the core; a name no table or plugin has is refused typed."""
import base64
import hashlib
import os
import subprocess
import sysconfig
import venv
import zipfile

import pytest

from goethe_engine import plugins as R

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

PLUGIN = '''
import numpy as np
from goethe_engine.core.backend import KVGeometry
from goethe_engine.core.engine import Mode
from goethe_engine.plugins import Platform


class Backend:
    """Logits that put all mass on token (last token + 1) % vocab: a closed form."""
    def __init__(self, pack, weights, *, mesh, model_type, **kw):
        self.geometry, self.vocab_size, self.max_seqs, self.model_type = KVGeometry(4, 32), 16, 4, model_type

    def step(self, work):
        rows = []
        for w in work:
            for t in w.tokens[len(w.tokens) - w.want:]:
                r = np.full(self.vocab_size, -1e9, np.float32)
                r[(t + 1) % self.vocab_size] = 0
                rows.append(r)
        return np.array(rows, np.float32).reshape(-1, self.vocab_size)

    def copy_blocks(self, pairs):
        pass

    def release(self, sid):
        pass


PLATFORM = Platform(Backend, lambda i=None: dict(platform="dummy", name="cpu"), lambda i: None, lambda: False)


class Echo(Mode):
    def stats(self):
        return {"echo": True}


def runner(backend, cfg, **kw):
    return ("dummy-runner", backend)


class Drafter:
    needs = dict(tree=False, taps=())

    def __init__(self, k=1):
        self.k = k

    def propose(self, seqs, k):
        return [[(s.tokens[-1] + 1 + i) % 16 for i in range(min(k, self.k))] for s in seqs]
'''

ENTRY_POINTS = """[goethe_engine.platforms]
dummy = goethe_dummy:PLATFORM
[goethe_engine.modes]
echo = goethe_dummy:Echo
[goethe_engine.model_types]
dummy-type = goethe_dummy:runner
[goethe_engine.drafters]
dummy-draft = goethe_dummy:Drafter
"""

USE = '''
import sys
from goethe_engine import Config, Engine, SamplingParams, plugins as R
assert R.__file__.startswith(sys.argv[1]), R.__file__   # the worktree's core, unedited
assert "dummy" in R.PLATFORMS and "dummy" in sorted(R.PLATFORMS) and "echo" in sorted(R.MODES)
be = R.open_backend("none.gcpack", None, platform="dummy", model_type="decoder")
assert type(be).__module__ == "goethe_dummy"
e = Engine(be, Config(max_model_len=24, spec_k=2), drafter=R.DRAFTERS["dummy-draft"](k=2), mode=R.open_mode("echo"))
e.add_request("a", [3, 4], SamplingParams(max_tokens=5))
out = []
while e.has_work():
    out += e.step()
assert sum((o.token_ids for o in out), []) == [5, 6, 7, 8, 9] and out[-1].stats["echo"], out
assert e.m["spec_accepted"] > 0
assert R.MODEL_TYPES["dummy-type"](be, None) == ("dummy-runner", be)
for table in (R.PLATFORMS, R.MODES, R.MODEL_TYPES, R.DRAFTERS):
    assert "nope" not in table
try:
    R.open_backend("none.gcpack", None, platform="nope")
    raise SystemExit("an unknown platform opened")
except ValueError as x:
    assert "dummy" in str(x), x
print("ok")
'''


def wheel(d):
    """A wheel of the plugin, written by hand (a wheel is a zip with a dist-info): pip installs it offline, no build backend."""
    di = "goethe_dummy-0.1.dist-info"
    files = {"goethe_dummy.py": PLUGIN, f"{di}/METADATA": "Metadata-Version: 2.1\nName: goethe-dummy\nVersion: 0.1\n",
             f"{di}/WHEEL": "Wheel-Version: 1.0\nGenerator: hand\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
             f"{di}/entry_points.txt": ENTRY_POINTS}
    rec = [f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(t.encode()).digest()).rstrip(b'=').decode()},{len(t.encode())}"
           for n, t in files.items()] + [f"{di}/RECORD,,"]
    path = os.path.join(d, "goethe_dummy-0.1-py3-none-any.whl")
    with zipfile.ZipFile(path, "w") as z:
        for n, t in files.items():
            z.writestr(n, t)
        z.writestr(f"{di}/RECORD", "\n".join(rec) + "\n")
    return path


def test_a_plugin_installed_in_a_venv_is_found_by_name_with_no_core_edit(tmp_path):
    pytest.importorskip("ensurepip")   # a distro python without it cannot make a venv with pip
    env = str(tmp_path / "venv")
    venv.create(env, with_pip=True)
    py = os.path.join(env, "bin", "python")
    site = subprocess.run([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True,
                          check=True).stdout.strip()
    with open(os.path.join(site, "core.pth"), "w") as f:   # the core from this worktree, numpy from the test interpreter
        f.write(os.path.abspath(ROOT) + "\n" + sysconfig.get_paths()["purelib"] + "\n")
    subprocess.run([py, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheel(str(tmp_path))], check=True)
    r = subprocess.run([py, "-c", USE, os.path.abspath(os.path.join(ROOT, "goethe_engine"))], capture_output=True, text=True,
                       cwd=str(tmp_path))
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_no_platform_stub_and_an_unknown_name_is_refused_typed():
    assert None not in R.PLATFORMS.values() and not {"rocm", "vulkan"} & set(R.PLATFORMS)
    with pytest.raises(ValueError, match="platform 'rocm'"):
        R.open_backend("x.gcpack", [], platform="rocm")
    with pytest.raises(KeyError):
        R.DRAFTERS["nope"]


def test_the_reference_drafters_are_a_core_plugin_module():
    from goethe_engine.models.drafters import NgramDrafter, TreeDrafter
    assert isinstance(R.DRAFTERS["ngram"](), NgramDrafter) and R.DRAFTERS["tree"] is not None
    assert TreeDrafter.__module__ == "goethe_engine.models.drafters"
    assert not os.path.exists(os.path.join(ROOT, "tests", "hostdraft.py"))


def test_a_plugin_value_of_the_wrong_kind_is_refused_typed(monkeypatch):
    class EP:
        name, group = "bad", "goethe_engine.platforms"

        def load(self):
            return object()
    monkeypatch.setattr(R, "entry_points", lambda group: [EP()] if group == EP.group else [])
    t = R.Table("goethe_engine.platforms", {}, R.Platform)
    with pytest.raises(TypeError, match="Platform"):
        t["bad"]

