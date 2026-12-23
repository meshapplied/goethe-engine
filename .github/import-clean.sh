#!/bin/sh
# A CPU-only minimal host: the package installed with its one dependency (numpy), no torch, no transformers. The pack and index tooling
# must import and run: --help, --version, and `pack verify` on a toy pack (refused when its key is not pinned, ok when its key is pinned).
# Then the same venv plus only the [serve] extra (still no torch) answers a chat request on the toy pack: a chat template needs jinja2.
set -eu
root=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
if command -v uv >/dev/null; then
    uv venv -q "$work/venv"
    add() { uv pip install -q --python "$work/venv/bin/python" "$1"; }
else
    python -m venv "$work/venv"
    add() { "$work/venv/bin/pip" install -q "$1"; }
fi
add "$root"
py="$work/venv/bin/python"
ge="$work/venv/bin/goethe-engine"
! "$py" -c "import torch" 2>/dev/null || { echo "torch is installed: not a minimal host"; exit 1; }
"$py" -c "
import goethe_engine, goethe_engine.cli, goethe_engine.pack.cli, goethe_engine.pack.index, goethe_engine.pack.sign, goethe_engine.pack.structure
import sys; assert 'torch' not in sys.modules and 'transformers' not in sys.modules, 'tooling imported torch'"
"$ge" --version
"$ge" --help >/dev/null
for c in "index verify" "pack match" "pack verify" "pack runs"; do "$ge" $c --help >/dev/null; done
cc -std=c99 -O1 -shared -fPIC -o "$work/libgck.so" "$root/tests/mock/gck_mock.c"
WORK="$work" PYTHONPATH="$root/tests" "$py" -c "
import os
from toypack import Key, toy_pack
w = os.environ['WORK']
k = Key(w)
toy_pack(w + '/pack', k, w + '/libgck.so')
open(w + '/kid', 'w').write(k.kid)"
pack="$work/pack/toy.gcpack"
set +e
"$ge" pack verify "$pack" 2>"$work/err"; rc=$?
set -e
[ "$rc" = 1 ] && grep -q REFUSED "$work/err" && ! grep -q Traceback "$work/err" || { echo "unpinned key not refused cleanly (exit $rc)"; cat "$work/err"; exit 1; }
WORK="$work" "$py" -c "
import contextlib, io, json, os
from goethe_engine.pack import cli as PC, sign
w = os.environ['WORK']
sign.TRUSTED_KEY_IDS = (open(w + '/kid').read(),)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    PC.main(['verify', w + '/pack/toy.gcpack'])
assert json.loads(buf.getvalue())['ok'] is True
with contextlib.redirect_stdout(io.StringIO()):
    PC.main(['show', w + '/pack/toy.gcpack'])"
add "$root[serve]"
HF_HUB_OFFLINE=1 WORK="$work" PYTHONPATH="$root/tests" "$py" -c "
import json, os, threading, urllib.request
from tokenizers import Tokenizer, models
from toypack import Key, toy_pack
from goethe_engine.pack import select as PS, sign
from goethe_engine.serve import cli as SC
w = os.environ['WORK']
k = Key(w)
sign.TRUSTED_KEY_IDS = (k.kid,)
pack, wts, _ = toy_pack(w + '/chat', k, w + '/libgck.so')
os.makedirs(w + '/tok')
Tokenizer(models.WordLevel({f't{i}': i for i in range(53)}, unk_token='t0')).save(w + '/tok/tokenizer.json')
json.dump(dict(tokenizer_class='PreTrainedTokenizerFast', unk_token='t0', chat_template='{% for m in messages %}{{ m.content }}{% endfor %}'),
          open(w + '/tok/tokenizer_config.json', 'w'))
PS.device = lambda i=None: dict(platform='cuda', name='toy', cc='12.0', sms=170, smem_block=1, cuda='12.8', arch_ok=PS.cuda_arch_ok)
httpd, _ = SC.make_server(SC.parser().parse_args(['--pack', pack, '--weights', wts, '--tokenizer', w + '/tok', '--port', '0']))
threading.Thread(target=httpd.serve_forever, daemon=True).start()
req = urllib.request.Request(f'http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions',
                             json.dumps(dict(messages=[dict(role='user', content='t5')], max_tokens=4, temperature=0)).encode())
r = json.loads(urllib.request.urlopen(req, timeout=60).read())
assert r['usage']['completion_tokens'] == 4, r
import sys; assert 'torch' not in sys.modules, 'serve imported torch'" 2>"$work/err" || { echo "the [serve] extra does not answer a chat request"; cat "$work/err"; exit 1; }
echo "import-clean: ok"
rm -rf "$work"
