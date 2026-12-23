"""The metal platform spike: the mlx executor (goethe_engine/backends/mlx_exec.py) against ref.py on the fixture models. mlx is not
batch-invariant, so parity is a float32 tolerance tier (TOL_*), not bitwise; skipped where mlx is absent."""
import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from conftest import run, toks
from goethe_engine import Config, Engine, SamplingParams as P, plugins as R
from goethe_engine.core.backend import Work
from goethe_engine.backends.mlx_exec import MlxBackend, attend, rms, rope
from goethe_engine.models.drafters import NgramDrafter, TreeDrafter
from goethe_engine.backends.ref import DraftLM, RefModel, TorchBackend, rms as ref_rms

# Absolute tolerances by tier. cpu: mlx's CPU stream, float32 summation order only. gpu: Metal; mlx's float32 matmul on this
# hardware (Apple M5, mlx 0.33) is reduced precision (~2.5e-3 relative per matmul), so the whole-model tier is far looser.
TOL = dict(cpu=dict(op=1e-5, logits=2e-4, kl=1e-8), gpu=dict(op=5e-2, logits=1e-1, kl=1e-3))
DEVS = [pytest.param(mx.cpu, id="cpu"), pytest.param(mx.gpu, id="gpu", marks=pytest.mark.skipif(
    not mx.metal.is_available(), reason="no metal"))]
tier = lambda d: TOL["cpu" if d == mx.cpu else "gpu"]

SMALL = dict(d=16, layers=1, heads=2, kv_heads=1, ffn=16, seed=5)  # the smallest fixture model (tests/test_spec.py)


def kl(a, b):
    la, lb = torch.log_softmax(torch.tensor(a).double(), -1), torch.log_softmax(torch.tensor(b).double(), -1)
    return float((la.exp() * (la - lb)).sum(-1).max())


@pytest.mark.parametrize("dev", DEVS)
def test_ops_match_the_reference_ops(dev):
    with mx.stream(dev):
        _ops(tier(dev)["op"])


def _ops(TOL_OP):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, 4, 8, generator=g)
    m = RefModel()
    inv, p = m.inv, torch.tensor([0, 3, 7, 19, 200])
    got = np.array(rope(mx.array(x.numpy()), mx.array(p.numpy()), mx.array(inv.numpy())))
    want = torch.stack([m._rope(x[i], int(p[i])) for i in range(5)]).numpy()
    assert np.abs(got - want).max() < TOL_OP
    v = torch.randn(5, 32, generator=g) * 3
    assert np.abs(np.array(rms(mx.array(v.numpy()))) - torch.stack([ref_rms(r) for r in v]).numpy()).max() < TOL_OP
    q, K, V = torch.randn(3, 2, 2, 8, generator=g), torch.randn(6, 2, 8, generator=g), torch.randn(6, 2, 8, generator=g)
    mask = torch.rand(3, 6, generator=g) > 0.3
    mask[:, 0] = True
    sc = torch.einsum("nkgd,tkd->nkgt", q, K) / 8 ** 0.5
    want = torch.einsum("nkgt,tkd->nkgd", torch.softmax(sc.masked_fill(~mask[:, None, None], -torch.inf), -1), V).reshape(3, -1)
    assert np.abs(np.array(attend(*(mx.array(a.numpy()) for a in (q, K, V, mask)))) - want.numpy()).max() < TOL_OP


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kw", [{}, SMALL])
def test_logits_match_the_reference_on_a_chunked_prompt_and_a_tree(kw, dev):
    m = RefModel(**kw)
    ref, ml = TorchBackend(m, 16, 4), MlxBackend(m, 16, 4, device=dev)
    TOL_LOGITS, TOL_KL = tier(dev)["logits"], tier(dev)["kl"]
    blocks, ma, kls = [3, 0, 7, 2], 0.0, 0.0
    toks_ = [3, 9, 27, 14, 1, 22, 5, 40, 33]
    tree = [7, 8, 9, 10, 11]
    for w in (Work(1, toks_[:5], 0, blocks[:2], 5), Work(1, toks_[5:], 5, blocks, 4),
              Work(1, tree, 9, blocks, 5, parents=[-1, 0, 0, 1, 2])):
        a, b = ref.step([w]).numpy(), ml.step([w])
        ma, kls = max(ma, np.abs(a - b).max()), max(kls, kl(a, b))
    assert ma < TOL_LOGITS and kls < TOL_KL, (ma, kls)
    ref.commit(1, 9, [0, 2, 4]), ml.commit(1, 9, [0, 2, 4])
    w = Work(1, [5], 12, blocks, 1)
    assert np.abs(ref.step([w]).numpy() - ml.step([w])).max() < TOL_LOGITS


@pytest.mark.parametrize("dev", DEVS)
def test_logits_of_a_batch_equal_the_rows_alone(dev):
    m, TOL_LOGITS = RefModel(), tier(dev)["logits"]
    ml = MlxBackend(m, 16, 4, device=dev)
    ws = [Work(0, [3, 9, 27, 14], 0, [0, 1], 4), Work(1, [5, 1, 5], 0, [2, 3], 1)]
    both = ml.step(ws)
    alone = np.concatenate([MlxBackend(m, 16, 4, device=dev).step([w]) for w in ws])
    assert both.shape == alone.shape == (5, m.V) and np.abs(both - alone).max() < TOL_LOGITS


@pytest.mark.parametrize("dev", DEVS)
def test_whole_fixture_logits_max_abs_and_kl_over_a_dense_sequence(dev):
    m, t = RefModel(), tier(dev)
    ref, ml = TorchBackend(m, 16, 4), MlxBackend(m, 16, 4, device=dev)
    seq = list(np.random.default_rng(0).integers(0, m.V, 48))
    w = Work(0, seq, 0, list(range(12)), len(seq))
    a, b = ref.step([w]).numpy(), ml.step([w])
    assert np.abs(a - b).max() < t["logits"] and kl(a, b) < t["kl"]


def test_greedy_engine_on_mlx_equals_the_dense_reference_with_spec_and_prefix_cache():
    m = RefModel()
    ps = [[3, 9, 27, 14, 3, 9, 27, 14, 3, 9], [5, 1, 5, 1, 5, 1, 7], [30, 31, 2]]
    for drafter in (None, NgramDrafter(), TreeDrafter(DraftLM(RefModel(**SMALL)))):
        eng = Engine(MlxBackend(m, 40, 2, device=mx.cpu), Config(max_num_seqs=3, max_num_batched_tokens=8, spec_k=3 if drafter else 0), drafter=drafter)
        for i, p in enumerate(ps):
            eng.add_request(i, p, P(max_tokens=10))
        got = toks(run(eng))
        for i, p in enumerate(ps):
            assert got[(i, 0)] == m.dense(p, 10), (type(drafter).__name__, i)


def test_registry_opens_the_metal_platform_on_a_reference_model():
    assert R.PLATFORMS["metal"].available()
    be = R.open_backend(None, RefModel(), platform="metal", model_type="decoder", num_blocks=8, block_size=2)
    assert isinstance(be, MlxBackend) and R.runner(be, Config()) is not None
    with pytest.raises(NotImplementedError, match="recurrent"):
        R.open_backend(None, RefModel(rec=(0,)), platform="metal", model_type="decoder")
