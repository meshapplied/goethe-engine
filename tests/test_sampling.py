import torch

from goethe_engine.core.sampling import SamplingParams as P
from goethe_engine.core.sampling import sample, uniform


def lg(r=6, v=40, seed=0):
    return torch.randn(r, v, generator=torch.Generator().manual_seed(seed))


def test_greedy_is_argmax_and_ignores_seed():
    x = lg()
    assert sample(x, [P()] * 6, [1] * 6, [0] * 6, [None] * 6) == x.argmax(1).tolist()


def test_seeded_determinism_and_token_index_changes_stream():
    x = lg()
    p = [P(temperature=1.0)] * 6
    a = sample(x, p, [5] * 6, list(range(6)), [None] * 6)
    assert a == sample(x, p, [5] * 6, list(range(6)), [None] * 6)
    many = [sample(x[:1], p[:1], [5], [i], [None])[0] for i in range(60)]
    assert len(set(many)) > 3 and uniform(5, 0) != uniform(5, 1) and uniform(5, 0) != uniform(6, 0)


def test_batch_invariance_rows_equal_singletons_in_any_order():
    x = lg(8)
    ps = [P(temperature=0.7 + i / 10, top_k=i % 4 * 5, top_p=1 - 0.1 * (i % 3)) if i % 3 else P() for i in range(8)]
    seeds, idx = list(range(100, 108)), [i * 3 for i in range(8)]
    batch = sample(x, ps, seeds, idx, [None] * 8)
    solo = [sample(x[i:i + 1], ps[i:i + 1], seeds[i:i + 1], idx[i:i + 1], [None])[0] for i in range(8)]
    assert batch == solo
    perm = [5, 2, 7, 0, 1, 6, 3, 4]
    shuf = sample(x[perm], [ps[i] for i in perm], [seeds[i] for i in perm], [idx[i] for i in perm], [None] * 8)
    assert shuf == [batch[i] for i in perm]


def test_top_k_top_p_restrict_support():
    x = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
    seen_k = {sample(x, [P(temperature=5.0, top_k=2)], [s], [0], [None])[0] for s in range(200)}
    assert seen_k == {0, 1}
    seen_p = {sample(x, [P(temperature=1.0, top_p=0.5)], [s], [0], [None])[0] for s in range(200)}
    assert seen_p == {0}  # p(0) = 0.64 alone covers 0.5
    seen_1 = {sample(x, [P(temperature=1.0, top_k=1)], [s], [0], [None])[0] for s in range(50)}
    assert seen_1 == {0}


def test_distribution_follows_softmax():
    x = torch.tensor([[1.0, 0.0, -1.0]])
    n = 4000
    c = torch.bincount(torch.tensor([sample(x, [P(temperature=1.0)], [7], [i], [None])[0] for i in range(n)]), minlength=3)
    want = torch.softmax(x[0], 0) * n
    assert ((c - want).abs() < 4 * (want * (1 - want / n)).sqrt()).all()


def test_mask_and_failure_rows():
    x = lg(3, 10)
    m = torch.zeros(10, dtype=torch.bool)
    m[3] = True
    nan = x.clone()
    nan[2, 4] = float("nan")
    out = sample(nan, [P(), P(temperature=1.0), P()], [0, 1, 2], [0, 0, 0], [m, m, None])
    assert out == [3, 3, -1]
    assert sample(x[:1], [P()], [0], [0], [torch.zeros(10, dtype=torch.bool)]) == [-1]


def test_validate():
    import pytest
    for bad in (P(temperature=-1), P(top_p=0), P(top_k=-1), P(max_tokens=0), P(n=2), P(stop_sequences=((),))):
        with pytest.raises(ValueError):
            bad.validate()


def test_large_vocab_fast_path_matches_full_sort():
    import numpy as np
    from goethe_engine.core.sampling import _sample_full

    rng = np.random.default_rng(123)
    # Peaked logits, tied boundary, top-p head, top-p flat fallback, pure top-k, top_k=1, and sparse mask
    x = rng.standard_normal((7, 2048)).astype(np.float32)
    x[0, [17, 99, 512]] = [12.0, 11.5, 11.0]
    x[1, 10:30] = 9.0
    x[2, :5] = [10.0, 9.5, 9.0, 8.5, 8.0]
    x[4, [42, 77]] = [11.0, 10.5]
    x[5, [3, 9]] = [10.0, 10.0]
    x[6, [11, 22, 33]] = [10.0, 9.5, 9.0]
    sparse = np.zeros(2048, dtype=bool)
    sparse[[11, 22, 33]] = True
    ps = [
        P(temperature=0.8, top_k=50, top_p=0.9),
        P(temperature=1.0, top_k=5, top_p=1.0),
        P(temperature=0.7, top_k=0, top_p=0.9),
        P(temperature=2.0, top_k=0, top_p=0.9),
        P(temperature=0.8, top_k=50, top_p=1.0),
        P(temperature=0.8, top_k=1, top_p=0.9),
        P(temperature=0.8, top_k=50, top_p=0.9),
    ]
    ms = [None, None, None, None, None, None, sparse]
    for seed in range(25):
        got = sample(x, ps, [seed] * len(ps), [0] * len(ps), ms)
        ref = []
        for r, p in enumerate(ps):
            row = x[r].copy()
            if ms[r] is not None:
                row[~ms[r]] = -np.inf
            ref.append(_sample_full(row, p, uniform(seed, 0)))
        assert got == ref


def test_nan_and_inf_edge_cases():
    import numpy as np

    # NaN in raw logits fails closed even when masked out; +inf with finite stays valid; +inf/-inf only fails
    x = np.array([[1.0, 2.0, np.nan], [1.0, np.inf, -np.inf], [np.inf, -np.inf, -np.inf]], dtype=np.float32)
    m = np.array([True, True, False])
    assert sample(x, [P(), P(), P()], [0, 0, 0], [0, 0, 0], [m, None, None]) == [-1, 1, -1]
    assert sample(np.empty((0, 16), np.float32), [], [], [], []) == []


# --- the host sampler's own parameters, each against a reference implementation ---------------------------------------------

def ref_dist(row, p):
    """Reference: softmax(row / T) in float64 over a stable descending sort, kept by top-k, top-p (mass before a token < top_p) and
    min-p (probability >= min_p times the largest), renormalized; vocabulary order."""
    import numpy as np
    z = np.asarray(row, np.float32) / np.float32(p.temperature)
    order = np.argsort(-z, kind="stable")
    e = np.exp(z[order].astype(np.float64) - float(z.max()))
    q = e / e.sum()
    keep = [(i < (p.top_k or len(q))) and (q[:i].sum() < p.top_p) and (q[i] >= p.min_p * q[0]) for i in range(len(q))]
    out = np.zeros(len(q))
    out[order] = q * keep / (q * keep).sum()
    return out, order


def ref_draw(q, order, u):
    """Inverse CDF of q walked in the sampler's order (descending probability) at u."""
    import numpy as np
    c = np.cumsum(q[order])
    return int(order[min(int((c < u * c[-1]).sum()), int(np.flatnonzero(q[order] > 0)[-1]))])


def ref_processed(row, p, tokens, nprompt):
    """Reference edits in torch float32: logit_bias, then Hugging Face's RepetitionPenaltyLogitsProcessor over prompt and output, then
    the frequency and presence penalties over the output (vLLM's apply_penalties)."""
    from transformers import RepetitionPenaltyLogitsProcessor
    x = torch.tensor(row, dtype=torch.float32)[None].clone()
    for t, b in p.logit_bias:
        x[0, t] += torch.tensor(b, dtype=torch.float32)
    if p.repetition_penalty != 1:
        x = RepetitionPenaltyLogitsProcessor(p.repetition_penalty)(torch.tensor([tokens]), x)
    c = torch.bincount(torch.tensor(tokens[nprompt:], dtype=torch.long), minlength=x.shape[1]).float()
    x = x - torch.tensor(p.frequency_penalty, dtype=torch.float32) * c
    x = x - torch.tensor(p.presence_penalty, dtype=torch.float32) * (c > 0).float()
    return x[0].numpy()


def test_min_p_keeps_what_the_reference_keeps_and_samples_its_distribution():
    """min_p's support equals Hugging Face's MinPLogitsWarper; seeded draws equal the inverse CDF of the reference distribution at the
    same uniform, on the full-sort path (small vocabulary) and on the head path (2048), alone and with top-k / top-p."""
    import numpy as np
    from transformers import MinPLogitsWarper
    from goethe_engine.core.sampling import dist
    rng = np.random.default_rng(7)
    for v in (40, 2048):
        x = (rng.standard_normal((4, v)) * 3).astype(np.float32)
        x[1, :min(v, 300)] = 9.0 - np.arange(min(v, 300)) * 0.001    # a flat head wider than 256: min_p's support reaches past it
        for p in (P(temperature=0.8, min_p=0.05), P(temperature=1.5, min_p=0.2, top_k=50), P(temperature=1.0, min_p=0.1, top_p=0.9),
                  P(temperature=1.2, min_p=0.01)):
            for r in range(len(x)):
                hf = MinPLogitsWarper(p.min_p)(None, torch.tensor(x[r] / np.float32(p.temperature))[None])[0]
                assert set(np.flatnonzero(dist(x[r], P(temperature=p.temperature, min_p=p.min_p)) > 0)) == set(
                    np.flatnonzero(np.isfinite(hf.numpy()))), (v, p, r)
                q, order = ref_dist(x[r], p)
                assert np.allclose(dist(x[r], p), q, atol=1e-12)
                for seed in range(20):
                    assert sample(x[r:r + 1], [p], [seed], [3], [None]) == [ref_draw(q, order, uniform(seed, 3))], (v, p, r, seed)


def test_penalties_and_logit_bias_edit_rows_as_the_reference_does():
    """The edited row equals the reference bit for bit (float32), and a request samples the edited row: its seeded draw and its greedy
    pick equal those of plain parameters over the reference's row."""
    import numpy as np
    from goethe_engine.core.sampling import dist, processed
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((3, 64)) * 2).astype(np.float32)
    x[:, 5] = 0.0
    tokens, nprompt = [1, 2, 5, 9, 9, 2, 40, 40, 40, 7], 4
    for p in (P(repetition_penalty=1.3), P(repetition_penalty=0.7), P(frequency_penalty=0.6), P(presence_penalty=-1.2),
              P(logit_bias=((3, 7.5), (40, -100.0))), P(repetition_penalty=1.2, frequency_penalty=0.4, presence_penalty=0.5, logit_bias=((9, 2.0),))):
        for t in (0.0, 0.9):
            q = P(temperature=t, top_k=8, repetition_penalty=p.repetition_penalty, frequency_penalty=p.frequency_penalty,
                  presence_penalty=p.presence_penalty, logit_bias=p.logit_bias)
            for r in range(len(x)):
                want = ref_processed(x[r], q, tokens, nprompt)
                assert np.array_equal(processed(x[r], q, tokens, nprompt), want), (q, r)
                plain = P(temperature=t, top_k=8)
                if t:
                    assert np.array_equal(dist(x[r], q, hist=(tokens, nprompt)), dist(want, plain))
                for seed in range(10):
                    assert sample(x[r:r + 1], [q], [seed], [5], [None], [(tokens, nprompt)]) == sample(want[None], [plain], [seed], [5], [None])


def test_logprobs_are_the_raw_rows_log_softmax_and_its_top_n():
    import numpy as np
    from goethe_engine.core.sampling import logprobs
    x = torch.randn(3000, generator=torch.Generator().manual_seed(2)) * 4
    ref = torch.log_softmax(x.double(), 0)
    for n in (0, 1, 5, 20):
        lp, top = logprobs(x, 17, n)
        assert abs(lp - float(ref[17])) < 1e-12 and len(top) == n
        v, i = torch.topk(ref, n)
        assert [t for t, _ in top] == i.tolist() and np.allclose([y for _, y in top], v.numpy(), atol=1e-12)


def test_host_parameters_validate():
    import pytest
    from goethe_engine.core.sampling import from_request
    for bad in (P(min_p=1.5), P(repetition_penalty=0), P(presence_penalty=2.5), P(frequency_penalty=-3), P(logit_bias=((1, 101.0),)),
                P(logit_bias=((-1, 1.0),)), P(logprobs=21), P(min_tokens=-1)):
        with pytest.raises(ValueError):
            bad.validate()
    assert from_request(dict(logit_bias={"7": 1, "3": -2})).logit_bias == ((3, -2.0), (7, 1.0))
    with pytest.raises(ValueError, match="token ids"):
        from_request(dict(logit_bias={"x": 1}))
    assert P().host_only is None and P(min_p=0.1).host_only == "min_p" and P(logprobs=0).host_only == "logprobs"
    assert P(min_tokens=2).host_only == "min_tokens" and P(priority=-1).host_only is None   # the scheduler's, on every backend
