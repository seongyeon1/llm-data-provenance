"""Model-free checks for the scoring math and test orientation."""

import torch

from provenance import compare, token_scores


def test_scores_higher_when_targets_are_likely() -> None:
    torch.manual_seed(0)
    logits = torch.randn(50, 100)
    likely = logits.argmax(-1)
    unlikely = logits.argmin(-1)
    hi, lo = token_scores(logits, likely), token_scores(logits, unlikely)
    for m in ("loss", "min_k", "min_k_pp"):
        assert hi[m] > lo[m], m


def test_min_k_pp_matches_manual_formula() -> None:
    logits = torch.tensor([[2.0, 0.0, -1.0]])
    ids = torch.tensor([0])
    logp = logits.log_softmax(-1)[0]
    p = logp.exp()
    mu = (p * logp).sum()
    sigma = ((p * logp**2).sum() - mu**2).sqrt()
    assert abs(token_scores(logits, ids)["min_k_pp"] - ((logp[0] - mu) / sigma).item()) < 1e-5


def test_compare_detects_shift_and_not_noise() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(200, generator=g).tolist()
    b = torch.randn(200, generator=g).tolist()
    assert compare([x + 1 for x in a], b)["p_value"] < 1e-6
    assert compare(a, b)["p_value"] > 0.01
