import numpy as np

from ecgdx.metrics import (
    bootstrap_auroc,
    expected_calibration_error,
    f1_at,
    macro_auroc,
    paired_bootstrap_auroc,
    tune_thresholds,
)


def _data(seed=0, n=400, noise=1.0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 5)) < 0.3).astype(int)
    score = y + noise * rng.normal(size=y.shape)
    return y, 1 / (1 + np.exp(-score))


def test_macro_auroc_bounds():
    y, _ = _data()
    assert macro_auroc(y, y.astype(float)) == 1.0
    assert abs(macro_auroc(y, 1 - y.astype(float))) < 1e-12


def test_thresholds_and_f1():
    y, p = _data(noise=0.2)
    thr = tune_thresholds(y, p)
    f1 = f1_at(y, p, thr)
    assert thr.shape == (5,) and (f1 > 0.9).all()
    # The tuned threshold is at least as good as 0.5 on the data it was tuned on.
    assert (f1 >= f1_at(y, p, np.full(5, 0.5)) - 1e-12).all()


def test_ece():
    rng = np.random.default_rng(0)
    p = rng.random((20000, 1))
    y = (rng.random((20000, 1)) < p).astype(int)  # perfectly calibrated by construction
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 0.3, 0, 1)) > 0.2


def test_bootstrap():
    y, p = _data()
    per, macro = bootstrap_auroc(y, p, n_boot=100)
    assert per.shape == (100, 5) and macro.shape == (100,)
    lo, hi = np.percentile(macro, [2.5, 97.5])
    assert lo < macro_auroc(y, p) < hi


def test_paired_bootstrap():
    y, p = _data(noise=1.0)
    _, better = _data(noise=0.3)
    d, pval, (lo, hi) = paired_bootstrap_auroc(y, p, p, n_boot=200)
    assert d == 0 and pval == 1.0
    y2, good = _data(seed=0, noise=0.3)
    _, bad = _data(seed=0, noise=2.0)
    d, pval, (lo, hi) = paired_bootstrap_auroc(y2, good, bad, n_boot=200)
    assert d > 0 and pval < 0.01 and lo > 0
