from __future__ import annotations

import numpy as np
import pytest

from ecgdx.data import Dataset

TINY_TF = {"patch_len": 25, "d_model": 16, "depth": 1, "heads": 2}


@pytest.fixture
def tiny_ds() -> Dataset:
    """60 synthetic ECGs where class 0 has a visible bump in lead II, so models can learn."""
    rng = np.random.default_rng(0)
    n = 60
    y = (rng.random((n, 5)) < 0.4).astype(np.uint8)
    y[np.arange(n) % 5 == 0, 0] = 1
    x = rng.normal(0, 0.1, (n, 12, 1000)).astype(np.float32)
    x[y[:, 0] == 1, 1, 400:450] += 1.0
    fold = np.array([1 + i % 8 for i in range(40)] + [9] * 10 + [10] * 10)
    return Dataset(
        x=x.astype(np.float16),
        y=y,
        fold=fold,
        ecg_id=np.arange(1, n + 1),
        patient_id=np.arange(1, n + 1),
        age=np.full(n, 60.0),
        sex=np.zeros(n, int),
    )
