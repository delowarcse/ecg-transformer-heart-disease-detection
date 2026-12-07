import io
import zipfile

import numpy as np
import pytest

from ecgdx.data import (
    Dataset,
    _read_record,
    diagnostic_map,
    label_subset,
    lead_stats,
    multi_hot,
    superclasses,
)

SCP = """,description,diagnostic,form,rhythm,diagnostic_class,diagnostic_subclass
NORM,normal ECG,1.0,,,NORM,NORM
IMI,inferior MI,1.0,,,MI,IMI
LVH,left ventricular hypertrophy,1.0,,,HYP,LVH
SR,sinus rhythm,,,1.0,,
"""


def test_diagnostic_map_and_superclasses():
    dmap = diagnostic_map(io.StringIO(SCP))
    assert dmap == {"NORM": "NORM", "IMI": "MI", "LVH": "HYP"}
    # Rhythm statements are ignored; any likelihood counts; order follows CLASSES.
    assert superclasses({"LVH": 0.0, "IMI": 100.0, "SR": 0.0}, dmap) == ["MI", "HYP"]
    assert superclasses({"SR": 0.0}, dmap) == []
    assert multi_hot(["MI", "HYP"]).tolist() == [0, 1, 0, 0, 1]


def test_read_record_format16():
    """A hand-built WFDB record: gain 1000/mV, baseline 0, two samples per lead."""
    raw = np.arange(24, dtype="<i2").reshape(2, 12)  # (samples, leads)
    hea = "00001_lr 12 100 2\n" + "".join(
        f"00001_lr.dat 16 1000.0(0)/mV 16 0 0 0 0 L{i}\n" for i in range(12)
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("p/rec/00001_lr.hea", hea)
        zf.writestr("p/rec/00001_lr.dat", raw.tobytes())
    with zipfile.ZipFile(buf) as zf:
        x = _read_record(zf, "p/", "rec/00001_lr")
    assert x.shape == (12, 2)
    np.testing.assert_allclose(x, raw.T / 1000.0)


def test_read_record_rejects_other_formats():
    hea = "r 12 100 2\n" + "r.dat 212 1000.0(0)/mV 12 0 0 0 0 I\n" * 12
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("p/r.hea", hea)
        zf.writestr("p/r.dat", b"\0" * 48)
    with zipfile.ZipFile(buf) as zf, pytest.raises(NotImplementedError):
        _read_record(zf, "p/", "r")


def test_dataset_splits_and_roundtrip(tmp_path, tiny_ds):
    assert len(tiny_ds.split("train")) == 40
    assert len(tiny_ds.split("val")) == 10 and len(tiny_ds.split("test")) == 10
    with pytest.raises(ValueError):
        tiny_ds.split("other")
    tiny_ds.save(tmp_path / "d.npz")
    back = Dataset.load(tmp_path / "d.npz")
    np.testing.assert_array_equal(back.x, tiny_ds.x)
    np.testing.assert_array_equal(back.y, tiny_ds.y)


def test_label_subset_keeps_every_class():
    rng = np.random.default_rng(1)
    y = (rng.random((2000, 5)) < np.array([0.4, 0.2, 0.2, 0.2, 0.05])).astype(np.uint8)
    idx = label_subset(y, 0.01, seed=0)
    assert 20 <= len(idx) <= 60
    assert (y[idx].sum(0) >= 5).all()
    assert len(np.unique(idx)) == len(idx)
    np.testing.assert_array_equal(idx, label_subset(y, 0.01, seed=0))  # deterministic


def test_lead_stats(tiny_ds):
    mean, std = lead_stats(tiny_ds.x)
    assert mean.shape == (12,) and (std > 0).all()
