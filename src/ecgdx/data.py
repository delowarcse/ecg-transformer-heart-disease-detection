"""PTB-XL: download, label aggregation, and a compact cached array format.

PTB-XL (Wagner et al., 2020) has 21,799 ten-second 12-lead ECGs from 18,869 patients, annotated
by up to two cardiologists with SCP-ECG statements. The benchmark task used here is the standard
*superdiagnostic* one: five multi-label classes

    NORM normal ECG, MI myocardial infarction, STTC ST/T change, CD conduction disturbance,
    HYP hypertrophy

obtained by mapping every diagnostic SCP statement of a record to its diagnostic class, as in
Strodthoff et al., "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL" (2021).
Records without any diagnostic statement are left out. The dataset's own stratified folds are
used: 1-8 train, 9 validation, 10 test. Folds are patient-disjoint, and folds 9-10 contain only
records validated by a human cardiologist.

The 100 Hz version (1000 samples per lead) is cached as one float16 array of shape (N, 12, 1000).
"""

from __future__ import annotations

import ast
import hashlib
import io
import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

ZIP_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip"
ZIP_NAME = "ptb-xl-1.0.3.zip"
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS = 100
TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD, TEST_FOLD = 9, 10


@dataclass
class Dataset:
    x: np.ndarray  # (N, 12, 1000) float16, millivolts
    y: np.ndarray  # (N, 5) multi-hot uint8
    fold: np.ndarray  # (N,) int
    ecg_id: np.ndarray  # (N,) int
    patient_id: np.ndarray  # (N,) int
    age: np.ndarray  # (N,) float, NaN when unknown
    sex: np.ndarray  # (N,) int, 0 male / 1 female

    def split(self, name: str) -> np.ndarray:
        """Indices of a split: 'train', 'val' or 'test'."""
        if name == "train":
            return np.flatnonzero(np.isin(self.fold, TRAIN_FOLDS))
        if name == "val":
            return np.flatnonzero(self.fold == VAL_FOLD)
        if name == "test":
            return np.flatnonzero(self.fold == TEST_FOLD)
        raise ValueError(name)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files})


# ---------------------------------------------------------------------------- labels


def diagnostic_map(scp_statements_csv: str | io.TextIOBase) -> dict[str, str]:
    """SCP code -> diagnostic superclass, for statements flagged diagnostic."""
    import pandas as pd

    df = pd.read_csv(scp_statements_csv, index_col=0)
    df = df[df["diagnostic"] == 1]
    return {code: cls for code, cls in df["diagnostic_class"].items() if isinstance(cls, str)}


def superclasses(scp_codes: dict[str, float], dmap: dict[str, str]) -> list[str]:
    """Every superclass reached by a record's diagnostic statements (any likelihood)."""
    return sorted({dmap[c] for c in scp_codes if c in dmap}, key=CLASSES.index)


def multi_hot(labels: list[str]) -> np.ndarray:
    v = np.zeros(len(CLASSES), dtype=np.uint8)
    for lab in labels:
        v[CLASSES.index(lab)] = 1
    return v


# ---------------------------------------------------------------------------- build


def download(raw_dir: str | Path, url: str = ZIP_URL) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / ZIP_NAME
    if not path.exists():
        log.info("downloading %s (1.8 GB)", url)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https URL)
        tmp.rename(path)
    return path


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_record(zf: zipfile.ZipFile, prefix: str, stem: str) -> np.ndarray:
    """Read one 100 Hz WFDB record (format 16) from the zip into (12, 1000) float32 millivolts.

    A minimal reader instead of the wfdb package: it avoids extracting 43k files to disk.
    A test checks it against wfdb on a real record when the data is available.
    """
    header = zf.read(f"{prefix}{stem}.hea").decode()
    signal = zf.read(f"{prefix}{stem}.dat")
    lines = [ln for ln in header.splitlines() if ln and not ln.startswith("#")]
    n_sig, n_samp = int(lines[0].split()[1]), int(lines[0].split()[3])
    gains, baselines = [], []
    for ln in lines[1 : 1 + n_sig]:
        gain_field = ln.split()[2]  # e.g. "1000.0(0)/mV"
        g, _, rest = gain_field.partition("(")
        gains.append(float(g))
        baselines.append(int(rest.split(")")[0]) if rest else 0)
    if any(ln.split()[1] != "16" for ln in lines[1 : 1 + n_sig]):
        raise NotImplementedError("only WFDB format 16 is supported (all of PTB-XL uses it)")
    raw = np.frombuffer(signal, dtype="<i2", count=n_sig * n_samp).reshape(n_samp, n_sig)
    mv = (raw.astype(np.float32) - np.array(baselines, np.float32)) / np.array(gains, np.float32)
    return mv.T


def build(zip_path: str | Path, out_path: str | Path) -> Dataset:
    """Parse metadata and signals straight from the zip (no extraction) and cache them."""
    import pandas as pd

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        prefix = next(n for n in names if n.endswith("ptbxl_database.csv"))[
            : -len("ptbxl_database.csv")
        ]
        with zf.open(prefix + "ptbxl_database.csv") as f:
            meta = pd.read_csv(f, index_col="ecg_id")
        with zf.open(prefix + "scp_statements.csv") as f:
            dmap = diagnostic_map(io.TextIOWrapper(f, encoding="utf-8"))

        meta["labels"] = [superclasses(ast.literal_eval(s), dmap) for s in meta["scp_codes"]]
        meta = meta[meta["labels"].map(len) > 0]
        log.info("%d records with at least one diagnostic superclass", len(meta))

        x = np.empty((len(meta), len(LEADS), 10 * FS), dtype=np.float16)
        for i, stem in enumerate(meta["filename_lr"]):
            x[i] = _read_record(zf, prefix, stem)
            if i % 2000 == 0:
                log.info("read %d/%d", i, len(meta))

    ds = Dataset(
        x=x,
        y=np.stack([multi_hot(lab) for lab in meta["labels"]]),
        fold=meta["strat_fold"].to_numpy(int),
        ecg_id=meta.index.to_numpy(int),
        patient_id=meta["patient_id"].to_numpy(int),
        age=meta["age"].to_numpy(float),
        sex=meta["sex"].to_numpy(int),
    )
    ds.save(out_path)
    return ds


# ---------------------------------------------------------------------------- normalisation


def lead_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-lead mean and std over a (N, 12, T) array, computed on training data only."""
    xf = x.astype(np.float32)
    return xf.mean(axis=(0, 2)), xf.std(axis=(0, 2)) + 1e-6


def label_subset(y: np.ndarray, frac: float, seed: int = 0) -> np.ndarray:
    """Indices of a class-stratified fraction of training records (for label-efficiency runs).

    Every class keeps at least a handful of positives, so even the 1% subset can be trained on.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    k = max(1, round(frac * n))
    chosen: set[int] = set()
    for c in range(y.shape[1]):  # guarantee a minimum of positives per class
        pos = np.flatnonzero(y[:, c])
        chosen.update(
            rng.choice(pos, size=min(len(pos), max(5, round(frac * len(pos)))), replace=False)
        )
    rest = np.setdiff1d(np.arange(n), np.fromiter(chosen, int))
    extra = max(0, k - len(chosen))
    chosen.update(rng.choice(rest, size=min(extra, len(rest)), replace=False))
    return np.sort(np.fromiter(chosen, int))
