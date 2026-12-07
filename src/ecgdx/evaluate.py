"""Score trained runs on the test fold and write the comparison report.

Run directories are named `<system>-<label percent>`, e.g. `resnet-100`, `tf-scratch-10`,
`tf-mae-1`. Each run's validation and test probabilities are cached in `preds.npz`, so the
report can be regenerated without running a model again.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .data import CLASSES, Dataset
from .metrics import (
    bootstrap_auroc,
    expected_calibration_error,
    f1_at,
    macro_auroc,
    paired_bootstrap_auroc,
    per_class_auprc,
    per_class_auroc,
    tune_thresholds,
)
from .train import load_classifier, predict

log = logging.getLogger(__name__)

SYSTEMS = {
    "resnet": "1D ResNet (supervised)",
    "tf-scratch": "ECG Transformer, from scratch",
    "tf-mae": "ECG Transformer, MAE pre-trained",
}


def predictions(run_dir: Path, ds: Dataset) -> dict[str, np.ndarray]:
    cache = run_dir / "preds.npz"
    if cache.exists():
        with np.load(cache) as z:
            return dict(z)
    model, norm = load_classifier(run_dir / "model.pt")
    out = {s: predict(model, ds, ds.split(s), norm) for s in ("val", "test")}
    np.savez(cache, **out)
    return out


def score_run(run_dir: Path, ds: Dataset, n_boot: int = 1000) -> dict:
    p = predictions(run_dir, ds)
    yv, yt = ds.y[ds.split("val")], ds.y[ds.split("test")]
    thr = tune_thresholds(yv, p["val"])
    per, macro = bootstrap_auroc(yt, p["test"], n_boot=n_boot)
    summary = json.loads((run_dir / "summary.json").read_text())
    return {
        "macro_auroc": macro_auroc(yt, p["test"]),
        "macro_auroc_ci": [float(x) for x in np.percentile(macro, [2.5, 97.5])],
        "auroc": dict(zip(CLASSES, per_class_auroc(yt, p["test"]).tolist(), strict=True)),
        "auroc_ci": {
            c: [float(x) for x in np.nanpercentile(per[:, i], [2.5, 97.5])]
            for i, c in enumerate(CLASSES)
        },
        "auprc": dict(zip(CLASSES, per_class_auprc(yt, p["test"]).tolist(), strict=True)),
        "f1": dict(zip(CLASSES, f1_at(yt, p["test"], thr).tolist(), strict=True)),
        "thresholds": dict(zip(CLASSES, thr.tolist(), strict=True)),
        "ece": expected_calibration_error(yt, p["test"]),
        "params": summary["params"],
        "n_train_records": summary["n_train_records"],
        "train_seconds": summary["seconds"],
        "best_step": summary["best_step"],
    }


def _ci(v: float, ci: list[float]) -> str:
    return f"{v:.3f} ({ci[0]:.3f}-{ci[1]:.3f})"


def report(runs_dir: str | Path, data: str | Path, out: str | Path, n_boot: int = 1000) -> str:
    runs_dir, ds = Path(runs_dir), Dataset.load(data)
    yt = ds.y[ds.split("test")]
    results, probs = {}, {}
    for d in sorted(p for p in runs_dir.iterdir() if (p / "model.pt").exists()):
        results[d.name] = score_run(d, ds, n_boot)
        probs[d.name] = predictions(d, ds)["test"]
        log.info("%s: macro AUROC %.4f", d.name, results[d.name]["macro_auroc"])

    lines = [
        f"Test fold: {len(yt)} ECGs (PTB-XL fold 10, patients disjoint from training). "
        "95% bootstrap CIs over test records.",
        "",
        "### All labels (17,084 training ECGs)",
        "",
        "| Model | Params | Macro AUROC | "
        + " | ".join(CLASSES)
        + " | Macro AUPRC | Macro F1 | ECE |",
        "|---" * (len(CLASSES) + 6) + "|",
    ]
    for sys_key, label in SYSTEMS.items():
        r = results.get(f"{sys_key}-100")
        if not r:
            continue
        lines.append(
            f"| {label} | {r['params'] / 1e6:.1f}M "
            f"| {_ci(r['macro_auroc'], r['macro_auroc_ci'])} | "
            + " | ".join(f"{r['auroc'][c]:.3f}" for c in CLASSES)
            + f" | {np.mean(list(r['auprc'].values())):.3f} | {np.mean(list(r['f1'].values())):.3f}"
            f" | {r['ece']:.3f} |"
        )

    fracs = sorted({int(k.rsplit("-", 1)[1]) for k in results}, reverse=False)
    lines += [
        "",
        "### Label efficiency: macro AUROC vs. share of training labels",
        "",
        "| Labels | Training ECGs | "
        + " | ".join(SYSTEMS.values())
        + " | MAE gain over scratch (p) |",
        "|---" * (len(SYSTEMS) + 3) + "|",
    ]
    for f in fracs:
        cells, n_train = [], ""
        for sys_key in SYSTEMS:
            r = results.get(f"{sys_key}-{f}")
            cells.append(_ci(r["macro_auroc"], r["macro_auroc_ci"]) if r else "-")
            n_train = n_train or (f"{r['n_train_records']:,}" if r else "")
        gain = ""
        a, b = f"tf-mae-{f}", f"tf-scratch-{f}"
        if a in probs and b in probs:
            d, p, (lo, hi) = paired_bootstrap_auroc(yt, probs[a], probs[b], n_boot=n_boot)
            results[a]["gain_vs_scratch"] = {"delta": d, "p": p, "ci": [lo, hi]}
            gain = f"{d:+.3f} ({lo:+.3f} to {hi:+.3f}), p={p:.3f}"
        lines.append(f"| {f}% | {n_train} | " + " | ".join(cells) + f" | {gain} |")

    md = "\n".join(lines) + "\n"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_label_efficiency(results, out.parent / "label_efficiency.png")
    return md


def _plot_label_efficiency(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for (sys_key, label), color in zip(
        SYSTEMS.items(), ["#7f7f7f", "#1f77b4", "#d62728"], strict=True
    ):
        pts = sorted(
            (int(k.rsplit("-", 1)[1]), v)
            for k, v in results.items()
            if k.rsplit("-", 1)[0] == sys_key
        )
        if not pts:
            continue
        x = [f for f, _ in pts]
        y = [v["macro_auroc"] for _, v in pts]
        lo = [v["macro_auroc_ci"][0] for _, v in pts]
        hi = [v["macro_auroc_ci"][1] for _, v in pts]
        ax.plot(x, y, "o-", color=color, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100], ["1%", "10%", "100%"])
    ax.set_xlabel("Share of labelled training ECGs")
    ax.set_ylabel("Test macro AUROC")
    ax.set_title("PTB-XL superdiagnostic: label efficiency")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
