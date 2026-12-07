"""Integrated-gradients explanations: which leads and moments drove a prediction.

Integrated gradients (Sundararajan et al., 2017) attributes a class logit to every input sample
by integrating gradients along a straight path from a baseline (a flat zero signal, i.e. the
per-lead mean after normalisation) to the actual ECG. Attributions sum to the difference
between the logit at the input and at the baseline, which the code checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, FS, LEADS


def integrated_gradients(
    model, x: torch.Tensor, target: int, steps: int = 64
) -> tuple[torch.Tensor, float]:
    """x: (1, leads, T) normalised input. Returns attributions (leads, T) and completeness error."""
    model.eval()
    baseline = torch.zeros_like(x)
    alphas = torch.linspace(0, 1, steps + 1)[1:].view(-1, 1, 1)
    path = (baseline + alphas * (x - baseline)).requires_grad_(True)
    logits = model(path)[:, target]
    grads = torch.autograd.grad(logits.sum(), path)[0]
    attr = (x - baseline) * grads.mean(0, keepdim=True)
    with torch.no_grad():
        gap = float(model(x)[0, target] - model(baseline)[0, target])
    completeness_error = abs(float(attr.sum()) - gap) / (abs(gap) + 1e-9)
    return attr[0].detach(), completeness_error


def plot_explanation(
    signal_mv: np.ndarray,
    attr: np.ndarray,
    probs: np.ndarray,
    target: int,
    title: str,
    path: str | Path,
) -> None:
    """12-lead plot with positive attribution shaded behind the trace."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(signal_mv.shape[1]) / FS
    pos = np.clip(attr, 0, None)
    scale = np.percentile(pos, 99.5) + 1e-9
    fig, axes = plt.subplots(6, 2, figsize=(12, 9), dpi=130, sharex=True)
    for i, ax in enumerate(axes.T.ravel()):
        ax.imshow(
            np.clip(pos[i] / scale, 0, 1)[None, :],
            aspect="auto",
            cmap="Reds",
            extent=(t[0], t[-1], signal_mv[i].min() - 0.2, signal_mv[i].max() + 0.2),
            alpha=0.6,
            vmin=0,
            vmax=1,
        )
        ax.plot(t, signal_mv[i], color="black", lw=0.7)
        ax.set_ylabel(LEADS[i], rotation=0, labelpad=14)
        ax.set_yticks([])
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    pr = ", ".join(f"{c} {p:.2f}" for c, p in zip(CLASSES, probs, strict=True))
    fig.suptitle(f"{title}\nExplained class: {CLASSES[target]}   |   predicted: {pr}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def lead_importance(attr: np.ndarray) -> dict[str, float]:
    """Share of total positive attribution per lead."""
    pos = np.clip(attr, 0, None).sum(axis=1)
    pos = pos / (pos.sum() + 1e-12)
    return dict(zip(LEADS, pos.round(4).tolist(), strict=True))
