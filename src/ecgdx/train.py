"""Training: self-supervised MAE pre-training and supervised multi-label classification.

Both loops are step-based (not epoch-based) so that runs with 1%, 10% and 100% of the labels
get a comparable optimisation budget. Model selection uses validation macro AUROC only; the
test fold is never touched during training.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import Dataset, label_subset, lead_stats
from .metrics import macro_auroc
from .models import ECGTransformer, MaskedAutoencoder, TransformerConfig, build_model, n_params

log = logging.getLogger(__name__)


@dataclass
class RunConfig:
    name: str = "run"
    model: str = "transformer"  # transformer | resnet
    model_args: dict = field(default_factory=dict)
    data: str = "data/processed/ptbxl100.npz"
    out_dir: str = "runs"
    label_fraction: float = 1.0
    init_from: str | None = None  # MAE checkpoint to initialise the encoder
    steps: int = 3000
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_steps: int = 200
    eval_every: int = 100
    patience: int = 8  # evaluations without improvement before stopping
    # augmentation (in normalised units)
    aug_scale: float = 0.2
    aug_noise: float = 0.05
    mask_ratio: float = 0.6  # MAE only
    seed: int = 0
    threads: int | None = None

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> RunConfig:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


# ---------------------------------------------------------------------------- helpers


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    return f


def augment(x: torch.Tensor, scale: float, noise: float) -> torch.Tensor:
    """Random per-lead amplitude scaling and additive Gaussian noise."""
    if scale:
        x = x * (1 + scale * (2 * torch.rand(x.shape[0], x.shape[1], 1) - 1))
    if noise:
        x = x + noise * torch.randn_like(x)
    return x


class Normalizer:
    """Per-lead standardisation with statistics from the training folds."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1)
        self.std = torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1)

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        return (torch.from_numpy(x.astype(np.float32)) - self.mean) / self.std


def batches(idx: np.ndarray, batch_size: int, rng: np.random.Generator):
    """Infinite stream of shuffled index batches."""
    while True:
        perm = rng.permutation(idx)
        for s in range(0, len(perm) - batch_size + 1, batch_size):
            yield perm[s : s + batch_size]


@torch.no_grad()
def predict(model, ds: Dataset, idx: np.ndarray, norm: Normalizer, bs: int = 256) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(norm(ds.x[idx[s : s + bs]]))) for s in range(0, len(idx), bs)]
    return torch.cat(out).numpy()


def _setup(
    cfg: RunConfig, ds: Dataset | None = None
) -> tuple[Dataset, Normalizer, np.random.Generator, Path]:
    """Seed, load data (unless injected, as in tests), fit the normaliser on training folds."""
    torch.manual_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    ds = ds if ds is not None else Dataset.load(cfg.data)
    mean, std = lead_stats(ds.x[ds.split("train")])
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    return ds, Normalizer(mean, std), np.random.default_rng(cfg.seed), out


# ---------------------------------------------------------------------------- pre-training


def pretrain(cfg: RunConfig, ds: Dataset | None = None) -> dict:
    """Masked-autoencoder pre-training on the training folds, ignoring their labels."""
    ds, norm, rng, out = _setup(cfg, ds)

    tcfg = TransformerConfig(**cfg.model_args)
    mae = MaskedAutoencoder(ECGTransformer(tcfg), mask_ratio=cfg.mask_ratio)
    opt = torch.optim.AdamW(mae.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.warmup_steps, cfg.steps))
    train_idx, val_idx = ds.split("train"), ds.split("val")
    val_x = norm(ds.x[val_idx[:512]])

    history, t0, best = [], time.time(), float("inf")
    stream = batches(train_idx, cfg.batch_size, rng)
    mae.train()
    run, last_eval = 0.0, 0
    for step in range(1, cfg.steps + 1):
        x = augment(norm(ds.x[next(stream)]), cfg.aug_scale, cfg.aug_noise)
        loss, _, _ = mae(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mae.parameters(), 1.0)
        opt.step()
        sched.step()
        run += float(loss.detach())
        if step % cfg.eval_every == 0 or step == cfg.steps:
            mae.eval()
            with torch.no_grad():
                torch.manual_seed(1234)  # same masks every evaluation
                vloss = float(mae(val_x)[0])
            mae.train()
            row = {"step": step, "train_loss": run / (step - last_eval), "val_loss": vloss,
                   "elapsed_s": round(time.time() - t0, 1)}  # fmt: skip
            history.append(row)
            log.info("%s step %d | train %.4f | val %.4f", cfg.name, step, row["train_loss"], vloss)
            run, last_eval = 0.0, step
            if vloss < best:
                best = vloss
                torch.save(
                    {"encoder": mae.encoder.state_dict(), "config": asdict(tcfg)},
                    out / "encoder.pt",
                )

    summary = {"config": asdict(cfg), "best_val_loss": best, "history": history,
               "params": n_params(mae), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------- supervised


def build_classifier(cfg: RunConfig):
    if cfg.init_from:
        ckpt = torch.load(cfg.init_from, map_location="cpu", weights_only=True)
        model = ECGTransformer(TransformerConfig(**ckpt["config"]))
        missing, unexpected = model.load_state_dict(ckpt["encoder"], strict=False)
        # Only the fresh classification head may be missing.
        assert all(k.startswith("head.") for k in missing) and not unexpected, (missing, unexpected)
        return model
    return build_model(cfg.model, **cfg.model_args)


def train_classifier(cfg: RunConfig, ds: Dataset | None = None) -> dict:
    ds, norm, rng, out = _setup(cfg, ds)

    train_idx = ds.split("train")
    if cfg.label_fraction < 1.0:
        train_idx = train_idx[label_subset(ds.y[train_idx], cfg.label_fraction, seed=cfg.seed)]
    val_idx = ds.split("val")
    bs = min(cfg.batch_size, len(train_idx))

    model = build_classifier(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.warmup_steps, cfg.steps))
    y_all = torch.as_tensor(ds.y, dtype=torch.float32)

    history, best, best_step, bad, t0 = [], -1.0, 0, 0, time.time()
    stream = batches(train_idx, bs, rng)
    model.train()
    run, last_eval = 0.0, 0
    log.info("%s: %d training records, %d params", cfg.name, len(train_idx), n_params(model))
    for step in range(1, cfg.steps + 1):
        b = next(stream)
        x = augment(norm(ds.x[b]), cfg.aug_scale, cfg.aug_noise)
        loss = F.binary_cross_entropy_with_logits(model(x), y_all[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run += float(loss.detach())
        if step % cfg.eval_every == 0 or step == cfg.steps:
            auc = macro_auroc(ds.y[val_idx], predict(model, ds, val_idx, norm))
            model.train()
            row = {"step": step, "train_loss": run / (step - last_eval), "val_macro_auroc": auc,
                   "elapsed_s": round(time.time() - t0, 1)}  # fmt: skip
            history.append(row)
            run, last_eval = 0.0, step
            improved = auc > best
            log.info("%s step %d | loss %.4f | val AUROC %.4f%s", cfg.name, step,
                     row["train_loss"], auc, " *" if improved else "")  # fmt: skip
            if improved:
                best, best_step, bad = auc, step, 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "kind": "transformer" if cfg.init_from else cfg.model,
                        "model_args": (
                            torch.load(cfg.init_from, weights_only=True)["config"]
                            if cfg.init_from
                            else cfg.model_args
                        ),
                        "norm_mean": norm.mean.flatten().numpy(),
                        "norm_std": norm.std.flatten().numpy(),
                    },
                    out / "model.pt",
                )
            else:
                bad += 1
                if bad >= cfg.patience:
                    log.info("%s: early stop at step %d (best %d)", cfg.name, step, best_step)
                    break

    summary = {"config": asdict(cfg), "n_train_records": int(len(train_idx)),
               "best_val_macro_auroc": best, "best_step": best_step, "history": history,
               "params": n_params(model), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_classifier(path: str | Path):
    """Load a trained classifier and its normaliser from model.pt."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["kind"], **ckpt["model_args"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, Normalizer(ckpt["norm_mean"], ckpt["norm_std"])
