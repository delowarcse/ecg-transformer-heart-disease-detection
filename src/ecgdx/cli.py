"""Command line: prepare -> pretrain -> train -> report, plus explain."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

DATA = "data/processed/ptbxl100.npz"


def _cmd_prepare(a) -> None:
    from .data import build, download

    zip_path = download(a.raw_dir)
    ds = build(zip_path, a.out)
    print(json.dumps({s: int(len(ds.split(s))) for s in ("train", "val", "test")}))


def _cmd_pretrain(a) -> None:
    from .train import RunConfig, pretrain

    cfg = RunConfig.from_yaml(a.config, name=a.name, steps=a.steps)
    s = pretrain(cfg)
    print(json.dumps({k: s[k] for k in ("best_val_loss", "params", "seconds")}))


def _cmd_train(a) -> None:
    from .train import RunConfig, train_classifier

    cfg = RunConfig.from_yaml(
        a.config,
        name=a.name,
        label_fraction=a.label_fraction,
        steps=a.steps,
        init_from=a.init_from,
        eval_every=a.eval_every,
    )
    s = train_classifier(cfg)
    print(json.dumps({k: s[k] for k in ("best_val_macro_auroc", "best_step", "params", "seconds")}))


def _cmd_report(a) -> None:
    from .evaluate import report

    print(report(a.runs_dir, a.data, a.out, n_boot=a.n_boot))


def _cmd_explain(a) -> None:
    import numpy as np
    import torch

    from .data import CLASSES, Dataset
    from .explain import integrated_gradients, lead_importance, plot_explanation
    from .train import load_classifier

    ds = Dataset.load(a.data)
    model, norm = load_classifier(Path(a.run) / "model.pt")
    i = int(np.flatnonzero(ds.ecg_id == a.ecg_id)[0])
    x = norm(ds.x[i : i + 1])
    with torch.no_grad():
        probs = torch.sigmoid(model(x))[0].numpy()
    target = CLASSES.index(a.target) if a.target else int(probs.argmax())
    attr, err = integrated_gradients(model, x, target)
    truth = [c for c, v in zip(CLASSES, ds.y[i], strict=True) if v]
    plot_explanation(
        ds.x[i].astype(np.float32),
        attr.numpy(),
        probs,
        target,
        f"PTB-XL ECG {a.ecg_id} (cardiologist labels: {', '.join(truth)})",
        a.out,
    )
    print(json.dumps({"out": a.out, "completeness_error": err,
                      "lead_importance": lead_importance(attr.numpy())}, indent=2))  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ecgdx", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="download PTB-XL and cache the 100 Hz signals")
    s.add_argument("--raw-dir", default="data/raw")
    s.add_argument("--out", default=DATA)
    s.set_defaults(fn=_cmd_prepare)

    s = sub.add_parser("pretrain", help="masked-autoencoder pre-training (no labels)")
    s.add_argument("--config", default="configs/pretrain-mae.yaml")
    s.add_argument("--name")
    s.add_argument("--steps", type=int)
    s.set_defaults(fn=_cmd_pretrain)

    s = sub.add_parser("train", help="supervised training / fine-tuning")
    s.add_argument("--config", required=True)
    s.add_argument("--name")
    s.add_argument("--label-fraction", type=float)
    s.add_argument("--steps", type=int)
    s.add_argument("--init-from", help="MAE encoder checkpoint")
    s.add_argument("--eval-every", type=int)
    s.set_defaults(fn=_cmd_train)

    s = sub.add_parser("report", help="score all runs on the test fold")
    s.add_argument("--runs-dir", default="runs")
    s.add_argument("--data", default=DATA)
    s.add_argument("--out", default="results/results.md")
    s.add_argument("--n-boot", type=int, default=1000)
    s.set_defaults(fn=_cmd_report)

    s = sub.add_parser("explain", help="integrated-gradients plot for one ECG")
    s.add_argument("--run", required=True)
    s.add_argument("--ecg-id", type=int, required=True)
    s.add_argument("--target", choices=["NORM", "MI", "STTC", "CD", "HYP"])
    s.add_argument("--data", default=DATA)
    s.add_argument("--out", default="results/explanation.png")
    s.set_defaults(fn=_cmd_explain)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if a.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    a.fn(a)


if __name__ == "__main__":
    main()
