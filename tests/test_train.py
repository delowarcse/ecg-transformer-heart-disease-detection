import json

import numpy as np
import torch

from ecgdx.evaluate import report
from ecgdx.explain import integrated_gradients, lead_importance
from ecgdx.train import RunConfig, load_classifier, predict, pretrain, train_classifier

from .conftest import TINY_TF


def _cfg(tmp_path, **kw):
    base = dict(out_dir=str(tmp_path / "runs"), model_args=TINY_TF, batch_size=8, steps=6,
                eval_every=3, warmup_steps=1, lr=3e-3)  # fmt: skip
    base.update(kw)
    return RunConfig(**base)


def test_pretrain_then_finetune(tmp_path, tiny_ds):
    s = pretrain(_cfg(tmp_path, name="mae"), ds=tiny_ds)
    enc = tmp_path / "runs" / "mae" / "encoder.pt"
    assert enc.exists() and len(s["history"]) == 2
    s = train_classifier(_cfg(tmp_path, name="tf-mae-100", init_from=str(enc)), ds=tiny_ds)
    assert 0 <= s["best_val_macro_auroc"] <= 1
    model, norm = load_classifier(tmp_path / "runs" / "tf-mae-100" / "model.pt")
    p = predict(model, tiny_ds, tiny_ds.split("test"), norm)
    assert p.shape == (10, 5) and ((p >= 0) & (p <= 1)).all()


def test_resnet_with_label_fraction(tmp_path, tiny_ds):
    s = train_classifier(
        _cfg(tmp_path, name="resnet-10", model="resnet",
             model_args={"widths": [8, 16], "blocks_per_stage": 1}, label_fraction=0.1),
        ds=tiny_ds,
    )  # fmt: skip
    assert s["n_train_records"] < 40


def test_report_and_explain(tmp_path, tiny_ds, monkeypatch):
    for name in ("tf-scratch-100", "resnet-100"):
        kw = {"model": "resnet", "model_args": {"widths": [8], "blocks_per_stage": 1}}
        train_classifier(_cfg(tmp_path, name=name, **(kw if "resnet" in name else {})), ds=tiny_ds)
    data = tmp_path / "d.npz"
    tiny_ds.save(data)
    md = report(tmp_path / "runs", data, tmp_path / "out" / "results.md", n_boot=20)
    assert "ECG Transformer, from scratch" in md and "1D ResNet" in md
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert set(res) == {"tf-scratch-100", "resnet-100"}
    assert (tmp_path / "out" / "label_efficiency.png").exists()

    model, norm = load_classifier(tmp_path / "runs" / "tf-scratch-100" / "model.pt")
    x = norm(tiny_ds.x[:1])
    attr, err = integrated_gradients(model, x, target=0, steps=128)
    assert attr.shape == (12, 1000) and err < 0.05
    imp = lead_importance(attr.numpy())
    assert abs(sum(imp.values()) - 1) < 1e-3


def test_augment_is_identity_when_disabled():
    from ecgdx.train import augment

    x = torch.randn(2, 12, 100)
    torch.testing.assert_close(augment(x, 0, 0), x)
    assert not np.allclose(augment(x, 0.2, 0.05).numpy(), x.numpy())
