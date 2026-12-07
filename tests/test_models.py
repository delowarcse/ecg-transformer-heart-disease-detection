import torch

from ecgdx.models import (
    ECGTransformer,
    MaskedAutoencoder,
    ResNet1d,
    TransformerConfig,
    build_model,
    patchify,
    unpatchify,
)

from .conftest import TINY_TF


def test_patchify_roundtrip():
    x = torch.randn(2, 12, 1000)
    p = patchify(x, 25)
    assert p.shape == (2, 40, 12 * 25)
    torch.testing.assert_close(unpatchify(p, 12), x)
    # patch k holds samples k*25..k*25+24 of every lead
    torch.testing.assert_close(p[0, 3, :25], x[0, 0, 75:100])


def test_classifier_shapes():
    x = torch.randn(3, 12, 1000)
    assert ResNet1d(widths=(8, 16), blocks_per_stage=1)(x).shape == (3, 5)
    assert ECGTransformer(TransformerConfig(**TINY_TF))(x).shape == (3, 5)


def test_mae_masks_the_requested_share():
    torch.manual_seed(0)
    mae = MaskedAutoencoder(ECGTransformer(TransformerConfig(**TINY_TF)), mask_ratio=0.6)
    loss, pred, mask = mae(torch.randn(4, 12, 1000))
    assert torch.isfinite(loss)
    assert pred.shape == (4, 40, 300)
    assert (mask.sum(1) == 24).all()  # 60% of 40 patches


def test_mae_loss_decreases_on_a_fixed_batch():
    torch.manual_seed(0)
    mae = MaskedAutoencoder(ECGTransformer(TransformerConfig(**TINY_TF)))
    opt = torch.optim.Adam(mae.parameters(), lr=3e-3)
    x = torch.sin(torch.linspace(0, 60, 1000)).repeat(8, 12, 1)
    first = None
    for _ in range(40):
        loss = mae(x)[0]
        first = first if first is not None else float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.5 * first


def test_build_model_rejects_unknown():
    import pytest

    with pytest.raises(ValueError):
        build_model("lstm")
