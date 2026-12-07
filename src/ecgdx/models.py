"""Models: a 1D ResNet baseline, an ECG Transformer, and a masked autoencoder for pre-training.

ECG Transformer
    The 10 s, 12-lead signal is cut into non-overlapping time patches (default 0.25 s = 25
    samples at 100 Hz). Each patch spans all 12 leads and is linearly embedded into one token,
    so a record becomes 40 tokens. A [CLS] token and learned positional embeddings are added,
    followed by a pre-norm Transformer encoder. The classifier reads the [CLS] token concatenated
    with the mean of the patch tokens.

Masked autoencoder (MAE, He et al. 2022, adapted to 1D)
    A random 60% of patches is dropped. The encoder sees only the visible patches; a small
    decoder receives the encoded tokens plus mask tokens at the dropped positions and
    reconstructs the raw signal of the dropped patches. The loss is mean squared error on the
    masked patches, each normalised to zero mean and unit variance so that the model learns
    waveform shape rather than amplitude. After pre-training the decoder is thrown away and the
    encoder initialises the classifier. No labels are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

# ---------------------------------------------------------------------------- ResNet baseline


class ResBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, kernel: int = 7):
        super().__init__()
        pad = kernel // 2
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(c_out),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and c_in == c_out
            else nn.Sequential(
                nn.AvgPool1d(stride, ceil_mode=True) if stride > 1 else nn.Identity(),
                nn.Conv1d(c_in, c_out, 1, bias=False),
                nn.BatchNorm1d(c_out),
            )
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class ResNet1d(nn.Module):
    """Compact 1D ResNet, the standard strong baseline on PTB-XL."""

    def __init__(
        self,
        n_leads: int = 12,
        n_classes: int = 5,
        widths: tuple[int, ...] = (64, 128, 128, 256),
        blocks_per_stage: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
        )
        layers, c = [], widths[0]
        for i, w in enumerate(widths):
            for b in range(blocks_per_stage):
                layers.append(ResBlock1d(c, w, stride=2 if b == 0 and i > 0 else 1))
                c = w
        self.stages = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * c, n_classes))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# ---------------------------------------------------------------------------- Transformer


@dataclass
class TransformerConfig:
    n_leads: int = 12
    seq_len: int = 1000
    patch_len: int = 25
    d_model: int = 128
    depth: int = 6
    heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    n_classes: int = 5

    @property
    def n_patches(self) -> int:
        return self.seq_len // self.patch_len


def patchify(x: torch.Tensor, patch_len: int) -> torch.Tensor:
    """(B, leads, T) -> (B, T // patch_len, leads * patch_len)."""
    b, c, t = x.shape
    n = t // patch_len
    return x[..., : n * patch_len].reshape(b, c, n, patch_len).permute(0, 2, 1, 3).reshape(b, n, -1)


def unpatchify(p: torch.Tensor, n_leads: int) -> torch.Tensor:
    """Inverse of patchify: (B, N, leads * patch_len) -> (B, leads, N * patch_len)."""
    b, n, d = p.shape
    pl = d // n_leads
    return p.reshape(b, n, n_leads, pl).permute(0, 2, 1, 3).reshape(b, n_leads, n * pl)


def _encoder(cfg: TransformerConfig, depth: int, width: int, heads: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=width,
        nhead=heads,
        dim_feedforward=int(width * cfg.mlp_ratio),
        dropout=cfg.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class ECGTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TransformerConfig()
        self.embed = nn.Linear(cfg.n_leads * cfg.patch_len, cfg.d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.pos = nn.Parameter(torch.zeros(1, cfg.n_patches + 1, cfg.d_model))
        self.encoder = _encoder(cfg, cfg.depth, cfg.d_model, cfg.heads)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(2 * cfg.d_model, cfg.n_classes)
        )
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def encode(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Encode a batch; `keep` (B, n_keep) selects visible patch positions (for MAE).

        Returns (B, 1 + n_tokens, d) with the [CLS] token first.
        """
        tok = self.embed(patchify(x, self.cfg.patch_len)) + self.pos[:, 1:]
        if keep is not None:
            tok = torch.gather(tok, 1, keep.unsqueeze(-1).expand(-1, -1, tok.shape[-1]))
        cls = (self.cls + self.pos[:, :1]).expand(tok.shape[0], -1, -1)
        return self.norm(self.encoder(torch.cat([cls, tok], dim=1)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class MaskedAutoencoder(nn.Module):
    """Self-supervised pre-training wrapper around an ECGTransformer encoder."""

    def __init__(
        self,
        encoder: ECGTransformer,
        mask_ratio: float = 0.6,
        dec_dim: int = 96,
        dec_depth: int = 2,
        dec_heads: int = 4,
    ):
        super().__init__()
        self.encoder = encoder
        cfg = encoder.cfg
        self.mask_ratio = mask_ratio
        self.to_dec = nn.Linear(cfg.d_model, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos = nn.Parameter(torch.zeros(1, cfg.n_patches + 1, dec_dim))
        self.decoder = _encoder(cfg, dec_depth, dec_dim, dec_heads)
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.out = nn.Linear(dec_dim, cfg.n_leads * cfg.patch_len)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.dec_pos, std=0.02)

    def random_masking(self, b: int, n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample random permutation: (keep indices, restore indices)."""
        n_keep = max(1, int(round(n * (1 - self.mask_ratio))))
        noise = torch.rand(b, n, device=device)
        shuffle = noise.argsort(dim=1)
        restore = shuffle.argsort(dim=1)
        return shuffle[:, :n_keep], restore

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (loss, reconstruction of all patches, mask with 1 = masked)."""
        cfg = self.encoder.cfg
        b, n = x.shape[0], cfg.n_patches
        keep, restore = self.random_masking(b, n, x.device)
        h = self.to_dec(self.encoder.encode(x, keep))  # (B, 1 + n_keep, dec)
        n_keep = keep.shape[1]
        mask_tok = self.mask_token.expand(b, n - n_keep, -1)
        seq = torch.cat([h[:, 1:], mask_tok], dim=1)  # shuffled order
        seq = torch.gather(seq, 1, restore.unsqueeze(-1).expand(-1, -1, seq.shape[-1]))
        seq = torch.cat([h[:, :1], seq], dim=1) + self.dec_pos
        pred = self.out(self.dec_norm(self.decoder(seq)))[:, 1:]  # (B, n, leads * patch)

        target = patchify(x, cfg.patch_len)
        mu, sd = target.mean(-1, keepdim=True), target.std(-1, keepdim=True)
        target = (target - mu) / (sd + 1e-6)
        mask = torch.ones(b, n, device=x.device)
        mask.scatter_(1, keep, 0.0)
        per_patch = ((pred - target) ** 2).mean(-1)
        loss = (per_patch * mask).sum() / mask.sum()
        return loss, pred, mask


def build_model(kind: str, **kwargs) -> nn.Module:
    if kind == "resnet":
        return ResNet1d(**kwargs)
    if kind == "transformer":
        return ECGTransformer(TransformerConfig(**kwargs))
    raise ValueError(f"unknown model {kind!r}")


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
