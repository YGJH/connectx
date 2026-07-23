import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class PolicyValueNet(nn.Module):
    """Conv stem + Transformer encoder with policy and value heads.

    Fully-convolutional stem supports any H x W; the learnable positional
    embedding is stored at max size and sliced to the input board. The policy
    head emits `max_cols` logits, sliced to the input's actual width W.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        c1, c2 = cfg.conv_channels
        d = cfg.d_model

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(inplace=True),
            nn.Conv2d(c2, d, 3, padding=1), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, d, cfg.max_rows, cfg.max_cols))
        nn.init.normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.n_heads, dim_feedforward=4 * d,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )

        self.policy_head = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, cfg.max_cols)
        )
        self.value_head = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, 1)
        )

    def forward(self, x: torch.Tensor):
        # x: [B, 3, H, W]
        b, _, h, w = x.shape
        feat = self.stem(x)                           # [B, d, H, W]
        feat = feat + self.pos_embed[:, :, :h, :w]     # add positional embedding
        tokens = feat.flatten(2).transpose(1, 2)       # [B, H*W, d]
        enc = self.encoder(tokens)                     # [B, H*W, d]
        pooled = enc.mean(dim=1)                        # [B, d]

        policy_logits = self.policy_head(pooled)       # [B, max_cols]
        policy_logits = policy_logits[:, :w]           # [B, W]
        value = torch.tanh(self.value_head(pooled)).squeeze(-1)  # [B]
        return policy_logits, value
