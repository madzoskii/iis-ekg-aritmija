"""PyTorch 1D-CNN and Dual-Branch 1D-CNN + RR-Context Fusion architectures."""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, pool: int = 2, dropout: float = 0.15):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MorphEncoder1D(nn.Module):
    """3-stage 1D-CNN encoder extracting global avg+max pooled morphological features (256-d)."""

    def __init__(self, dropout: float = 0.15):
        super().__init__()
        self.stage1 = ConvBlock1D(1, 32, kernel_size=7, pool=2, dropout=dropout)
        self.stage2 = ConvBlock1D(32, 64, kernel_size=5, pool=2, dropout=dropout)
        self.stage3 = ConvBlock1D(64, 128, kernel_size=3, pool=2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, L)
        h = self.stage1(x)
        h = self.stage2(h)
        h = self.stage3(h)
        avg_p = h.mean(dim=-1)
        max_p = h.amax(dim=-1)
        return torch.cat([avg_p, max_p], dim=-1)  # (B, 256)


class ECG1DCNN(nn.Module):
    """Morphology-only 1D-CNN classifier for single-beat ECG segments."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.encoder = MorphEncoder1D(dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(256, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(96, num_classes),
        )

    def forward(self, beat: torch.Tensor, rr: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.encoder(beat)
        return self.head(feat)


class ECGDualBranchCNN(nn.Module):
    """Dual-branch 1D-CNN + RR-Interval Context Fusion classifier."""

    def __init__(self, rr_dim: int = 10, num_classes: int = 4):
        super().__init__()
        self.encoder = MorphEncoder1D(dropout=0.15)
        self.rr_branch = nn.Sequential(
            nn.Linear(rr_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(32, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(256 + 32, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, beat: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        m_feat = self.encoder(beat)
        r_feat = self.rr_branch(rr)
        fused = torch.cat([m_feat, r_feat], dim=-1)
        return self.fusion_head(fused)
