"""Residual Flow-Matching DiT conditioning bridge and energy-balanced flow loss."""
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConditioningBridge(nn.Module):
    """Fuses DDSP harmonic scaffold features, semantic tokens, and speaker embeddings.

    Predicts a bounded residual velocity / spectrogram delta on top of the physical
    harmonic scaffold so pitch and vowel formants remain anchored.
    """

    def __init__(
        self,
        mel_bins: int = 128,
        content_dim: int = 256,
        speaker_dim: int = 192,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.scaffold_proj = nn.Conv1d(mel_bins, hidden_dim, kernel_size=3, padding=1)
        self.content_proj = nn.Linear(content_dim, hidden_dim)
        self.speaker_proj = nn.Linear(speaker_dim, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.res_blocks = nn.Sequential(
            nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, mel_bins, kernel_size=1),
        )

    def forward(
        self,
        noisy_residual: torch.Tensor,
        scaffold_mel: torch.Tensor,
        content_tokens: torch.Tensor,
        speaker_emb: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predicts flow velocity field v_theta(x_t, t | scaffold, content, speaker).

        Shapes:
            noisy_residual: (B, T, mel_bins)
            scaffold_mel:   (B, T, mel_bins)
            content_tokens: (B, T, content_dim)
            speaker_emb:    (B, speaker_dim)
            t:              (B, 1) in [0, 1]
        """
        scaf_h = self.scaffold_proj(scaffold_mel.transpose(1, 2)).transpose(1, 2)
        res_h = self.scaffold_proj(noisy_residual.transpose(1, 2)).transpose(1, 2)
        cond = (
            scaf_h
            + self.content_proj(content_tokens)
            + self.speaker_proj(speaker_emb).unsqueeze(1)
            + self.time_mlp(t).unsqueeze(1)
        )
        fused = torch.cat([res_h, cond], dim=-1).transpose(1, 2)
        return self.res_blocks(fused).transpose(1, 2)


def compute_energy_balanced_flow_loss(
    pred_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    high_band_weight: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes YingMusic-SVC-inspired energy-balanced rectified flow loss.

    Emphasizes upper-frequency mel bins (top half of spectrum) to prevent
    diffusion over-smoothing on singing consonants and harmonic air.
    """
    n_bins = pred_velocity.shape[-1]
    weights = torch.ones(n_bins, device=pred_velocity.device, dtype=pred_velocity.dtype)
    weights[n_bins // 2:] = high_band_weight

    sq_err = (pred_velocity - target_velocity) ** 2
    weighted = sq_err * weights.view(1, 1, -1)
    loss = weighted.mean()
    high_band_mse = sq_err[..., n_bins // 2:].mean().detach()
    return loss, high_band_mse
