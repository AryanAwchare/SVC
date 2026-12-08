"""DDSP / additive harmonic scaffold synthesis for formant-locked SVC."""
from typing import Optional
import numpy as np


def estimate_spectral_envelope(
    audio: np.ndarray,
    sr: int = 44100,
    hop_length: int = 512,
    n_fft: int = 2048,
    cepstral_order: int = 32,
) -> np.ndarray:
    """Extracts a smooth vocal-tract spectral envelope via real-cepstrum liftering.

    Returns array of shape (n_frames, n_fft // 2 + 1) representing linear spectral magnitudes.
    """
    from scipy.signal import stft

    mono = np.asarray(audio, dtype=np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if mono.size < 64:
        return np.ones((1, n_fft // 2 + 1), dtype=np.float32)

    nperseg = min(n_fft, mono.size)
    noverlap = max(0, nperseg - hop_length)
    _, _, Zxx = stft(mono, fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=n_fft)
    mag = np.abs(Zxx) + 1e-7
    log_mag = np.log(mag)

    # Symmetric cepstrum liftering preserves coarse formant envelope while removing F0 fine structure
    full_log = np.concatenate([log_mag, log_mag[-2:0:-1, :]], axis=0)
    cep = np.fft.irfft(full_log, n=n_fft, axis=0)
    lifter = np.zeros_like(cep)
    order = min(cepstral_order, n_fft // 2)
    lifter[0, :] = 1.0
    lifter[1:order, :] = 2.0
    smooth_log = np.real(np.fft.rfft(cep * lifter, n=n_fft, axis=0))
    env = np.exp(np.clip(smooth_log, -12.0, 8.0))
    return env.T.astype(np.float32)


def synthesize_harmonic_scaffold(
    f0_hz: np.ndarray,
    spectral_env: np.ndarray,
    sr: int = 44100,
    hop_length: int = 512,
    num_harmonics: int = 48,
    voiced_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Synthesizes a phase-coherent, band-limited additive harmonic scaffold at 44.1 kHz.

    Args:
        f0_hz: Frame-level fundamental frequency in Hz of shape (T,).
        spectral_env: Target speaker formant envelope of shape (T, n_fft//2 + 1) or (1, F).
        sr: Target sample rate (44100 Hz).
        hop_length: Frame hop in samples.
        num_harmonics: Number of harmonic partials to sum.
        voiced_mask: Optional boolean/float mask of shape (T,).

    Returns:
        Mono float32 waveform of shape (T * hop_length,).
    """
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    n_frames = len(f0)
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32)

    env = np.asarray(spectral_env, dtype=np.float64)
    if env.ndim == 1:
        env = env[None, :]
    if env.shape[0] == 1 and n_frames > 1:
        env = np.repeat(env, n_frames, axis=0)
    elif env.shape[0] != n_frames:
        # Linearly resample envelope frames along time axis
        src_t = np.linspace(0.0, 1.0, env.shape[0])
        dst_t = np.linspace(0.0, 1.0, n_frames)
        env = np.column_stack([np.interp(dst_t, src_t, env[:, b]) for b in range(env.shape[1])])

    n_bins = env.shape[1]
    n_samples = n_frames * hop_length
    nyquist = sr * 0.5

    if voiced_mask is None:
        v_mask = (f0 > 30.0).astype(np.float64)
    else:
        v_mask = np.asarray(voiced_mask, dtype=np.float64).reshape(-1)[:n_frames]

    # Interpolate F0 and voiced mask smoothly to sample rate
    frame_centers = (np.arange(n_frames) + 0.5) * hop_length
    sample_idx = np.arange(n_samples, dtype=np.float64)
    f0_samp = np.interp(sample_idx, frame_centers, f0)
    v_samp = np.interp(sample_idx, frame_centers, v_mask)

    # Accumulate fundamental phase once; k-th harmonic phase is k * phi(t)
    phi = np.cumsum(2.0 * np.pi * f0_samp / sr)

    harmonics = np.arange(1, num_harmonics + 1, dtype=np.float64)
    # Frequency matrix (T, K) to sample spectral envelope at each harmonic partial
    harm_freqs = f0[:, None] * harmonics[None, :]
    bin_coords = np.clip((harm_freqs / nyquist) * (n_bins - 1), 0.0, n_bins - 1.0001)
    b0 = np.floor(bin_coords).astype(np.int64)
    frac = bin_coords - b0
    frame_rows = np.arange(n_frames)[:, None]
    amps_frame = env[frame_rows, b0] * (1.0 - frac) + env[frame_rows, b0 + 1] * frac
    # Anti-alias: zero partials at or above 0.95 * Nyquist, and apply natural 1/k rolloff
    amps_frame *= (harm_freqs < 0.95 * nyquist)
    amps_frame /= (harmonics[None, :] ** 0.75)

    out = np.zeros(n_samples, dtype=np.float64)
    for k_idx, k in enumerate(harmonics):
        amp_samp = np.interp(sample_idx, frame_centers, amps_frame[:, k_idx])
        out += amp_samp * np.sin(k * phi)

    out *= v_samp
    peak = np.max(np.abs(out))
    if peak > 0:
        out = out / peak * 0.85
    return out.astype(np.float32)


def build_torch_harmonic_layer(sr: int = 44100, hop_length: int = 512, num_harmonics: int = 48):
    """Creates a differentiable PyTorch HarmonicScaffoldLayer for end-to-end training."""
    import torch
    import torch.nn as nn

    class HarmonicScaffoldLayer(nn.Module):
        """Differentiable additive harmonic synthesizer conditioned on F0 and harmonic amplitudes."""

        def __init__(self):
            super().__init__()
            self.sr = sr
            self.hop_length = hop_length
            self.register_buffer(
                "harmonics",
                torch.arange(1, num_harmonics + 1, dtype=torch.float32).view(1, 1, -1),
            )

        def forward(self, f0_hz: torch.Tensor, harmonic_logits: torch.Tensor) -> torch.Tensor:
            """Synthesizes waveform (B, T * hop_length) from f0_hz (B, T) and logits (B, T, K)."""
            bsz, n_frames = f0_hz.shape
            n_samples = n_frames * self.hop_length

            amps = torch.softmax(harmonic_logits, dim=-1)
            harm_freqs = f0_hz.unsqueeze(-1) * self.harmonics
            anti_alias = (harm_freqs < 0.475 * self.sr).float()
            amps = amps * anti_alias

            f0_up = torch.nn.functional.interpolate(
                f0_hz.unsqueeze(1), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            amps_up = torch.nn.functional.interpolate(
                amps.transpose(1, 2), size=n_samples, mode="linear", align_corners=False
            )

            voiced = (f0_up > 30.0).float()
            phase = torch.cumsum(2.0 * np.pi * f0_up / self.sr, dim=-1)
            phases = phase.unsqueeze(1) * self.harmonics.view(1, -1, 1)
            wav = (amps_up * torch.sin(phases)).sum(dim=1) * voiced
            return wav.view(bsz, n_samples)

    return HarmonicScaffoldLayer()
