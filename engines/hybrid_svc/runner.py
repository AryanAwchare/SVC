"""Standalone CLI and runner for Hybrid-SVC (DDSP Harmonic Scaffold + DiT Refinement)."""
import os
import logging
import argparse
from typing import Optional
import numpy as np

from .ddsp_scaffold import estimate_spectral_envelope, synthesize_harmonic_scaffold
from engines.common.audio_utils import ensure_stereo
from engines.seed_vc.runner import execute_seed_vc

logger = logging.getLogger("VocalMorph.HybridSVC.Runner")


def _apply_spectral_formant_guidance(
    neural_stereo: np.ndarray,
    target_env: np.ndarray,
    blend: float = 0.12,
    sr: int = 44100,
    hop_length: int = 512,
    n_fft: int = 2048,
) -> np.ndarray:
    """Gently tilts STFT magnitudes toward target_env while preserving neural phase."""
    from scipy.signal import stft, istft

    if neural_stereo.shape[0] < 64 or blend <= 0:
        return neural_stereo

    mono_n = neural_stereo.mean(axis=1)
    neural_env = np.mean(
        estimate_spectral_envelope(mono_n, sr=sr, hop_length=hop_length, n_fft=n_fft),
        axis=0,
    )
    tgt_vec = np.asarray(target_env, dtype=np.float32).reshape(-1)
    if tgt_vec.shape[0] != neural_env.shape[0]:
        return neural_stereo

    # Smooth formant correction ratio clamped to avoid extreme boost/cut
    ratio = np.clip((tgt_vec + 1e-5) / (neural_env + 1e-5), 0.70, 1.40)
    gain_curve = ((1.0 - blend) + blend * ratio).astype(np.float32)[:, None]

    out_channels = []
    nperseg = min(n_fft, neural_stereo.shape[0])
    noverlap = max(0, nperseg - hop_length)
    for ch in range(neural_stereo.shape[1]):
        _, _, Zxx = stft(neural_stereo[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=n_fft)
        _, recon = istft(Zxx * gain_curve, fs=sr, nperseg=nperseg, noverlap=noverlap, nfft=n_fft)
        out_channels.append(recon[:neural_stereo.shape[0]])

    guided = np.column_stack(out_channels).astype(np.float32)
    rms_in = float(np.sqrt(np.mean(neural_stereo ** 2) + 1e-9))
    rms_out = float(np.sqrt(np.mean(guided ** 2) + 1e-9))
    guided *= rms_in / rms_out
    peak = float(np.max(np.abs(guided)))
    if peak > 0.95:
        guided = guided / peak * 0.95
    return guided


def execute_hybrid_svc(
    vocals_path: str,
    reference_path: str,
    output_dir: str,
    semitone_shift: int = 0,
    diffusion_steps: int = 60,
    inference_cfg_rate: float = 0.70,
    scaffold_blend: float = 0.12,
    checkpoint_override: Optional[str] = None,
    device: Optional[str] = None,
) -> str:
    """Runs DDSP harmonic scaffold construction followed by Seed-VC DiT refinement."""
    import soundfile as sf
    import librosa

    if not reference_path or not os.path.isfile(reference_path):
        raise ValueError(f"Valid reference audio required. Found: {reference_path}")
    if not vocals_path or not os.path.isfile(vocals_path):
        raise ValueError(f"Valid vocal audio required. Found: {vocals_path}")

    os.makedirs(output_dir, exist_ok=True)
    sr = 44100
    hop_length = 512

    # 1. Build target-formant DDSP harmonic scaffold from reference spectral envelope + source F0
    y_ref, _ = librosa.load(reference_path, sr=sr, mono=True)
    y_src, _ = librosa.load(vocals_path, sr=sr, mono=True)
    env_ref = estimate_spectral_envelope(y_ref, sr=sr, hop_length=hop_length)
    mean_env = np.mean(env_ref, axis=0, keepdims=True)

    f0_src, voiced_flag, _ = librosa.pyin(
        y_src, fmin=60.0, fmax=800.0, sr=sr, hop_length=hop_length
    )
    f0_clean = np.nan_to_num(f0_src, nan=0.0) * (2.0 ** (semitone_shift / 12.0))
    scaffold = synthesize_harmonic_scaffold(
        f0_clean, mean_env, sr=sr, hop_length=hop_length, voiced_mask=voiced_flag
    )
    scaffold_path = os.path.join(output_dir, "ddsp_scaffold.wav")
    sf.write(scaffold_path, scaffold, sr, subtype="PCM_16")

    # 2. Run neural DiT synthesis via Seed-VC runner
    neural_out = execute_seed_vc(
        vocals_path=vocals_path,
        reference_path=reference_path,
        output_dir=output_dir,
        semitone_shift=semitone_shift,
        diffusion_steps=diffusion_steps,
        inference_cfg_rate=inference_cfg_rate,
        checkpoint_override=checkpoint_override,
        device=device,
    )

    # 3. Phase-coherent spectral-envelope formant reinforcement (preserves stereo & neural phase)
    y_neural_raw, _ = librosa.load(neural_out, sr=sr, mono=False)
    y_neural = ensure_stereo(y_neural_raw)
    if y_neural.shape[0] > 0 and scaffold_blend > 0:
        blended = _apply_spectral_formant_guidance(
            y_neural, mean_env, blend=scaffold_blend, sr=sr, hop_length=hop_length
        )
        hybrid_out = os.path.join(output_dir, "hybrid_converted.wav")
        sf.write(hybrid_out, blended, sr, subtype="PCM_16")
        return hybrid_out

    return neural_out


def main():
    parser = argparse.ArgumentParser(description="Standalone Hybrid-SVC (DDSP + DiT) Runner")
    parser.add_argument("--vocals", required=True, help="Path to vocal audio stem")
    parser.add_argument("--ref", required=True, help="Path to reference voice audio")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--shift", type=int, default=0, help="Semitone pitch shift")
    parser.add_argument("--steps", type=int, default=60, help="Diffusion steps (>= 40)")
    parser.add_argument("--cfg", type=float, default=0.70, help="Inference CFG rate")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint override")
    parser.add_argument("--device", default=None, help="Optional device override ('cuda' or 'cpu')")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = execute_hybrid_svc(
        vocals_path=args.vocals,
        reference_path=args.ref,
        output_dir=args.output,
        semitone_shift=args.shift,
        diffusion_steps=args.steps,
        inference_cfg_rate=args.cfg,
        checkpoint_override=args.checkpoint,
        device=args.device,
    )
    print(f"OUTPUT_FILE={out}")


if __name__ == "__main__":
    main()
