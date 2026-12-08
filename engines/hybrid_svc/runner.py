"""Standalone CLI and runner for Hybrid-SVC (DDSP Harmonic Scaffold + DiT Refinement)."""
import os
import logging
import argparse
from typing import Optional
import numpy as np

from .ddsp_scaffold import estimate_spectral_envelope, synthesize_harmonic_scaffold
from engines.seed_vc.runner import execute_seed_vc

logger = logging.getLogger("VocalMorph.HybridSVC.Runner")


def execute_hybrid_svc(
    vocals_path: str,
    reference_path: str,
    output_dir: str,
    semitone_shift: int = 0,
    diffusion_steps: int = 60,
    inference_cfg_rate: float = 0.70,
    scaffold_blend: float = 0.12,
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
        device=device,
    )

    # 3. Phase-align RMS & blend harmonic scaffold reinforcement for stable pitch/formants
    y_neural, _ = librosa.load(neural_out, sr=sr, mono=True)
    n = min(len(y_neural), len(scaffold))
    if n > 0 and scaffold_blend > 0:
        scaf_seg = scaffold[:n]
        rms_n = float(np.sqrt(np.mean(y_neural[:n] ** 2) + 1e-9))
        rms_s = float(np.sqrt(np.mean(scaf_seg ** 2) + 1e-9))
        scaf_matched = scaf_seg * (rms_n / rms_s)
        blended = (1.0 - scaffold_blend) * y_neural[:n] + scaffold_blend * scaf_matched
        peak = float(np.max(np.abs(blended)))
        if peak > 0.95:
            blended = blended / peak * 0.95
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
        device=args.device,
    )
    print(f"OUTPUT_FILE={out}")


if __name__ == "__main__":
    main()
