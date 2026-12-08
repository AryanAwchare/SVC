"""Standalone CLI and runner for Seed-VC inference.

Supports both Cloud GPU servers and CPU environments. When running as a subprocess,
all allocated resources are reclaimed by the operating system upon termination.
"""
import os
import sys
import glob
import logging
import argparse
import subprocess
from typing import Optional
from .setup_seed_vc import get_seed_vc_environment

logger = logging.getLogger("VocalMorph.SeedVC.Runner")


def is_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def execute_seed_vc(
    vocals_path: str,
    reference_path: str,
    output_dir: str,
    semitone_shift: int = 0,
    diffusion_steps: int = 60,
    inference_cfg_rate: float = 0.70,
    checkpoint_override: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs
) -> str:
    """Executes Seed-VC inference on source vocals and reference voice."""
    if not reference_path or not os.path.isfile(reference_path):
        raise ValueError(f"Valid reference audio required. Found: {reference_path}")
    if not vocals_path or not os.path.isfile(vocals_path):
        raise ValueError(f"Valid vocal audio required. Found: {vocals_path}")

    seed_vc_dir, abs_ckpt, abs_config = get_seed_vc_environment()
    if checkpoint_override and os.path.isfile(checkpoint_override):
        abs_ckpt = os.path.abspath(checkpoint_override)
        logger.info(f"[Seed-VC] Using fine-tuned checkpoint override: {abs_ckpt}")

    os.makedirs(output_dir, exist_ok=True)
    abs_vocals = os.path.abspath(vocals_path)
    abs_target = os.path.abspath(reference_path)
    abs_output = os.path.abspath(output_dir)

    has_gpu = is_cuda_available() if device is None else (device.lower() == "cuda")
    fp16_flag = "True" if has_gpu else "False"

    try:
        import soundfile as sf
        dur = sf.info(abs_vocals).duration
        timeout_sec = max(900, int((6.0 if has_gpu else 20.0) * dur))
    except Exception:
        timeout_sec = 1200

    def run_cmd(steps: int, cfg: float):
        cmd = [
            sys.executable, "inference.py",
            "--source", abs_vocals,
            "--target", abs_target,
            "--output", abs_output,
            "--checkpoint", abs_ckpt,
            "--config", abs_config,
            "--diffusion-steps", str(steps),
            "--length-adjust", "1.0",
            "--inference-cfg-rate", str(cfg),
            "--f0-condition", "True",
            "--auto-f0-adjust", "False",
            "--semi-tone-shift", str(semitone_shift),
            "--fp16", fp16_flag
        ]
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{seed_vc_dir}{os.pathsep}{existing_pp}" if existing_pp else seed_vc_dir

        logger.info(f"[Seed-VC Subprocess CMD]: {' '.join(cmd)}")
        res = subprocess.run(cmd, cwd=seed_vc_dir, capture_output=True, text=True, timeout=timeout_sec, env=env)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "Subprocess exited with failure")[-600:]
            logger.error(f"[Seed-VC Error]:\n{err}")
            raise RuntimeError(f"Seed-VC failed (exit code {res.returncode}):\n{err.strip()}")

    def list_wavs():
        return [
            os.path.join(output_dir, f) for f in os.listdir(output_dir)
            if f.endswith(".wav") and not f.startswith("cleaned_ref")
        ]

    steps = max(40, min(100, int(diffusion_steps)))
    cfg_rate = max(0.1, min(1.5, float(inference_cfg_rate)))
    logger.info(f"[Seed-VC] Running inference (gpu={has_gpu}, steps={steps}, cfg={cfg_rate}, shift={semitone_shift:+d})...")
    prior_files = set(list_wavs())
    run_cmd(steps, cfg_rate)

    converted = [f for f in list_wavs() if f not in prior_files] or list_wavs()
    if not converted:
        raise RuntimeError("Seed-VC did not produce any audio output in target directory.")

    out_file = sorted(converted, key=os.path.getmtime)[-1]

    def is_invalid_audio(path: str) -> bool:
        import soundfile as sf
        import numpy as np
        y_test, _ = sf.read(path)
        return bool(y_test.size == 0 or np.isnan(y_test).any() or np.mean(y_test**2) < 1e-5)

    try:
        invalid = is_invalid_audio(out_file)
    except Exception as e:
        raise RuntimeError(f"Seed-VC output could not be read: {e}") from e

    if invalid:
        logger.warning("Seed-VC audio was silent or corrupted. Retrying once with conservative settings (steps=40, cfg=0.60)...")
        retry_prior = set(list_wavs())
        run_cmd(40, 0.60)
        retry_converted = [f for f in list_wavs() if f not in retry_prior] or list_wavs()
        if not retry_converted:
            raise RuntimeError("Seed-VC retry did not produce any audio output.")
        out_file = sorted(retry_converted, key=os.path.getmtime)[-1]
        if is_invalid_audio(out_file):
            raise RuntimeError("Seed-VC produced silent or NaN audio output even after conservative retry.")

    return out_file


def main():
    parser = argparse.ArgumentParser(description="Standalone Seed-VC Inference Runner")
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
    out = execute_seed_vc(
        vocals_path=args.vocals,
        reference_path=args.ref,
        output_dir=args.output,
        semitone_shift=args.shift,
        diffusion_steps=args.steps,
        inference_cfg_rate=args.cfg,
        checkpoint_override=args.checkpoint,
        device=args.device
    )
    print(f"OUTPUT_FILE={out}")


if __name__ == "__main__":
    main()
