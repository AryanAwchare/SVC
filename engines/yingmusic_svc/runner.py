"""Standalone CLI and runner for YingMusic-SVC inference.

Supports both Cloud GPU servers and CPU environments. When running as a subprocess,
all allocated resources are reclaimed by the operating system upon termination.
"""
import os
import sys
import glob
import logging
import argparse
import subprocess
from typing import Optional, List, Tuple
from .setup_yingmusic import get_yingmusic_environment

logger = logging.getLogger("VocalMorph.YingMusic.Runner")


def is_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def inspect_entrypoint(repo_dir: str) -> Tuple[str, str]:
    """Inspects repository scripts to determine available CLI entrypoint and argument style."""
    my_infer_sh = os.path.join(repo_dir, "my_infer.sh")
    infer_py = os.path.join(repo_dir, "inference.py")
    if not os.path.isfile(infer_py):
        alt = os.path.join(repo_dir, "infer.py")
        if os.path.isfile(alt):
            infer_py = alt

    script_content = ""
    if os.path.isfile(my_infer_sh):
        try:
            with open(my_infer_sh, "r", encoding="utf-8") as f:
                script_content = f.read()
            logger.info(f"Read my_infer.sh configuration: {script_content[:300]}")
        except Exception:
            pass

    return infer_py, script_content


def resolve_yingmusic_config(repo_dir: str) -> str:
    """Resolves the YingMusic-SVC / Seed-VC YAML config in priority order."""
    preferred = [
        os.path.join(repo_dir, "models", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"),
        os.path.join(repo_dir, "configs", "config.yaml"),
    ]
    for path in preferred:
        if os.path.isfile(path):
            return path
    cfg_alt = sorted(glob.glob(os.path.join(repo_dir, "**", "*.y*ml"), recursive=True))
    return cfg_alt[0] if cfg_alt else ""


def execute_yingmusic(
    vocals_path: str,
    reference_path: str,
    output_dir: str,
    semitone_shift: int = 0,
    device: Optional[str] = None,
    **kwargs
) -> str:
    """Runs YingMusic-SVC inference using isolated subprocess."""
    if not reference_path or not os.path.isfile(reference_path):
        raise ValueError(f"Valid reference audio required. Found: {reference_path}")
    if not vocals_path or not os.path.isfile(vocals_path):
        raise ValueError(f"Valid vocal audio required. Found: {vocals_path}")

    env_info = get_yingmusic_environment()
    if env_info is None:
        raise RuntimeError("YingMusic-SVC is not available. Please try Seed-VC.")

    repo_dir, ckpt_path = env_info
    os.makedirs(output_dir, exist_ok=True)
    abs_vocals = os.path.abspath(vocals_path)
    abs_ref = os.path.abspath(reference_path)
    abs_out = os.path.abspath(output_dir)

    infer_py, script_text = inspect_entrypoint(repo_dir)
    if not os.path.isfile(infer_py):
        raise RuntimeError(f"YingMusic-SVC entrypoint not found in {repo_dir}")

    src_flag = "--source"
    ref_flag = "--reference" if "--reference" in script_text else "--target"
    shift_flag = "--pitch-shift" if "--pitch-shift" in script_text else "--semi-tone-shift"
    out_flag = "--output" if "--output" in script_text or "--output_dir" not in script_text else "--output_dir"

    cfg_path = resolve_yingmusic_config(repo_dir)

    has_gpu = is_cuda_available() if device is None else (device.lower() == "cuda")
    fp16_val = "True" if has_gpu else "False"

    cmd: List[str] = [sys.executable, infer_py]
    if os.path.isfile(ckpt_path):
        cmd.extend(["--checkpoint", ckpt_path])
    if cfg_path and os.path.isfile(cfg_path):
        cmd.extend(["--config", cfg_path])

    cmd.extend([
        src_flag, abs_vocals,
        ref_flag, abs_ref,
        out_flag, abs_out,
        shift_flag, str(semitone_shift),
        "--fp16", fp16_val
    ])

    sub_env = os.environ.copy()
    sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    existing_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{existing_pp}" if existing_pp else repo_dir

    logger.info(f"[YingMusic-SVC CMD]: {' '.join(cmd)}")
    try:
        import soundfile as sf
        dur = sf.info(abs_vocals).duration
        timeout_sec = max(900, int((7.0 if has_gpu else 25.0) * dur))
    except Exception:
        timeout_sec = 1200

    res = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True, timeout=timeout_sec, env=sub_env)
    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "Subprocess failed")[-800:]
        logger.error(f"[YingMusic-SVC Error (last 800 chars)]:\n{err_msg}")
        raise RuntimeError(f"YingMusic-SVC failed (exit code {res.returncode}):\n{err_msg.strip()}")

    wavs = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith(".wav")]
    if not wavs:
        raise RuntimeError("YingMusic-SVC completed but no output WAV was found in the output directory.")

    out_file = sorted(wavs, key=os.path.getmtime)[-1]
    try:
        import soundfile as sf
        import numpy as np
        y_test, _ = sf.read(out_file)
    except Exception as e:
        raise RuntimeError(f"YingMusic-SVC output could not be read: {e}") from e

    if y_test.size == 0 or np.isnan(y_test).any() or np.mean(y_test**2) < 1e-5:
        raise RuntimeError("YingMusic-SVC produced silent or invalid audio output.")

    return out_file


def main():
    parser = argparse.ArgumentParser(description="Standalone YingMusic-SVC Inference Runner")
    parser.add_argument("--vocals", required=True, help="Path to vocal audio stem")
    parser.add_argument("--ref", required=True, help="Path to reference voice audio")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--shift", type=int, default=0, help="Semitone pitch shift")
    parser.add_argument("--device", default=None, help="Optional device override ('cuda' or 'cpu')")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = execute_yingmusic(
        vocals_path=args.vocals,
        reference_path=args.ref,
        output_dir=args.output,
        semitone_shift=args.shift,
        device=args.device
    )
    print(f"OUTPUT_FILE={out}")


if __name__ == "__main__":
    main()
