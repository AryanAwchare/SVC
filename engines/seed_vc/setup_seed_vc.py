"""Setup and weights downloader for Seed-VC engine.

Handles cloning, BigVGAN patch verification, and pre-fetching of DiT checkpoints.
"""
import os
import re
import sys
import glob
import shutil
import logging
import subprocess
from typing import Tuple

logger = logging.getLogger("VocalMorph.SeedVC.Setup")


def patch_bigvgan(seed_vc_dir: str):
    """Applies signature and weights_only patch to BigVGAN in Seed-VC repository."""
    candidates = [
        os.path.join(seed_vc_dir, "modules", "bigvgan", "bigvgan.py"),
    ] + glob.glob("/usr/local/lib/python3*/dist-packages/bigvgan*/bigvgan.py")

    for path in set(candidates):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                bcode = f.read()
            if "proxies: Optional[Dict] = None" not in bcode or "weights_only=False" not in bcode:
                bcode = re.sub(r'proxies\s*:\s*Optional\[Dict\]\s*,', 'proxies: Optional[Dict] = None,', bcode)
                bcode = re.sub(r'resume_download\s*:\s*bool\s*,', 'resume_download: bool = False,', bcode)
                bcode = re.sub(r'revision\s*:\s*str\s*,', 'revision: str = "main",', bcode)
                bcode = re.sub(r'cache_dir\s*:\s*str\s*,', 'cache_dir: Optional[str] = None,', bcode)
                bcode = re.sub(r'force_download\s*:\s*bool\s*,', 'force_download: bool = False,', bcode)
                bcode = re.sub(r'local_files_only\s*:\s*bool\s*,', 'local_files_only: bool = False,', bcode)
                bcode = re.sub(r'token\s*:\s*Union\[[^\]]+\]\s*,', 'token: Union[str, bool, None] = None,', bcode)
                bcode = re.sub(r'torch\.load\(([^,\)]+),\s*map_location=([^,\)]+)\)', r'torch.load(\1, map_location=\2, weights_only=False)', bcode)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(bcode)
                logger.info(f"Patched BigVGAN at: {path}")
        except Exception as e:
            logger.warning(f"BigVGAN patch notice: {e}")


def install_requirements_safely(seed_vc_dir: str):
    """Installs missing non-PyTorch dependencies from Seed-VC requirements.txt without source builds."""
    import importlib.metadata

    req_file = os.path.join(seed_vc_dir, "requirements.txt")
    if not os.path.isfile(req_file):
        return
    try:
        logger.info(f"Checking dependencies in {req_file}...")
        skip_prefixes = (
            "torch", "torchaudio", "torchvision", "gradio", "sounddevice", "pyaudio",
            "numpy", "scipy", "librosa", "soundfile", "transformers", "einops",
            "omegaconf", "huggingface", "hydra",
        )
        # Ensure lightweight pure-Python essentials for Seed-VC are present
        for essential in ("munch", "pyyaml"):
            try:
                importlib.metadata.distribution(essential)
            except importlib.metadata.PackageNotFoundError:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--prefer-binary", essential],
                    check=False,
                    timeout=45,
                )
        with open(req_file, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith("-") or "git+" in line:
                    continue
                pkg_name = re.split(r"[=<>!~\[\s;@]", line, maxsplit=1)[0].strip().lower()
                if not pkg_name or pkg_name.startswith(skip_prefixes):
                    continue
                try:
                    importlib.metadata.distribution(pkg_name)
                    continue
                except importlib.metadata.PackageNotFoundError:
                    pass
                try:
                    subprocess.run(
                        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--only-binary=:all:", pkg_name],
                        check=False,
                        timeout=45,
                    )
                except subprocess.TimeoutExpired:
                    logger.warning(f"Timed out installing {pkg_name}; skipping.")
    except Exception as e:
        logger.warning(f"Seed-VC dependency installation notice (continuing): {e}")


def get_seed_vc_environment() -> Tuple[str, str, str]:
    """Locates or clones Seed-VC repo and ensures weights exist.

    Returns: (seed_vc_dir, abs_checkpoint_path, abs_config_path)
    """
    candidates = [
        os.path.abspath("engines/seed_vc/repo"),
        "/content/seed-vc",
        os.path.abspath("seed-vc"),
        os.path.abspath("."),
    ]
    seed_vc_dir = None
    for cand in candidates:
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "inference.py")):
            seed_vc_dir = os.path.abspath(cand)
            break

    if seed_vc_dir is None:
        target = os.path.abspath("engines/seed_vc/repo")
        if os.path.exists("/content"):
            target = "/content/seed-vc"
        logger.info(f"📥 Cloning Seed-VC repository into {target}...")
        subprocess.run(["git", "clone", "https://github.com/Plachtaa/seed-vc.git", target], check=True)
        seed_vc_dir = os.path.abspath(target)
        install_requirements_safely(seed_vc_dir)

    patch_bigvgan(seed_vc_dir)

    ckpt_name = "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
    config_name = "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"

    ckpt_candidates = [
        os.path.join(seed_vc_dir, "models", ckpt_name),
        os.path.abspath(os.path.join("models", ckpt_name)),
        f"/content/models/{ckpt_name}",
    ]
    ckpt_path = next((os.path.abspath(p) for p in ckpt_candidates if os.path.isfile(p)), None)

    cfg_candidates = [
        os.path.join(seed_vc_dir, "models", config_name),
        os.path.abspath(os.path.join("models", config_name)),
        f"/content/models/{config_name}",
    ]
    config_path = next((os.path.abspath(p) for p in cfg_candidates if os.path.isfile(p)), None)

    if ckpt_path is None or config_path is None:
        logger.info("📥 Downloading Seed-VC weights from HuggingFace...")
        os.makedirs("models", exist_ok=True)
        from huggingface_hub import hf_hub_download
        ckpt_path = os.path.abspath(hf_hub_download(repo_id="Plachta/Seed-VC", filename=ckpt_name, local_dir="models"))
        config_path = os.path.abspath(hf_hub_download(repo_id="Plachta/Seed-VC", filename=config_name, local_dir="models"))

        for repo, fn in [("funasr/campplus", "campplus_cn_common.bin"), ("lj1995/VoiceConversionWebUI", "rmvpe.pt")]:
            try:
                hf_hub_download(repo_id=repo, filename=fn, local_dir="models")
            except Exception:
                pass

        target_m = os.path.join(seed_vc_dir, "models")
        os.makedirs(target_m, exist_ok=True)
        for fn in [ckpt_name, config_name, "campplus_cn_common.bin", "rmvpe.pt"]:
            src = os.path.abspath(os.path.join("models", fn))
            dst = os.path.abspath(os.path.join(target_m, fn))
            if os.path.exists(src) and not os.path.exists(dst):
                try:
                    os.symlink(src, dst)
                except Exception:
                    shutil.copy2(src, dst)

    return seed_vc_dir, ckpt_path, config_path


def setup_seed_vc():
    """Main setup routine for standalone execution."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.info("Setting up Seed-VC isolated environment...")
    seed_vc_dir, ckpt, cfg = get_seed_vc_environment()
    logger.info(f"✅ Seed-VC environment verified at: {seed_vc_dir}")
    logger.info(f"✅ Checkpoint file: {ckpt}")
    logger.info(f"✅ Config file: {cfg}")


if __name__ == "__main__":
    setup_seed_vc()
