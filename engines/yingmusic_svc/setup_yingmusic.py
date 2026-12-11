"""Setup and weights downloader for YingMusic-SVC engine.

Clones the DiT execution framework and downloads the Flow-GRPO YingMusic-SVC checkpoints
from Hugging Face (GiantAILab/YingMusic-SVC).
"""
import os
import re
import sys
import glob
import logging
import subprocess
from typing import Optional, Tuple

logger = logging.getLogger("VocalMorph.YingMusic.Setup")


def patch_bigvgan(repo_dir: str):
    """Applies BigVGAN signature and weights_only patch for HF Hub and PyTorch 2.6+."""
    candidates = [
        os.path.join(repo_dir, "modules", "bigvgan", "bigvgan.py"),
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


def install_requirements_safely(repo_dir: str):
    """Installs missing non-PyTorch dependencies safely without breaking existing packages or building from source."""
    import importlib.metadata

    req_file = os.path.join(repo_dir, "requirements.txt")
    if not os.path.isfile(req_file):
        return
    try:
        logger.info(f"Checking dependencies in {req_file}...")
        skip_prefixes = (
            "torch", "torchaudio", "torchvision", "gradio", "sounddevice", "pyaudio",
            "numpy", "scipy", "librosa", "soundfile", "transformers", "einops",
            "omegaconf", "huggingface", "hydra",
        )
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
        logger.warning(f"Dependency installation notice (continuing): {e}")


def get_yingmusic_environment() -> Optional[Tuple[str, str]]:
    """Locates or clones the YingMusic-SVC framework and ensures checkpoint exists.

    Returns:
        (repo_dir, checkpoint_path) on success, or None on failure.
    """
    candidates = [
        os.path.abspath("engines/yingmusic_svc/repo"),
        "/content/YingMusic-SVC",
        os.path.abspath("YingMusic-SVC"),
    ]
    repo_dir = None
    for cand in candidates:
        if os.path.isdir(cand) and (
            os.path.isfile(os.path.join(cand, "inference.py"))
            or os.path.isfile(os.path.join(cand, "infer.py"))
        ):
            repo_dir = os.path.abspath(cand)
            break

    if repo_dir is None:
        import shutil
        target = os.path.abspath("engines/yingmusic_svc/repo")
        if os.path.exists("/content"):
            target = "/content/YingMusic-SVC"

        logger.info(f"📥 Preparing YingMusic-SVC inference framework in {target}...")

        def has_entrypoint(d: str) -> bool:
            return os.path.isfile(os.path.join(d, "inference.py")) or os.path.isfile(os.path.join(d, "infer.py"))

        # Clean target directory if exists and doesn't contain a valid entrypoint
        if os.path.exists(target) and not has_entrypoint(target):
            shutil.rmtree(target, ignore_errors=True)

        cloned = False
        # 1. Try official GiantAILab/YingMusic-SVC repository first
        try:
            res = subprocess.run(
                ["git", "clone", "https://github.com/GiantAILab/YingMusic-SVC.git", target],
                capture_output=True, text=True, timeout=180
            )
            if res.returncode == 0 and has_entrypoint(target):
                cloned = True
            else:
                shutil.rmtree(target, ignore_errors=True)
        except Exception as e:
            logger.warning(f"Official YingMusic-SVC clone notice: {e}")
            shutil.rmtree(target, ignore_errors=True)

        # 2. Fallback to Seed-VC DiT base framework if official clone failed
        if not cloned:
            logger.info("📥 Cloning base DiT inference framework for YingMusic-SVC...")
            subprocess.run(["git", "clone", "https://github.com/Plachtaa/seed-vc.git", target], check=True)

        repo_dir = os.path.abspath(target)
        patch_bigvgan(repo_dir)
        install_requirements_safely(repo_dir)

    patch_bigvgan(repo_dir)

    # Hugging Face checkpoint downloads (skip network calls when core weights already exist)
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
        models_dir = os.path.join(repo_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        local_ckpt = os.path.join(models_dir, "YingMusic-SVC-full.pt")
        local_cfg = os.path.join(models_dir, "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
        if os.path.isfile(local_ckpt) and os.path.isfile(local_cfg):
            return repo_dir, os.path.abspath(local_ckpt)

        logger.info("📥 Downloading YingMusic-SVC-full.pt from Hugging Face (GiantAILab/YingMusic-SVC)...")
        ckpt_path = os.path.abspath(
            hf_hub_download(repo_id="GiantAILab/YingMusic-SVC", filename="YingMusic-SVC-full.pt", local_dir=models_dir)
        )

        # Download supporting DiT configuration and auxiliary modules
        hf_hub_download(repo_id="Plachta/Seed-VC", filename="config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", local_dir=models_dir)

        for repo_id, fname in [
            ("funasr/campplus", "campplus_cn_common.bin"),
            ("lj1995/VoiceConversionWebUI", "rmvpe.pt")
        ]:
            try:
                hf_hub_download(repo_id=repo_id, filename=fname, local_dir=models_dir)
            except Exception as e:
                logger.warning(f"Notice downloading {fname}: {e}")

        try:
            snapshot_download(
                repo_id="nvidia/bigvgan_v2_44khz_128band_512x",
                allow_patterns=["config.json", "bigvgan_generator.pt", "*.py", "alias_free_activation/**"],
            )
        except Exception as e:
            logger.warning(f"BigVGAN snapshot notice: {e}")

        return repo_dir, ckpt_path
    except Exception as e:
        logger.error(f"❌ Error preparing YingMusic-SVC weights: {e}")
        return None


def setup_yingmusic() -> bool:
    """Main entry point for standalone CLI setup."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.info("Setting up YingMusic-SVC isolated environment...")
    res = get_yingmusic_environment()
    if res is None:
        logger.error("❌ YingMusic-SVC setup failed.")
        return False
    repo_dir, ckpt = res
    logger.info(f"✅ YingMusic-SVC framework ready at: {repo_dir}")
    logger.info(f"✅ Checkpoint: {ckpt}")
    return True


if __name__ == "__main__":
    success = setup_yingmusic()
    sys.exit(0 if success else 1)
