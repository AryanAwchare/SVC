"""Slim orchestrator worker (< 200 lines) running isolated engine subprocesses."""
import os
import sys
import time
import shutil
import logging
import subprocess
import traceback
from typing import Dict, Any, Tuple, Optional
from engines.common.audio_utils import (
    clean_vram, wait_for_vram, prepare_reference_voice,
    compute_smart_key_shift, master_and_mix_track
)

logger = logging.getLogger("VocalMorph.Worker")


def run_separation_subprocess(song_path: str, out_dir: str, use_karaoke: bool = True) -> Tuple[str, str, Optional[str]]:
    """Runs audio separation in an isolated subprocess to keep main worker memory clean."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(song_path))[0]
    out_vocals = os.path.join(out_dir, f"{base}_vocals.wav")
    out_inst = os.path.join(out_dir, f"{base}_instrumental.wav")

    # Try BS-Roformer via audio-separator CLI, fallback to Demucs FT
    try:
        sep_dir = os.path.join(out_dir, "_sep")
        cmd = ["audio-separator", song_path, "--model_filename", "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
               "--output_dir", sep_dir, "--output_format", "WAV"]
        subprocess.run(cmd, check=True, capture_output=True, timeout=900)
        for f in os.listdir(sep_dir):
            fp = os.path.join(sep_dir, f)
            if "vocal" in f.lower(): shutil.copy2(fp, out_vocals)
            elif "instrumental" in f.lower(): shutil.copy2(fp, out_inst)
    except Exception as e:
        logger.warning(f"Audio-separator failed ({e}), falling back to Demucs FT...")
        cmd = ["demucs", "--two-stems=vocals", "-n", "htdemucs_ft", "-o", out_dir, song_path]
        subprocess.run(cmd, check=True, timeout=600)
        shutil.copy2(os.path.join(out_dir, "htdemucs_ft", base, "vocals.wav"), out_vocals)
        shutil.copy2(os.path.join(out_dir, "htdemucs_ft", base, "no_vocals.wav"), out_inst)

    backing = None
    if use_karaoke:
        try:
            k_dir = os.path.join(out_dir, "_k")
            cmd = ["audio-separator", out_vocals, "--model_filename", "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                   "--output_dir", k_dir, "--output_format", "WAV"]
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            for f in os.listdir(k_dir):
                fp = os.path.join(k_dir, f)
                if "lead" in f.lower() or "vocals" in f.lower(): shutil.copy2(fp, out_vocals)
                elif "instrumental" in f.lower() or "backing" in f.lower(): backing = fp
        except Exception as e:
            logger.info(f"Karaoke split skipped: {e}")

    return out_vocals, out_inst, backing


def run_engine_subprocess(engine: str, vocals_path: str, ref_path: str, out_dir: str, shift: int, opts: Dict[str, Any]) -> str:
    """Invokes ONLY the selected engine runner via isolated CLI subprocess."""
    os.makedirs(out_dir, exist_ok=True)
    if engine == "yingmusic":
        cmd = [
            sys.executable, "-m", "engines.yingmusic_svc.runner",
            "--vocals", os.path.abspath(vocals_path),
            "--ref", os.path.abspath(ref_path),
            "--output", os.path.abspath(out_dir),
            "--shift", str(shift),
        ]
    else:
        steps = max(40, min(100, int(opts.get("diffusion_steps", 60))))
        cfg = max(0.1, min(1.5, float(opts.get("inference_cfg_rate", 0.70))))
        cmd = [
            sys.executable, "-m", "engines.seed_vc.runner",
            "--vocals", os.path.abspath(vocals_path),
            "--ref", os.path.abspath(ref_path),
            "--output", os.path.abspath(out_dir),
            "--shift", str(shift),
            "--steps", str(steps),
            "--cfg", str(cfg)
        ]

    logger.info(f"[Worker Subprocess]: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "Subprocess failed")[:500]
        if engine == "yingmusic":
            raise RuntimeError(f"YingMusic-SVC conversion failed. Try Seed-VC as a fallback. Detail: {err}")
        raise RuntimeError(f"Seed-VC conversion failed: {err}")

    for line in res.stdout.splitlines():
        if line.startswith("OUTPUT_FILE="):
            fpath = line.split("=", 1)[1].strip()
            if os.path.isfile(fpath): return fpath

    wavs = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".wav") and not f.startswith("cleaned_ref")]
    if not wavs:
        raise RuntimeError(f"Engine '{engine}' finished but produced no audio output.")
    return sorted(wavs, key=os.path.getmtime)[-1]


def process_job(job: Dict[str, Any], save_fn):
    """Executes full pipeline for a single queued job."""
    job_id = job["job_id"]
    opts = job.get("options", {})
    stems_dir = f"storage/stems/{job_id}"
    out_dir = "storage/outputs"
    os.makedirs(stems_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    def record_stage(st: str, msg: str, prg: int):
        job["status"], job["message"], job["progress"] = st, msg, prg
        save_fn(job_id)

    try:
        record_stage("VALIDATING", "Preparing reference voice...", 5)
        cleaned_ref = os.path.join(stems_dir, "cleaned_ref.wav")
        _, stats = prepare_reference_voice(job["sample_path"], cleaned_ref)
        job["ref_stats"] = stats

        record_stage("SEPARATING", "Running stem separation...", 25)
        lead, inst, backing = run_separation_subprocess(job["song_path"], stems_dir, bool(opts.get("use_karaoke", True)))
        clean_vram()

        record_stage("CONVERTING", "Calculating key shift & running voice synthesis...", 50)
        ref_type = str(opts.get("reference_type", "singing"))
        applied_shift, warnings = compute_smart_key_shift(lead, cleaned_ref, int(opts.get("semitone_shift", 0)), ref_type)
        job["applied_shift"], job["warnings"] = applied_shift, warnings

        engine = str(opts.get("engine", "seed-vc")).lower()
        if engine not in ["seed-vc", "yingmusic"]:
            warnings.append(f"Unknown engine '{engine}'. Falling back to seed-vc.")
            engine = "seed-vc"
        if engine == "yingmusic":
            warnings.append("YingMusic-SVC uses its own internal quality settings; diffusion steps and CFG rate are not applied.")

        job["engine_used"] = engine
        clean_vram()
        wait_for_vram(min_free_gb=3.5, timeout=30)

        vc_dir = os.path.join(stems_dir, f"{engine}_out")
        conv_vocals = run_engine_subprocess(engine, lead, cleaned_ref, vc_dir, applied_shift, opts)
        clean_vram()

        record_stage("MIXING", "Mastering track to -14 LUFS...", 85)
        out_wav = os.path.join(out_dir, f"{job_id}_final_mix.wav")
        out_mp3 = os.path.join(out_dir, f"{job_id}_final_mix.mp3")
        master_and_mix_track(conv_vocals, inst, backing, out_wav, out_mp3)

        job["status"], job["progress"] = "DONE", 100
        job["message"] = f"Conversion finished via {engine}!"
        job["elapsed_seconds"] = round(time.time() - job["start_time"], 2)
        job["outputs"] = {
            "final_mix_url": f"/api/jobs/{job_id}/download/final_mix?t={int(time.time())}",
            "vocals_url": f"/api/jobs/{job_id}/download/vocals?t={int(time.time())}",
            "original_song_url": f"/api/jobs/{job_id}/download/original?t={int(time.time())}"
        }
        job["disk_outputs"] = {"final_mix_mp3": out_mp3, "final_mix_wav": out_wav, "vocals_wav": conv_vocals, "original_song": job["song_path"]}
        save_fn(job_id)
        logger.info(f"✅ Job {job_id} successfully completed via {engine}.")

    except Exception as e:
        full_tb = traceback.format_exc()
        logger.error(f"❌ Job {job_id} failed: {e}\n{full_tb}")
        job["status"], job["progress"], job["error"] = "FAILED", 0, str(e)
        job["error_traceback"] = full_tb
        job["message"] = str(e)
        save_fn(job_id)
    finally:
        clean_vram()


def gpu_pipeline_worker(stop_event, job_queue, jobs_db, save_fn):
    """Background worker daemon thread that processes tasks from the job queue."""
    logger.info("👷 GPU Worker thread listening for incoming conversion jobs.")
    while not stop_event.is_set():
        try:
            job_id = job_queue.get(timeout=2.0)
        except Exception:
            continue
        if job_id is None:
            break
        job = jobs_db.get(job_id)
        if job:
            job["start_time"] = time.time()
            save_fn(job_id)
            process_job(job, save_fn)
        job_queue.task_done()

