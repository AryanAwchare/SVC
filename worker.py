"""Orchestrator worker running isolated engine subprocesses and studio DSP."""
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
    optimize_register_and_key_shift, pitch_shift_rubberband, master_and_mix_track,
    split_audio_at_silence, stitch_chunk_files
)

logger = logging.getLogger("VocalMorph.Worker")


def _clean_subdir(path: str):
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)


def run_separation_subprocess(
    song_path: str,
    out_dir: str,
    use_karaoke: bool = True,
    use_dereverb: bool = False
) -> Tuple[str, str, Optional[str]]:
    """Runs audio separation in isolated subprocesses to keep worker memory clean."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(song_path))[0]
    out_vocals = os.path.join(out_dir, f"{base}_vocals.wav")
    out_inst = os.path.join(out_dir, f"{base}_instrumental.wav")

    # Try BS-Roformer via audio-separator CLI, fallback to Demucs FT
    try:
        sep_dir = os.path.join(out_dir, "_sep")
        _clean_subdir(sep_dir)
        cmd = [
            "audio-separator", song_path,
            "--model_filename", "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "--output_dir", sep_dir, "--output_format", "WAV"
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=900)
        for f in sorted(os.listdir(sep_dir)):
            fp = os.path.join(sep_dir, f)
            if "vocal" in f.lower() and not os.path.isfile(out_vocals):
                shutil.copy2(fp, out_vocals)
            elif "instrumental" in f.lower() and not os.path.isfile(out_inst):
                shutil.copy2(fp, out_inst)
        if not (os.path.isfile(out_vocals) and os.path.getsize(out_vocals) > 100
                and os.path.isfile(out_inst) and os.path.getsize(out_inst) > 100):
            raise RuntimeError("audio-separator did not emit expected vocal/instrumental stems.")
    except Exception as e:
        logger.warning(f"Audio-separator failed ({e}), falling back to Demucs FT...")
        cmd = ["demucs", "--two-stems=vocals", "-n", "htdemucs_ft", "-o", out_dir, song_path]
        subprocess.run(cmd, check=True, timeout=600)
        shutil.copy2(os.path.join(out_dir, "htdemucs_ft", base, "vocals.wav"), out_vocals)
        shutil.copy2(os.path.join(out_dir, "htdemucs_ft", base, "no_vocals.wav"), out_inst)

    backing: Optional[str] = None
    if use_karaoke:
        try:
            k_dir = os.path.join(out_dir, "_k")
            _clean_subdir(k_dir)
            cmd = [
                "audio-separator", out_vocals,
                "--model_filename", "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                "--output_dir", k_dir, "--output_format", "WAV"
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            lead_tmp = os.path.join(out_dir, f"{base}_lead.wav")
            backing_stable = os.path.join(out_dir, f"{base}_backing.wav")
            for f in sorted(os.listdir(k_dir)):
                fp = os.path.join(k_dir, f)
                fl = f.lower()
                if ("lead" in fl or "vocals" in fl) and not os.path.isfile(lead_tmp):
                    shutil.copy2(fp, lead_tmp)
                elif ("instrumental" in fl or "backing" in fl) and not os.path.isfile(backing_stable):
                    shutil.copy2(fp, backing_stable)
            if os.path.isfile(lead_tmp):
                shutil.move(lead_tmp, out_vocals)
            if os.path.isfile(backing_stable):
                backing = backing_stable
        except Exception as e:
            logger.info(f"Karaoke split skipped: {e}")

    if use_dereverb:
        try:
            dr_dir = os.path.join(out_dir, "_dereverb")
            _clean_subdir(dr_dir)
            cmd = [
                "audio-separator", out_vocals,
                "--model_filename", "UVR-DeEcho-DeReverb.pth",
                "--output_dir", dr_dir, "--output_format", "WAV"
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            for f in sorted(os.listdir(dr_dir)):
                fp = os.path.join(dr_dir, f)
                if "no reverb" in f.lower() or "dry" in f.lower():
                    shutil.copy2(fp, out_vocals)
                    break
        except Exception as e:
            logger.info(f"De-reverb step skipped: {e}")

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
    elif engine == "hybrid-svc":
        steps = max(40, min(100, int(opts.get("diffusion_steps", 60))))
        cfg = max(0.1, min(1.5, float(opts.get("inference_cfg_rate", 0.70))))
        cmd = [
            sys.executable, "-m", "engines.hybrid_svc.runner",
            "--vocals", os.path.abspath(vocals_path),
            "--ref", os.path.abspath(ref_path),
            "--output", os.path.abspath(out_dir),
            "--shift", str(shift),
            "--steps", str(steps),
            "--cfg", str(cfg),
        ]
        ckpt_override = opts.get("checkpoint_override")
        if ckpt_override and os.path.isfile(str(ckpt_override)):
            cmd.extend(["--checkpoint", os.path.abspath(str(ckpt_override))])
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
        ckpt_override = opts.get("checkpoint_override")
        if ckpt_override and os.path.isfile(str(ckpt_override)):
            cmd.extend(["--checkpoint", os.path.abspath(str(ckpt_override))])

    logger.info(f"[Worker Subprocess]: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "Subprocess failed")[-800:].strip()
        if engine == "yingmusic":
            raise RuntimeError(f"YingMusic-SVC conversion failed. Try Seed-VC as a fallback. Detail: {err}")
        raise RuntimeError(f"{engine} conversion failed: {err}")

    for line in res.stdout.splitlines():
        if line.startswith("OUTPUT_FILE="):
            fpath = line.split("=", 1)[1].strip()
            if os.path.isfile(fpath):
                return fpath

    wavs = [
        os.path.join(out_dir, f) for f in os.listdir(out_dir)
        if f.endswith(".wav") and not f.startswith("cleaned_ref") and f != "ddsp_scaffold.wav"
    ]
    if not wavs:
        raise RuntimeError(f"Engine '{engine}' finished but produced no audio output.")
    return sorted(wavs, key=os.path.getmtime)[-1]


def run_chunked_engine(engine: str, vocals_path: str, ref_path: str, out_dir: str, shift: int, opts: Dict[str, Any]) -> str:
    """Splits tracks > 25s at quiet phrase boundaries, converts chunks, and crossfades."""
    try:
        import soundfile as sf
        dur = sf.info(vocals_path).duration
    except Exception:
        dur = 0.0

    if dur <= 25.0:
        return run_engine_subprocess(engine, vocals_path, ref_path, out_dir, shift, opts)

    chunks_in_dir = os.path.join(out_dir, "_chunks_in")
    _clean_subdir(chunks_in_dir)
    segments = split_audio_at_silence(vocals_path, chunks_in_dir, min_chunk_sec=10.0, max_chunk_sec=24.0, overlap_sec=0.75)
    if len(segments) <= 1:
        return run_engine_subprocess(engine, vocals_path, ref_path, out_dir, shift, opts)

    converted_chunks = []
    expected_lengths = []
    for idx, (chunk_path, s_idx, e_idx) in enumerate(segments):
        c_out_dir = os.path.join(out_dir, f"_chunk_{idx:03d}")
        _clean_subdir(c_out_dir)
        converted_chunks.append(run_engine_subprocess(engine, chunk_path, ref_path, c_out_dir, shift, opts))
        expected_lengths.append(e_idx - s_idx)
        clean_vram()

    stitched_out = os.path.join(out_dir, "stitched_converted.wav")
    return stitch_chunk_files(converted_chunks, stitched_out, overlap_sec=0.75, expected_lengths=expected_lengths)


def process_job(job: Dict[str, Any], save_fn, lock=None):
    """Executes full pipeline for a single queued job."""
    job_id = job["job_id"]
    opts = dict(job.get("options", {}))
    stems_dir = f"storage/stems/{job_id}"
    out_dir = "storage/outputs"
    os.makedirs(stems_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    timings: Dict[str, float] = {}

    def mutate(updates: Dict[str, Any]):
        if lock:
            with lock:
                job.update(updates)
        else:
            job.update(updates)
        save_fn(job_id)

    def record_stage(st: str, msg: str, prg: int):
        mutate({"status": st, "message": msg, "progress": prg})

    try:
        t0 = time.time()
        record_stage("VALIDATING", "Preparing reference voice...", 5)
        cleaned_ref = os.path.join(stems_dir, "cleaned_ref.wav")
        _, stats = prepare_reference_voice(job["sample_path"], cleaned_ref)
        timings["validate_sec"] = round(time.time() - t0, 2)
        mutate({"ref_stats": stats})

        t1 = time.time()
        record_stage("SEPARATING", "Running stem separation...", 25)
        lead, inst, backing = run_separation_subprocess(
            job["song_path"], stems_dir,
            use_karaoke=bool(opts.get("use_karaoke", True)),
            use_dereverb=bool(opts.get("use_dereverb", False))
        )
        timings["separate_sec"] = round(time.time() - t1, 2)
        clean_vram()

        t2 = time.time()
        record_stage("CONVERTING", "Calculating key shift & running voice synthesis...", 50)
        ref_type = str(opts.get("reference_type", "singing"))
        applied_shift, inst_shift, warnings = optimize_register_and_key_shift(
            lead, cleaned_ref, int(opts.get("semitone_shift", 0)), ref_type
        )

        if inst_shift != 0:
            shifted_inst = os.path.join(stems_dir, "inst_shifted.wav")
            if pitch_shift_rubberband(inst, shifted_inst, inst_shift):
                if backing and os.path.isfile(backing):
                    shifted_backing = os.path.join(stems_dir, "backing_shifted.wav")
                    if pitch_shift_rubberband(backing, shifted_backing, inst_shift):
                        inst = shifted_inst
                        backing = shifted_backing
                    else:
                        warnings.append("Backing vocal pitch shift failed; keeping accompaniment in original key.")
                        inst_shift = 0
                        applied_shift = 0
                else:
                    inst = shifted_inst
            else:
                inst_shift = 0
                applied_shift = 0

        engine = str(opts.get("engine", "seed-vc")).lower()
        if engine not in ["seed-vc", "yingmusic", "hybrid-svc"]:
            warnings.append(f"Unknown engine '{engine}'. Falling back to seed-vc.")
            engine = "seed-vc"
        if engine == "yingmusic":
            warnings.append("YingMusic-SVC uses its own internal quality settings; diffusion steps and CFG rate are not applied.")

        mutate({
            "applied_shift": applied_shift,
            "warnings": warnings,
            "engine_used": engine,
        })
        clean_vram()
        wait_for_vram(min_free_gb=3.5, timeout=30)

        vc_dir = os.path.join(stems_dir, f"{engine}_out")
        conv_vocals = run_chunked_engine(engine, lead, cleaned_ref, vc_dir, applied_shift, opts)
        timings["convert_sec"] = round(time.time() - t2, 2)
        clean_vram()

        t3 = time.time()
        record_stage("MIXING", "Mastering track to -14 LUFS...", 85)
        out_wav = os.path.join(out_dir, f"{job_id}_final_mix.wav")
        out_mp3 = os.path.join(out_dir, f"{job_id}_final_mix.mp3")
        master_and_mix_track(conv_vocals, inst, backing, out_wav, out_mp3, original_lead_path=lead)
        timings["mix_sec"] = round(time.time() - t3, 2)

        ts = int(time.time())
        mutate({
            "status": "DONE",
            "progress": 100,
            "message": f"Conversion finished via {engine}!",
            "elapsed_seconds": round(time.time() - (job.get("start_time") or time.time()), 2),
            "telemetry": {"stage_timings": timings, "inst_shift": inst_shift, "seed": 42},
            "outputs": {
                "final_mix_url": f"/api/jobs/{job_id}/download/final_mix?t={ts}",
                "vocals_url": f"/api/jobs/{job_id}/download/vocals?t={ts}",
                "original_song_url": f"/api/jobs/{job_id}/download/original?t={ts}",
            },
            "disk_outputs": {
                "final_mix_mp3": out_mp3,
                "final_mix_wav": out_wav,
                "vocals_wav": conv_vocals,
                "original_song": job["song_path"],
            },
        })
        logger.info(f"✅ Job {job_id} successfully completed via {engine}.")

    except Exception as e:
        full_tb = traceback.format_exc()
        logger.error(f"❌ Job {job_id} failed: {e}\n{full_tb}")
        mutate({
            "status": "FAILED",
            "progress": 0,
            "error": str(e),
            "error_traceback": full_tb,
            "message": str(e),
            "telemetry": {"stage_timings": timings},
        })
    finally:
        clean_vram()


def gpu_pipeline_worker(stop_event, job_queue, jobs_db, save_fn, lock=None):
    """Background worker daemon thread that processes tasks from the job queue."""
    logger.info("👷 GPU Worker thread listening for incoming conversion jobs.")
    while not stop_event.is_set():
        try:
            job_id = job_queue.get(timeout=2.0)
        except Exception:
            continue
        if job_id is None:
            break
        if lock:
            with lock:
                job = jobs_db.get(job_id)
                if job:
                    job["start_time"] = time.time()
        else:
            job = jobs_db.get(job_id)
            if job:
                job["start_time"] = time.time()
        if job:
            save_fn(job_id)
            process_job(job, save_fn, lock=lock)
        job_queue.task_done()
