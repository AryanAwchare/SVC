"""FastAPI application for VocalMorph Studio: models, job management, and routing."""
import os
import glob
import json
import uuid
import time
import queue
import shutil
import logging
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from engines.common.audio_utils import transcode_to_clean_wav, inspect_audio_container
from worker import gpu_pipeline_worker

logger = logging.getLogger("VocalMorph.App")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _load_local_env():
    """Loads environment variables from a local .env file if present."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except Exception as e:
        logger.warning(f"Failed loading .env file: {e}")


_load_local_env()

DEBUG_MODE = os.environ.get("DEBUG", "false").lower() == "true"
MAX_SONG_BYTES = int(os.environ.get("MAX_SONG_BYTES", 50 * 1024 * 1024))
MAX_SAMPLE_BYTES = int(os.environ.get("MAX_SAMPLE_BYTES", 10 * 1024 * 1024))
MAX_SONG_DURATION_SEC = float(os.environ.get("MAX_SONG_DURATION_SEC", 360))
MAX_SAMPLE_DURATION_SEC = float(os.environ.get("MAX_SAMPLE_DURATION_SEC", 60))
JOB_RETENTION_HOURS = float(os.environ.get("JOB_RETENTION_HOURS", 24))
RATE_LIMIT_PER_HOUR = int(os.environ.get("RATE_LIMIT_PER_HOUR", 10))

raw_origins = os.environ.get("CLIENT_ORIGIN", "http://localhost:3000,http://127.0.0.1:3000")
ALLOWED_ORIGINS = [o.strip() for o in raw_origins.split(",") if o.strip()]

@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_persisted_jobs()
    purge_expired_jobs()
    start_worker_daemon()
    yield
    worker_stop_event.set()


app = FastAPI(title="VocalMorph Studio API", version="3.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials="*" not in ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

job_queue: queue.Queue = queue.Queue()
jobs_db: Dict[str, Dict[str, Any]] = {}
jobs_lock = threading.Lock()
rate_limit_hits: Dict[str, List[float]] = defaultdict(list)
worker_stop_event = threading.Event()

for d in ["storage/uploads", "storage/stems", "storage/outputs", "storage/jobs", "models/presets"]:
    os.makedirs(d, exist_ok=True)


def _write_job_payload(job_id: str, payload: str):
    target = f"storage/jobs/{job_id}.json"
    tmp_path = f"{target}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp_path, target)


def save_job_state(job_id: str):
    """Atomically writes job state JSON to disk under lock."""
    with jobs_lock:
        data = jobs_db.get(job_id)
        if data is None:
            return
        payload = json.dumps(data, indent=2)
    _write_job_payload(job_id, payload)


def load_persisted_jobs():
    """Reloads persisted jobs on startup and marks interrupted runs as FAILED."""
    updated_payloads: List[tuple[str, str]] = []
    with jobs_lock:
        for path in glob.glob("storage/jobs/*.json"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                jid = data.get("job_id")
                if not jid:
                    continue
                if data.get("status") in {"QUEUED", "VALIDATING", "SEPARATING", "CONVERTING", "MIXING"}:
                    data["status"] = "FAILED"
                    data["error"] = "Server restarted while job was in progress."
                    data["message"] = data["error"]
                    updated_payloads.append((jid, json.dumps(data, indent=2)))
                jobs_db[jid] = data
            except Exception as e:
                logger.warning(f"Failed loading persisted job {path}: {e}")
    for jid, payload in updated_payloads:
        try:
            _write_job_payload(jid, payload)
        except Exception as e:
            logger.warning(f"Failed persisting recovered state for job {jid}: {e}")


def purge_job_files(job_id: str):
    """Deletes all uploaded, intermediate stem, output, and metadata files for a job."""
    for p in glob.glob(f"storage/*/{job_id}*"):
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                os.remove(p)
            except Exception as e:
                logger.warning(f"Failed removing {p}: {e}")
    shutil.rmtree(f"storage/stems/{job_id}", ignore_errors=True)


def purge_expired_jobs(now: Optional[float] = None) -> int:
    """Removes jobs older than JOB_RETENTION_HOURS."""
    if JOB_RETENTION_HOURS <= 0:
        return 0
    cutoff = (now or time.time()) - (JOB_RETENTION_HOURS * 3600)
    expired: List[str] = []
    with jobs_lock:
        for jid, j in list(jobs_db.items()):
            if j.get("status") in {"QUEUED", "VALIDATING", "SEPARATING", "CONVERTING", "MIXING"}:
                continue
            created = float(j.get("created_at") or j.get("start_time") or 0)
            if created and created < cutoff:
                expired.append(jid)
        for jid in expired:
            jobs_db.pop(jid, None)
    for jid in expired:
        purge_job_files(jid)
    return len(expired)


def discover_preset_models() -> List[Dict[str, str]]:
    """Returns preset voice models backed by actual WAV files in models/presets/."""
    presets: List[Dict[str, str]] = []
    for path in sorted(glob.glob("models/presets/*.wav")):
        pid = os.path.splitext(os.path.basename(path))[0]
        label = pid.replace("_", " ").title()
        presets.append({
            "id": pid,
            "name": f"{label} (Preset)",
            "type": "preset",
            "description": f"Pre-configured vocal reference ({os.path.basename(path)}).",
            "path": path,
        })
    return presets


class JobOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    engine: str = "seed-vc"
    semitone_shift: int = 0
    diffusion_steps: int = 60
    inference_cfg_rate: float = 0.70
    output_format: str = "mp3"
    use_dereverb: bool = False
    use_karaoke: bool = True
    separator: str = "bs-roformer"
    reference_type: str = "singing"
    use_finetune: bool = False


class JobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    engine: str = "seed-vc"
    model_id: str = "zero-shot"
    options: Optional[JobOptions] = Field(default_factory=JobOptions)


@app.get("/api/health")
def get_health():
    try:
        import torch
        avail = bool(torch.cuda.is_available())
        vram = torch.cuda.mem_get_info()[0] / (1024**3) if avail else 0.0
        gpu_name = torch.cuda.get_device_name(0) if avail else "CPU"
    except Exception:
        avail, vram, gpu_name = False, 0.0, "CPU"

    with jobs_lock:
        active = sum(
            1 for j in jobs_db.values()
            if j.get("status") in {"QUEUED", "VALIDATING", "SEPARATING", "CONVERTING", "MIXING"}
        )

    return {
        "status": "healthy",
        "gpu_available": avail,
        "gpu_name": gpu_name,
        "free_vram_gb": round(vram, 2),
        "queue_length": job_queue.qsize(),
        "active_jobs": active,
    }


@app.get("/api/models")
def list_models():
    presets = [
        {k: v for k, v in p.items() if k != "path"}
        for p in discover_preset_models()
    ]
    return {
        "engines": [
            {"id": "seed-vc", "name": "Seed-VC (Fast, Natural)", "description": "Seed-VC — Fast, natural, good for same-gender or close-range conversion."},
            {"id": "yingmusic", "name": "YingMusic-SVC (Cross-Gender)", "description": "YingMusic-SVC — Best for cross-gender and real songs; stronger timbre preservation and leakage suppression."},
            {"id": "hybrid-svc", "name": "Hybrid-SVC (DDSP + DiT)", "description": "DDSP harmonic scaffold + DiT refinement for formant-locked cross-register singing."}
        ],
        "models": [
            {"id": "zero-shot", "name": "Your Voice (Instant Zero-Shot)", "type": "zero-shot", "description": "Instant clone using your uploaded or recorded reference voice."},
            *presets,
        ]
    }


@app.post("/api/jobs")
def create_job(request: Optional[JobCreateRequest] = None):
    job_id = str(uuid.uuid4())
    raw_opts = request.options.model_dump() if request and request.options else {}
    req_engine = "seed-vc"
    if request:
        if "engine" in request.model_fields_set and request.engine:
            req_engine = str(request.engine).lower()
        elif request.options and "engine" in request.options.model_fields_set and raw_opts.get("engine"):
            req_engine = str(raw_opts.get("engine")).lower()
        elif request.engine:
            req_engine = str(request.engine).lower()

    if req_engine not in ["seed-vc", "yingmusic", "hybrid-svc"]:
        logger.warning(f"Unknown engine '{req_engine}' requested. Defaulting to 'seed-vc'.")
        req_engine = "seed-vc"

    model_id = str(request.model_id) if request and request.model_id else "zero-shot"
    preset_match = next((p for p in discover_preset_models() if p["id"] == model_id), None)
    if model_id != "zero-shot" and preset_match is None:
        raise HTTPException(400, f"Unknown or unconfigured model_id '{model_id}'.")

    out_fmt = str(raw_opts.get("output_format", "mp3")).lower()
    if out_fmt not in ("mp3", "wav"):
        out_fmt = "mp3"

    ref_type = str(raw_opts.get("reference_type", "singing")).lower()
    if ref_type not in ("singing", "speaking"):
        ref_type = "singing"

    safe_opts = {
        "engine": req_engine,
        "semitone_shift": max(-12, min(12, int(raw_opts.get("semitone_shift", 0)))),
        "diffusion_steps": max(40, min(100, int(raw_opts.get("diffusion_steps", 60)))),
        "inference_cfg_rate": max(0.1, min(1.5, float(raw_opts.get("inference_cfg_rate", 0.70)))),
        "output_format": out_fmt,
        "use_dereverb": bool(raw_opts.get("use_dereverb", False)),
        "use_karaoke": bool(raw_opts.get("use_karaoke", True)),
        "separator": str(raw_opts.get("separator", "bs-roformer")),
        "reference_type": ref_type,
        "use_finetune": bool(raw_opts.get("use_finetune", False)),
    }

    with jobs_lock:
        jobs_db[job_id] = {
            "job_id": job_id,
            "engine": req_engine,
            "model_id": model_id,
            "status": "CREATED",
            "progress": 0,
            "message": "Initialized. Ready for uploads.",
            "song_path": None,
            "sample_path": preset_match["path"] if preset_match else None,
            "options": safe_opts,
            "warnings": [],
            "applied_shift": 0,
            "engine_used": None,
            "created_at": time.time(),
            "start_time": None,
            "elapsed_seconds": 0,
            "error": None,
            "outputs": None,
            "disk_outputs": {},
        }
    save_job_state(job_id)
    return {
        "job_id": job_id,
        "engine": req_engine,
        "model_id": model_id,
        "status": "CREATED",
        "upload_song_url": f"/api/jobs/{job_id}/upload/song",
        "upload_sample_url": f"/api/jobs/{job_id}/upload/sample",
    }


@app.post("/api/jobs/{job_id}/upload/{file_type}")
async def upload_file(job_id: str, file_type: str, file: UploadFile = File(...)):
    with jobs_lock:
        job = jobs_db.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        if job.get("status") in {"QUEUED", "VALIDATING", "SEPARATING", "CONVERTING", "MIXING", "DONE"}:
            raise HTTPException(409, f"Cannot upload files while job is in status '{job.get('status')}'.")
    if file_type not in ["song", "sample"]:
        raise HTTPException(400, "file_type must be 'song' or 'sample'.")

    max_bytes = MAX_SONG_BYTES if file_type == "song" else MAX_SAMPLE_BYTES
    max_dur = MAX_SONG_DURATION_SEC if file_type == "song" else MAX_SAMPLE_DURATION_SEC

    raw_dest = f"storage/uploads/{job_id}_{file_type}_raw.tmp"
    wav_dest = f"storage/uploads/{job_id}_{file_type}.wav"
    total_read = 0

    try:
        with open(raw_dest, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > max_bytes:
                    raise HTTPException(413, f"{file_type} exceeds {max_bytes // (1024 * 1024)}MB size limit.")
                f.write(chunk)

        if total_read < 64:
            raise HTTPException(400, f"Uploaded {file_type} file is empty.")

        try:
            meta = inspect_audio_container(raw_dest)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

        if meta["duration_sec"] > max_dur:
            raise HTTPException(400, f"{file_type} duration ({meta['duration_sec']:.1f}s) exceeds {int(max_dur)}s limit.")

        try:
            transcode_to_clean_wav(raw_dest, wav_dest)
        except FileNotFoundError as e:
            raise HTTPException(503, "FFmpeg is not installed or not available on server PATH.") from e
        except RuntimeError as e:
            raise HTTPException(400, f"Invalid or undecodable audio file: {e}") from e
    finally:
        if os.path.exists(raw_dest):
            os.remove(raw_dest)

    with jobs_lock:
        job = jobs_db.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        job[f"{file_type}_path"] = wav_dest
        if job["song_path"] and job["sample_path"]:
            job["status"] = "UPLOADED"
        new_status = job["status"]
    save_job_state(job_id)
    return {"job_id": job_id, "status": new_status}


def _get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first_ip = xff.split(",")[0].strip()
        if first_ip:
            return first_ip
    xri = request.headers.get("x-real-ip", "").strip()
    if xri:
        return xri
    return request.client.host if request.client else "unknown"


@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str, request: Request, consent: Optional[bool] = Form(True)):
    if not consent:
        raise HTTPException(400, "Explicit voice ownership/authorization consent is required.")

    client_ip = _get_client_ip(request)
    now = time.time()
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(404, "Job not found.")
        job = jobs_db[job_id]
        if not job.get("song_path") or not job.get("sample_path"):
            raise HTTPException(400, "Both 'song' and 'sample' audio must be uploaded first.")
        if job.get("status") not in ("UPLOADED", "FAILED"):
            raise HTTPException(409, f"Job cannot be started from status '{job.get('status')}'.")

        recent = [t for t in rate_limit_hits[client_ip] if now - t < 3600]
        if len(recent) >= RATE_LIMIT_PER_HOUR:
            raise HTTPException(429, "Hourly job rate limit exceeded. Please try again later.")
        recent.append(now)
        rate_limit_hits[client_ip] = recent

        job["status"] = "QUEUED"
        job["error"] = None
    save_job_state(job_id)
    job_queue.put(job_id)
    return {"job_id": job_id, "status": "QUEUED"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(404, "Job not found.")
        j = dict(jobs_db[job_id])
    elapsed = (
        round(time.time() - j["start_time"], 1)
        if j.get("start_time") and j["status"] not in ["DONE", "FAILED"]
        else j.get("elapsed_seconds", 0)
    )
    opts = j.get("options", {})
    return {
        "job_id": job_id,
        "engine": j.get("engine", "seed-vc"),
        "engine_used": j.get("engine_used"),
        "model_id": j.get("model_id", "zero-shot"),
        "status": j["status"],
        "progress": j["progress"],
        "message": j["message"],
        "applied_shift": j.get("applied_shift", 0),
        "warnings": list(j.get("warnings", [])),
        "output_format": opts.get("output_format", "mp3"),
        "reference_type": opts.get("reference_type", "singing"),
        "use_finetune": opts.get("use_finetune", False),
        "elapsed_seconds": elapsed,
        "error": j.get("error"),
        "outputs": j.get("outputs"),
    }


@app.get("/api/jobs/{job_id}/debug")
def get_job_debug(job_id: str):
    if not DEBUG_MODE:
        raise HTTPException(404, "Debug endpoint is disabled.")
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(404, "Job not found.")
        return dict(jobs_db[job_id])


@app.get("/api/jobs/{job_id}/download/{kind}")
def download_file(job_id: str, kind: str, fmt: Optional[str] = None):
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(404, "Job not found.")
        job = jobs_db[job_id]
        outputs = dict(job.get("disk_outputs", {}))
        selected_fmt = (fmt or job.get("options", {}).get("output_format", "mp3")).lower()

    if selected_fmt == "wav":
        mix_entry = (outputs.get("final_mix_wav"), "audio/wav", f"{job_id}_final_mix.wav")
    else:
        mix_entry = (outputs.get("final_mix_mp3"), "audio/mpeg", f"{job_id}_final_mix.mp3")

    mapping = {
        "final_mix": mix_entry,
        "vocals": (outputs.get("vocals_wav"), "audio/wav", f"{job_id}_vocals.wav"),
        "original": (outputs.get("original_song"), "audio/wav", f"{job_id}_original.wav"),
    }
    if kind not in mapping or not mapping[kind][0] or not os.path.exists(mapping[kind][0]):
        raise HTTPException(404, "Requested audio file not found on disk.")
    path, media_t, fn = mapping[kind]
    return FileResponse(path, media_type=media_t, filename=fn)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs_db:
            raise HTTPException(404, "Job not found.")
        del jobs_db[job_id]
    purge_job_files(job_id)
    return {"job_id": job_id, "deleted": True}


worker_thread: Optional[threading.Thread] = None
cleanup_thread: Optional[threading.Thread] = None


def start_worker_daemon():
    global worker_thread, cleanup_thread
    if worker_thread is None or not worker_thread.is_alive():
        worker_thread = threading.Thread(
            target=gpu_pipeline_worker,
            args=(worker_stop_event, job_queue, jobs_db, save_job_state, jobs_lock),
            daemon=True,
        )
        worker_thread.start()
    if cleanup_thread is None or not cleanup_thread.is_alive():
        def _cleanup_loop():
            while not worker_stop_event.wait(3600):
                purge_expired_jobs()
        cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True)
        cleanup_thread.start()
    return worker_thread


if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("🚀 Starting VocalMorph Studio Server (FastAPI + Worker)...")
    print("=" * 70)

    token = os.environ.get("NGROK_AUTHTOKEN") or os.environ.get("ngrok_token")
    if token:
        try:
            from pyngrok import ngrok
            try:
                ngrok.kill()
                time.sleep(0.5)
                ngrok.set_auth_token(token)
                target_domain = os.environ.get("NGROK_DOMAIN", "").strip()
                if target_domain:
                    try:
                        tunnel = ngrok.connect(8000, domain=target_domain)
                    except Exception:
                        tunnel = ngrok.connect(8000)
                else:
                    tunnel = ngrok.connect(8000)
                print(f"🌐 PUBLIC NGROK URL: {tunnel.public_url}")
                print(f"🩺 Health check:    {tunnel.public_url}/api/health")
                print(f"📋 Models catalog:  {tunnel.public_url}/api/models")
                print("=" * 70)
            except Exception as e:
                print(f"ℹ️ Ngrok tunnel notice ({e}). Running locally.")
        except ImportError:
            pass

    host = os.environ.get("API_HOST", "0.0.0.0")
    port = int(os.environ.get("API_PORT", "8000"))
    print(f"Listening locally on http://localhost:{port}")
    uvicorn.run(app, host=host, port=port)
