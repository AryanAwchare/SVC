"""FastAPI application for VocalMorph Studio: models, job management, and routing."""
import os
import sys
import glob
import json
import uuid
import time
import queue
import logging
import threading
from typing import Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from engines.common.audio_utils import transcode_to_clean_wav
from worker import gpu_pipeline_worker

logger = logging.getLogger("VocalMorph.App")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = FastAPI(title="VocalMorph Studio API", version="3.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

job_queue: queue.Queue = queue.Queue()
jobs_db: Dict[str, Dict[str, Any]] = {}
worker_stop_event = threading.Event()

for d in ["storage/uploads", "storage/stems", "storage/outputs", "storage/jobs", "models/presets"]:
    os.makedirs(d, exist_ok=True)


def save_job_state(job_id: str):
    if job_id in jobs_db:
        with open(f"storage/jobs/{job_id}.json", "w", encoding="utf-8") as f:
            json.dump(jobs_db[job_id], f, indent=2)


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
    import torch
    avail = torch.cuda.is_available()
    vram = torch.cuda.mem_get_info()[0] / (1024**3) if avail else 0.0
    return {
        "status": "healthy", "gpu_available": avail,
        "gpu_name": torch.cuda.get_device_name(0) if avail else "CPU",
        "free_vram_gb": round(vram, 2), "queue_length": job_queue.qsize()
    }


@app.get("/api/models")
def list_models():
    return {
        "engines": [
            {"id": "seed-vc", "name": "Seed-VC (Fast, Natural)", "description": "Seed-VC — Fast, natural, good for same-gender or close-range conversion."},
            {"id": "yingmusic", "name": "YingMusic-SVC (Cross-Gender)", "description": "YingMusic-SVC — Best for cross-gender and real songs; stronger timbre preservation and leakage suppression."}
        ],
        "models": [
            {"id": "zero-shot", "name": "Your Voice (Instant Zero-Shot)", "type": "zero-shot", "description": "Instant clone using your uploaded reference voice."},
            {"id": "preset_voice_1", "name": "Preset Voice 1 (Male Pop)", "type": "preset", "description": "Pre-conditioned studio vocal timbre."},
            {"id": "preset_voice_2", "name": "Preset Voice 2 (Female Soprano)", "type": "preset", "description": "Pre-conditioned studio vocal timbre."}
        ]
    }


@app.post("/api/jobs")
def create_job(request: Optional[JobCreateRequest] = None):
    job_id = str(uuid.uuid4())
    raw_opts = request.options.model_dump() if request and request.options else {}
    req_engine = "seed-vc"
    if request:
        if raw_opts.get("engine") and raw_opts.get("engine") != "seed-vc":
            req_engine = str(raw_opts.get("engine")).lower()
        elif request.engine:
            req_engine = str(request.engine).lower()

    if req_engine not in ["seed-vc", "yingmusic"]:
        logger.warning(f"Unknown engine '{req_engine}' requested. Defaulting to 'seed-vc'.")
        req_engine = "seed-vc"

    safe_opts = {
        "engine": req_engine,
        "semitone_shift": int(raw_opts.get("semitone_shift", 0)),
        "diffusion_steps": max(40, min(100, int(raw_opts.get("diffusion_steps", 60)))),
        "inference_cfg_rate": max(0.1, min(1.5, float(raw_opts.get("inference_cfg_rate", 0.70)))),
        "output_format": str(raw_opts.get("output_format", "mp3")),
        "use_dereverb": bool(raw_opts.get("use_dereverb", False)),
        "use_karaoke": bool(raw_opts.get("use_karaoke", True)),
        "separator": str(raw_opts.get("separator", "bs-roformer")),
        "reference_type": str(raw_opts.get("reference_type", "singing")),
        "use_finetune": bool(raw_opts.get("use_finetune", False)),
    }

    jobs_db[job_id] = {
        "job_id": job_id, "engine": req_engine, "status": "CREATED", "progress": 0,
        "message": "Initialized. Ready for uploads.", "song_path": None, "sample_path": None,
        "options": safe_opts, "warnings": [], "applied_shift": 0, "engine_used": None,
        "start_time": None, "elapsed_seconds": 0, "error": None, "outputs": None, "disk_outputs": {}
    }
    save_job_state(job_id)
    return {"job_id": job_id, "engine": req_engine, "status": "CREATED"}


@app.post("/api/jobs/{job_id}/upload/{file_type}")
async def upload_file(job_id: str, file_type: str, file: UploadFile = File(...)):
    if job_id not in jobs_db: raise HTTPException(404, "Job not found.")
    if file_type not in ["song", "sample"]: raise HTTPException(400, "file_type must be 'song' or 'sample'.")

    contents = await file.read()
    raw_dest = f"storage/uploads/{job_id}_{file_type}_raw.tmp"
    wav_dest = f"storage/uploads/{job_id}_{file_type}.wav"
    with open(raw_dest, "wb") as f: f.write(contents)

    try:
        transcode_to_clean_wav(raw_dest, wav_dest)
    finally:
        if os.path.exists(raw_dest): os.remove(raw_dest)

    jobs_db[job_id][f"{file_type}_path"] = wav_dest
    if jobs_db[job_id]["song_path"] and jobs_db[job_id]["sample_path"]:
        jobs_db[job_id]["status"] = "UPLOADED"
    save_job_state(job_id)
    return {"job_id": job_id, "status": jobs_db[job_id]["status"]}


@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str, consent: Optional[bool] = Form(True)):
    if job_id not in jobs_db: raise HTTPException(404, "Job not found.")
    job = jobs_db[job_id]
    if not job.get("song_path") or not job.get("sample_path"):
        raise HTTPException(400, "Both 'song' and 'sample' audio must be uploaded first.")
    job["status"] = "QUEUED"
    save_job_state(job_id)
    job_queue.put(job_id)
    return {"job_id": job_id, "status": "QUEUED"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs_db: raise HTTPException(404, "Job not found.")
    j = jobs_db[job_id]
    elapsed = round(time.time() - j["start_time"], 1) if j.get("start_time") and j["status"] not in ["DONE", "FAILED"] else j.get("elapsed_seconds", 0)
    return {
        "job_id": job_id, "engine": j.get("engine", "seed-vc"), "engine_used": j.get("engine_used"),
        "status": j["status"], "progress": j["progress"], "message": j["message"],
        "applied_shift": j.get("applied_shift", 0), "warnings": j.get("warnings", []),
        "reference_type": j.get("options", {}).get("reference_type", "singing"),
        "use_finetune": j.get("options", {}).get("use_finetune", False),
        "elapsed_seconds": elapsed, "error": j.get("error"), "outputs": j.get("outputs")
    }


@app.get("/api/jobs/{job_id}/debug")
def get_job_debug(job_id: str):
    if job_id not in jobs_db: raise HTTPException(404, "Job not found.")
    return jobs_db[job_id]


@app.get("/api/jobs/{job_id}/download/{kind}")
def download_file(job_id: str, kind: str):
    if job_id not in jobs_db: raise HTTPException(404, "Job not found.")
    outputs = jobs_db[job_id].get("disk_outputs", {})
    mapping = {
        "final_mix": (outputs.get("final_mix_mp3"), "audio/mpeg", f"{job_id}_final_mix.mp3"),
        "vocals": (outputs.get("vocals_wav"), "audio/wav", f"{job_id}_vocals.wav"),
        "original": (outputs.get("original_song"), "audio/wav", f"{job_id}_original.wav"),
    }
    if kind not in mapping or not mapping[kind][0] or not os.path.exists(mapping[kind][0]):
        raise HTTPException(404, "Requested audio file not found on disk.")
    path, media_t, fn = mapping[kind]
    return FileResponse(path, media_type=media_t, filename=fn)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if job_id not in jobs_db: raise HTTPException(404, "Job not found.")
    for p in glob.glob(f"storage/*/{job_id}*"):
        try: os.remove(p)
        except Exception: pass
    del jobs_db[job_id]
    return {"job_id": job_id, "deleted": True}


worker_thread: Optional[threading.Thread] = None


def start_worker_daemon():
    global worker_thread
    if worker_thread is None or not worker_thread.is_alive():
        worker_thread = threading.Thread(target=gpu_pipeline_worker, args=(worker_stop_event, job_queue, jobs_db, save_job_state), daemon=True)
        worker_thread.start()
    return worker_thread


@app.on_event("startup")
def on_startup():
    start_worker_daemon()


if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("🚀 Starting VocalMorph Studio Server (FastAPI + Worker)...")
    print("=" * 70)

    # Connect ngrok tunnel if available
    token = (
        os.environ.get("NGROK_AUTHTOKEN")
        or os.environ.get("ngrok_token")
        or "3LDs1XFBKCDv5EvwjAfVPwJaJcv_2EutLASeNGyD84uchynqe"
    )
    if token:
        try:
            from pyngrok import ngrok
            try:
                ngrok.kill()
                time.sleep(0.5)
                ngrok.set_auth_token(token)
                target_domain = os.environ.get("NGROK_DOMAIN", "pod-plywood-hurled.ngrok-free.dev")
                try:
                    tunnel = ngrok.connect(8000, domain=target_domain)
                except Exception:
                    tunnel = ngrok.connect(8000)
                print(f"🌐 PUBLIC NGROK URL: {tunnel.public_url}")
                print(f"🩺 Health check:    {tunnel.public_url}/api/health")
                print(f"📋 Models catalog:  {tunnel.public_url}/api/models")
                print("=" * 70)
            except Exception as e:
                print(f"ℹ️ Ngrok tunnel notice ({e}). Running locally.")
        except ImportError:
            pass

    print("Listening locally on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
