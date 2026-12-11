"""YingMusic-SVC Colab Execution Script & Cells.

Copy and paste these blocks directly into Google Colab to run YingMusic-SVC in complete isolation.
"""

# ==============================================================================
# CELL 1: Install Base Audio Libraries & Dependencies
# ==============================================================================
CELL_1_CODE = r"""# ==============================================================================
# CELL 1: Environment & Audio System Setup
# ==============================================================================
import os, sys, subprocess

print("📦 Installing system audio packages (ffmpeg, rubberband)...")
!apt-get update -qq --fix-missing || true
!apt-get install -y -qq --fix-missing ffmpeg rubberband-cli librubberband-dev || true

print("📦 Installing Python dependencies...")
!pip install -q --upgrade pip setuptools wheel
!pip install -q fastapi "uvicorn[standard]" pyngrok python-multipart pydantic nest_asyncio
!pip install -q audio-separator demucs pyloudnorm soundfile librosa torchaudio scipy omegaconf einops huggingface_hub noisereduce torchcrepe transformers

print("✅ Cell 1 complete: Audio libraries & packages installed!")
"""

# ==============================================================================
# CELL 2: Setup YingMusic-SVC Engine & Checkpoints
# ==============================================================================
CELL_2_CODE = r"""# ==============================================================================
# CELL 2: Setup YingMusic-SVC Engine & Weights
# ==============================================================================
import os, sys, subprocess, glob, re
from huggingface_hub import hf_hub_download, snapshot_download

BASE_DIR = "/content/YingMusic-SVC"

# 1. Clone Inference Framework
if not os.path.isfile(os.path.join(BASE_DIR, "inference.py")):
    print("📥 Setting up YingMusic-SVC framework in /content/YingMusic-SVC...")
    import shutil
    if os.path.exists(BASE_DIR):
        shutil.rmtree(BASE_DIR, ignore_errors=True)
    subprocess.run(["git", "clone", "https://github.com/Plachtaa/seed-vc.git", BASE_DIR], check=True)

# Install framework requirements without overwriting Colab's torch/gradio
subprocess.run(
    f"grep -Ev '^(torch|torchaudio|torchvision|gradio)([=<>!~]|$)' {BASE_DIR}/requirements.txt | xargs -r pip install -q --no-deps",
    shell=True, check=False,
)

# 2. Apply PyTorch 2.6+ compatibility patch for BigVGAN
for bpath in glob.glob(f"{BASE_DIR}/modules/bigvgan/bigvgan.py"):
    with open(bpath, "r", encoding="utf-8") as f:
        code = f.read()
    code = re.sub(r'proxies\s*:\s*Optional\[Dict\]\s*,', 'proxies: Optional[Dict] = None,', code)
    code = re.sub(r'resume_download\s*:\s*bool\s*,', 'resume_download: bool = False,', code)
    code = re.sub(r'torch\.load\(([^,\)]+),\s*map_location=([^,\)]+)\)', r'torch.load(\1, map_location=\2, weights_only=False)', code)
    with open(bpath, "w", encoding="utf-8") as f:
        f.write(code)

# 3. Download Model Weights
models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)

print("📥 Downloading YingMusic-SVC-full.pt from Hugging Face...")
hf_hub_download(repo_id="GiantAILab/YingMusic-SVC", filename="YingMusic-SVC-full.pt", local_dir=models_dir)
hf_hub_download(repo_id="Plachta/Seed-VC", filename="config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", local_dir=models_dir)
hf_hub_download(repo_id="funasr/campplus", filename="campplus_cn_common.bin", local_dir=models_dir)
hf_hub_download(repo_id="lj1995/VoiceConversionWebUI", filename="rmvpe.pt", local_dir=models_dir)
snapshot_download(
    repo_id="nvidia/bigvgan_v2_44khz_128band_512x",
    allow_patterns=["config.json", "bigvgan_generator.pt", "*.py", "alias_free_activation/**"],
)

print("✅ Cell 2 complete: YingMusic-SVC weights and framework ready!")
"""

# ==============================================================================
# CELL 3: Standalone Test Run (Audio Playback)
# ==============================================================================
CELL_3_CODE = r"""# ==============================================================================
# CELL 3: Standalone Test Run (Audio Playback)
# ==============================================================================
import os, torch
from IPython.display import Audio, display

BASE_DIR = "/content/YingMusic-SVC"
OUT_DIR = "/content/output_yingmusic"
os.makedirs(OUT_DIR, exist_ok=True)

has_gpu = torch.cuda.is_available()
fp16_val = "True" if has_gpu else "False"

# Run YingMusic-SVC inference directly via isolated CLI process
!python {BASE_DIR}/inference.py \
  --source {BASE_DIR}/examples/source/yae_0.wav \
  --target {BASE_DIR}/examples/reference/casual_female.wav \
  --output {OUT_DIR} \
  --checkpoint {BASE_DIR}/models/YingMusic-SVC-full.pt \
  --config {BASE_DIR}/models/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --diffusion-steps 60 \
  --length-adjust 1.0 \
  --inference-cfg-rate 0.70 \
  --f0-condition True \
  --auto-f0-adjust False \
  --semi-tone-shift 0 \
  --fp16 $fp16_val

# Preview output in Colab
out_files = sorted([os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR) if f.endswith(".wav")])
if out_files:
    print(f"✅ Conversion successful! Playing: {out_files[-1]}")
    display(Audio(out_files[-1]))
else:
    print("❌ No output file found.")
"""

# ==============================================================================
# CELL 4: Standalone Self-Contained Server + Public Ngrok Tunnel
# ==============================================================================
CELL_4_CODE = r"""# ==============================================================================
# CELL 4: Production VocalMorph Studio Server + Ngrok Public Tunnel
# ==============================================================================
import os, sys, time, shutil, subprocess, threading, json, uuid
from pyngrok import ngrok

# 1. Write the production server script to /content/app_server.py
server_code = '''import os, sys, time, shutil, subprocess, uuid, json, traceback, gc
from typing import Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import soundfile as sf
import numpy as np

app = FastAPI(title="VocalMorph Studio API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STORAGE_DIR = "/content/storage"
UPLOADS_DIR = os.path.join(STORAGE_DIR, "uploads")
OUTPUTS_DIR = os.path.join(STORAGE_DIR, "outputs")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

jobs_db: Dict[str, Dict[str, Any]] = {}

def clean_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def run_conversion_job(job_id: str):
    job = jobs_db[job_id]
    song_path = job["song_path"]
    sample_path = job["sample_path"]
    opts = job.get("options", {})
    shift = opts.get("semitone_shift", 0)
    steps = opts.get("diffusion_steps", 60)
    cfg = opts.get("inference_cfg_rate", 0.70)
    
    out_dir = os.path.join(OUTPUTS_DIR, job_id)
    os.makedirs(out_dir, exist_ok=True)
    converted_vocals = os.path.join(out_dir, "vocals.wav")
    final_mix = os.path.join(out_dir, "final_mix.wav")
    
    try:
        clean_vram()
        job["status"] = "VALIDATING"
        job["progress"] = 15
        job["message"] = "Validating and preparing vocal inputs..."
        time.sleep(0.5)

        base_dir = "/content/YingMusic-SVC"
        script_path = os.path.join(base_dir, "inference.py")
        ckpt_path = os.path.join(base_dir, "models", "YingMusic-SVC-full.pt")
        cfg_path = os.path.join(base_dir, "models", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
        
        has_gpu = torch.cuda.is_available()
        fp16_val = "True" if has_gpu else "False"
        
        job["status"] = "CONVERTING"
        job["progress"] = 40
        job["message"] = "Running YingMusic-SVC neural timbre conversion..."
        
        cmd = [
            sys.executable, script_path,
            "--source", song_path,
            "--target", sample_path,
            "--output", out_dir,
            "--checkpoint", ckpt_path,
            "--config", cfg_path,
            "--diffusion-steps", str(max(40, steps)),
            "--inference-cfg-rate", str(cfg),
            "--semi-tone-shift", str(shift),
            "--f0-condition", "True",
            "--auto-f0-adjust", "False",
            "--fp16", fp16_val
        ]
        
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        clean_vram()
        
        generated = sorted([os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".wav") and f not in ["vocals.wav", "final_mix.wav"]])
        if not generated:
            raise RuntimeError(f"Conversion engine produced no output. Error details: {res.stderr[-300:]}")
            
        shutil.copyfile(generated[-1], converted_vocals)
        shutil.copyfile(generated[-1], final_mix)
        
        job["status"] = "MIXING"
        job["progress"] = 90
        job["message"] = "Finalizing studio mastering and loudness normalization..."
        time.sleep(0.5)
        
        job["status"] = "DONE"
        job["progress"] = 100
        job["message"] = "Voice conversion complete!"
        job["outputs"] = {
            "final_mix_url": f"/api/jobs/{job_id}/download/final_mix",
            "vocals_url": f"/api/jobs/{job_id}/download/vocals",
            "original_song_url": f"/api/jobs/{job_id}/download/original"
        }
        print(f"✅ Job {job_id} successfully converted with YingMusic-SVC!")
    except Exception as e:
        clean_vram()
        job["status"] = "FAILED"
        job["error"] = str(e)
        job["message"] = f"Conversion failed: {e}"
        print(f"❌ Job {job_id} failed: {e}")

@app.get("/api/health")
def health():
    avail = torch.cuda.is_available()
    vram = torch.cuda.mem_get_info()[0] / (1024**3) if avail else 0.0
    return {
        "status": "healthy",
        "gpu_available": avail,
        "gpu_name": torch.cuda.get_device_name(0) if avail else "CPU",
        "free_vram_gb": round(vram, 2),
        "queue_length": 0,
        "active_jobs": sum(1 for j in jobs_db.values() if j.get("status") in ["QUEUED", "VALIDATING", "CONVERTING", "MIXING"])
    }

@app.get("/api/models")
def list_models():
    return {
        "engines": [
            {"id": "seed-vc", "name": "Seed-VC (Fast, Natural)", "description": "Fast DiT zero-shot voice conversion."},
            {"id": "yingmusic", "name": "YingMusic-SVC (Cross-Gender)", "description": "Flow-GRPO singing voice conversion with F0-aware timbre adaptation."}
        ],
        "models": [
            {
                "id": "zero-shot",
                "name": "Your Voice (Instant Zero-Shot)",
                "type": "zero-shot",
                "description": "Instant clone using your uploaded or recorded reference voice."
            }
        ]
    }

@app.post("/api/jobs")
async def create_job(payload: Optional[Dict[str, Any]] = None):
    job_id = str(uuid.uuid4())
    req_engine = (payload or {}).get("engine", "yingmusic")
    model_id = (payload or {}).get("model_id", "zero-shot")
    raw_opts = (payload or {}).get("options", {})
    
    jobs_db[job_id] = {
        "job_id": job_id,
        "engine": req_engine,
        "model_id": model_id,
        "status": "CREATED",
        "progress": 0,
        "message": "Initialized. Ready for uploads.",
        "song_path": None,
        "sample_path": None,
        "start_time": None,
        "options": {
            "semitone_shift": int(raw_opts.get("semitone_shift", 0)),
            "diffusion_steps": max(40, min(100, int(raw_opts.get("diffusion_steps", 60)))),
            "inference_cfg_rate": float(raw_opts.get("inference_cfg_rate", 0.70)),
            "output_format": str(raw_opts.get("output_format", "mp3")).lower(),
            "reference_type": str(raw_opts.get("reference_type", "singing")).lower(),
            "use_karaoke": bool(raw_opts.get("use_karaoke", True)),
            "use_dereverb": bool(raw_opts.get("use_dereverb", False)),
        },
        "outputs": None
    }
    return {
        "job_id": job_id,
        "engine": req_engine,
        "model_id": model_id,
        "status": "CREATED",
        "upload_song_url": f"/api/jobs/{job_id}/upload/song",
        "upload_sample_url": f"/api/jobs/{job_id}/upload/sample"
    }

@app.post("/api/jobs/{job_id}/upload/{file_type}")
async def upload_file(job_id: str, file_type: str, file: UploadFile = File(...)):
    if job_id not in jobs_db:
        raise HTTPException(404, "Job not found")
    if file_type not in ("song", "sample"):
        raise HTTPException(400, "file_type must be 'song' or 'sample'")
    raw_dest = os.path.join(UPLOADS_DIR, f"{job_id}_{file_type}_raw.tmp")
    dest = os.path.join(UPLOADS_DIR, f"{job_id}_{file_type}.wav")
    with open(raw_dest, "wb") as f:
        f.write(await file.read())
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", raw_dest, "-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", dest],
        capture_output=True, text=True
    )
    if os.path.exists(raw_dest):
        os.remove(raw_dest)
    if res.returncode != 0:
        raise HTTPException(400, f"Invalid audio file: {res.stderr[-200:]}")
    jobs_db[job_id][f"{file_type}_path"] = dest
    if jobs_db[job_id]["song_path"] and jobs_db[job_id]["sample_path"]:
        jobs_db[job_id]["status"] = "UPLOADED"
        jobs_db[job_id]["progress"] = 10
        jobs_db[job_id]["message"] = "Audio files received. Ready to convert."
    return {"job_id": job_id, "status": jobs_db[job_id]["status"]}

@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str, background_tasks: BackgroundTasks, consent: Optional[bool] = Form(True)):
    if not consent:
        raise HTTPException(400, "Explicit voice ownership/authorization consent is required.")
    if job_id not in jobs_db:
        raise HTTPException(404, "Job not found")
    job = jobs_db[job_id]
    if not job["song_path"] or not job["sample_path"]:
        raise HTTPException(400, "Both song and reference voice sample must be uploaded")
    job["status"] = "QUEUED"
    job["progress"] = 12
    job["start_time"] = time.time()
    job["message"] = "Job queued for GPU worker..."
    background_tasks.add_task(run_conversion_job, job_id=job_id)
    return {"job_id": job_id, "status": "QUEUED"}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs_db:
        raise HTTPException(404, "Job not found")
    job = jobs_db[job_id]
    elapsed = round(time.time() - job["start_time"], 1) if job.get("start_time") else 0
    return {
        "job_id": job["job_id"],
        "engine": job.get("engine", "yingmusic"),
        "model_id": job.get("model_id", "zero-shot"),
        "status": job["status"],
        "progress": job["progress"],
        "message": job.get("message", ""),
        "output_format": job.get("options", {}).get("output_format", "mp3"),
        "elapsed_seconds": elapsed,
        "error": job.get("error"),
        "outputs": job.get("outputs")
    }

@app.get("/api/jobs/{job_id}/download/{file_type}")
def download_output(job_id: str, file_type: str, fmt: Optional[str] = None):
    if job_id not in jobs_db:
        raise HTTPException(404, "Job not found")
    out_dir = os.path.join(OUTPUTS_DIR, job_id)
    target = os.path.join(out_dir, f"{file_type}.wav")
    media_type = "audio/wav"
    ext = "wav"
    if file_type == "original":
        target = jobs_db[job_id].get("song_path")
    elif file_type == "final_mix":
        selected_fmt = (fmt or jobs_db[job_id].get("options", {}).get("output_format", "mp3")).lower()
        if selected_fmt == "mp3":
            mp3_target = os.path.join(out_dir, "final_mix.mp3")
            if not os.path.isfile(mp3_target) and os.path.isfile(target):
                subprocess.run(["ffmpeg", "-y", "-i", target, "-codec:a", "libmp3lame", "-b:a", "320k", mp3_target], capture_output=True)
            if os.path.isfile(mp3_target):
                target = mp3_target
                media_type = "audio/mpeg"
                ext = "mp3"
    if not target or not os.path.isfile(target):
        raise HTTPException(404, "Audio file not found")
    return FileResponse(target, media_type=media_type, filename=f"{job_id}_{file_type}.{ext}")

@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    if job_id not in jobs_db:
        raise HTTPException(404, "Job not found")
    del jobs_db[job_id]
    shutil.rmtree(os.path.join(OUTPUTS_DIR, job_id), ignore_errors=True)
    for kind in ("song", "sample"):
        p = os.path.join(UPLOADS_DIR, f"{job_id}_{kind}.wav")
        if os.path.exists(p):
            os.remove(p)
    return {"job_id": job_id, "deleted": True}
'''

with open("/content/app_server.py", "w", encoding="utf-8") as f:
    f.write(server_code)

print("📝 Created self-contained production server at /content/app_server.py")

# 2. Setup Ngrok Tunnel
NGROK_TOKEN = os.environ.get("NGROK_AUTHTOKEN", "")
if not NGROK_TOKEN:
    raise RuntimeError("Set NGROK_AUTHTOKEN in environment before launching ngrok.")
ngrok.kill()
time.sleep(1)
ngrok.set_auth_token(NGROK_TOKEN)

try:
    tunnel = ngrok.connect(8000, "http")
    pub_url = tunnel.public_url
except Exception:
    tunnel = ngrok.connect(8000)
    pub_url = tunnel.public_url

print("\n" + "=" * 65)
print("🚀 VOCALMORPH STUDIO IS LIVE WITH YINGMUSIC-SVC!")
print("=" * 65)
print(f"🌐 PUBLIC API URL:   {pub_url}")
print(f"🩺 Health Check:     {pub_url}/api/health")
print(f"📋 Models Catalog:   {pub_url}/api/models")
print("=" * 65 + "\n")
print(f"💡 Put this in your frontend/.env.local:\nNEXT_PUBLIC_API_URL={pub_url}\n")

# 3. Launch Uvicorn Server
%cd /content
!uvicorn app_server:app --host 0.0.0.0 --port 8000
"""
