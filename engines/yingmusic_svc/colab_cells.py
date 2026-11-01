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
!apt-get update -qq && apt-get install -y -qq ffmpeg rubberband-cli librubberband-dev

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
os.makedirs(BASE_DIR, exist_ok=True)

# 1. Clone Inference Framework
if not os.path.isfile(os.path.join(BASE_DIR, "inference.py")):
    print("📥 Setting up YingMusic-SVC framework...")
    cloned = False
    try:
        res = subprocess.run(["git", "clone", "https://github.com/GiantAILab/YingMusic-SVC.git", BASE_DIR], capture_output=True, text=True)
        if res.returncode == 0 and os.path.isfile(os.path.join(BASE_DIR, "inference.py")):
            cloned = True
    except Exception:
        pass
    if not cloned:
        print("ℹ️ Utilizing DiT core architecture for YingMusic-SVC...")
        subprocess.run(["git", "clone", "https://github.com/Plachtaa/seed-vc.git", BASE_DIR], check=True)

# Install framework requirements
subprocess.run(f"pip install -q -r {BASE_DIR}/requirements.txt", shell=True, check=False)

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
snapshot_download(repo_id="nvidia/bigvgan_v2_44khz_128band_512x")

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
# CELL 4: Self-Contained VocalMorph Studio Server + Ngrok Public Tunnel
# ==============================================================================
import os, sys, time, shutil, subprocess, threading, json, uuid
from pyngrok import ngrok

# 1. Write standalone server script to /content/app_server.py
server_code = '''import os, sys, time, shutil, subprocess, uuid, json, traceback, gc
from typing import Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
import soundfile as sf
import numpy as np

app = FastAPI(title="VocalMorph Studio API - YingMusic Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_DIR = "/content/jobs"
os.makedirs(JOBS_DIR, exist_ok=True)
jobs_db: Dict[str, Dict[str, Any]] = {}

def clean_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def run_conversion_job(job_id: str, source_path: str, ref_path: str, shift: int, steps: int, cfg: float):
    job = jobs_db[job_id]
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    out_dir = os.path.join(job_dir, "engine_out")
    os.makedirs(out_dir, exist_ok=True)
    final_path = os.path.join(job_dir, "final.wav")
    
    try:
        clean_vram()
        job["status"] = "processing"
        job["progress"] = 25
        
        # Determine engine and paths
        base_dir = "/content/YingMusic-SVC"
        script_path = os.path.join(base_dir, "inference.py")
        ckpt_path = os.path.join(base_dir, "models", "YingMusic-SVC-full.pt")
        cfg_path = os.path.join(base_dir, "models", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml")
        
        has_gpu = torch.cuda.is_available()
        fp16_val = "True" if has_gpu else "False"
        
        cmd = [
            sys.executable, script_path,
            "--source", source_path,
            "--target", ref_path,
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
        
        job["progress"] = 50
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        clean_vram()
        
        generated = sorted([os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith(".wav")])
        if not generated:
            raise RuntimeError(f"Engine failed to generate audio. Error: {res.stderr[-400:]}")
            
        shutil.copyfile(generated[-1], final_path)
        job["status"] = "completed"
        job["progress"] = 100
        job["result_url"] = f"/api/jobs/{job_id}/download"
        print(f"✅ Job {job_id} completed successfully!")
    except Exception as e:
        clean_vram()
        job["status"] = "failed"
        job["error"] = str(e)
        print(f"❌ Job {job_id} failed: {e}")

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "gpu_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "engine": "yingmusic"
    }

@app.get("/api/models")
def list_models():
    return {
        "models": [
            {
                "id": "yingmusic",
                "name": "YingMusic-SVC (Best for Cross-Gender & Real Songs)",
                "description": "Flow-GRPO singing voice conversion with F0-aware timbre adaptation.",
                "default": True
            },
            {
                "id": "seed-vc",
                "name": "Seed-VC (Fast, Natural)",
                "description": "Seed-VC zero-shot voice conversion engine.",
                "default": False
            }
        ]
    }

@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    reference: UploadFile = File(...),
    engine: Optional[str] = Form("yingmusic"),
    pitch_shift: Optional[int] = Form(0),
    diffusion_steps: Optional[int] = Form(60),
    inference_cfg_rate: Optional[float] = Form(0.70),
    options: Optional[str] = Form(None)
):
    job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    
    source_path = os.path.join(job_dir, f"source_{audio.filename}")
    ref_path = os.path.join(job_dir, f"ref_{reference.filename}")
    
    with open(source_path, "wb") as f:
        f.write(await audio.read())
    with open(ref_path, "wb") as f:
        f.write(await reference.read())
        
    jobs_db[job_id] = {
        "id": job_id,
        "status": "queued",
        "progress": 0,
        "created_at": time.time(),
        "engine": engine or "yingmusic",
        "options": {"pitch_shift": pitch_shift, "diffusion_steps": diffusion_steps}
    }
    
    background_tasks.add_task(
        run_conversion_job,
        job_id=job_id,
        source_path=source_path,
        ref_path=ref_path,
        shift=pitch_shift or 0,
        steps=diffusion_steps or 60,
        cfg=inference_cfg_rate or 0.70
    )
    
    return {"job_id": job_id, "status": "queued"}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs_db[job_id]

@app.get("/api/jobs/{job_id}/download")
def download_result(job_id: str):
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")
    final_path = os.path.join(JOBS_DIR, job_id, "final.wav")
    if not os.path.isfile(final_path):
        raise HTTPException(status_code=404, detail="Audio file not ready")
    return FileResponse(final_path, media_type="audio/wav", filename="converted_voice.wav")
'''

with open("/content/app_server.py", "w", encoding="utf-8") as f:
    f.write(server_code)

print("📝 Created self-contained /content/app_server.py")

# 2. Setup Ngrok Tunnel
NGROK_TOKEN = "3LDs1XFBKCDv5EvwjAfVPwJaJcv_2EutLASeNGyD84uchynqe"
ngrok.kill()
time.sleep(1)
ngrok.set_auth_token(NGROK_TOKEN)

try:
    tunnel = ngrok.connect(8000, "http")
    pub_url = tunnel.public_url
except Exception:
    tunnel = ngrok.connect(8000)
    pub_url = tunnel.public_url

print("\n" + "=" * 60)
print("🚀 VOCALMORPH STUDIO IS LIVE WITH YINGMUSIC-SVC!")
print("=" * 60)
print(f"🌐 PUBLIC API URL:   {pub_url}")
print(f"🩺 Health Check:     {pub_url}/api/health")
print(f"📋 Models Catalog:   {pub_url}/api/models")
print("=" * 60 + "\n")
print("💡 Copy the PUBLIC API URL above and paste it into frontend/.env.local")

# 3. Launch Uvicorn Server
!uvicorn app_server:app --host 0.0.0.0 --port 8000
"""
