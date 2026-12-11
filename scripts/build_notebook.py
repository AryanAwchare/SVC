"""Builds the clean Free-Tier-safe singing_voice_conversion_colab.ipynb notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()

header_md = """# 🎙️ VocalMorph Studio: Singing Voice Conversion (Colab Free-Tier Ready)
### Multi-Engine Architecture | Seed-VC, YingMusic-SVC & Hybrid-SVC (DDSP + DiT)

---

## 📌 Architecture
1. **Colab Free-Tier Safe**: Runs conversions interactively inside the notebook (no `ngrok` or background servers required on free tier).
2. **Isolated Subprocess Execution**: Engines run in isolated CLI processes, reclaiming 100% VRAM after completion.
3. **Studio DSP Mastering Chain**: Key-locked register matching, de-essing, soft RMS compression, plate reverb, and `-14.0 LUFS` loudness normalization.
"""

cell1_md = "### **Cell 1: Clone Project & Verify GPU**"
cell1_code = r"""import os

if not os.path.exists("/content/SVC/.git") and os.path.exists("/content"):
    !git clone https://github.com/AryanAwchare/SVC.git /content/SVC
if os.path.exists("/content/SVC"):
    %cd /content/SVC
    !git pull origin main

!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
print("✅ Working directory:", os.getcwd())
"""

cell2_md = "### **Cell 2: Install Audio Tools & Python Dependencies**"
cell2_code = r"""%cd /content/SVC
!apt-get update -qq --fix-missing || true
!apt-get install -y -qq --fix-missing ffmpeg rubberband-cli librubberband-dev || true
!pip install -q --upgrade pip setuptools wheel
!pip install -q -r requirements.txt
!pip install -q audio-separator demucs torchaudio omegaconf einops transformers munch pyyaml antlr4-python3-runtime==4.9.3
print("✅ Audio environment & dependencies installed!")
"""

cell3_md = "### **Cell 3: Download Engine Weights & Run Quick Check**"
cell3_code = r"""%cd /content/SVC
!python engines/seed_vc/setup_seed_vc.py
!python engines/yingmusic_svc/setup_yingmusic.py
!pytest -v
print("✅ Engine checkpoints & tests verified!")
"""

cell4_md = "### **Cell 4: Interactive Voice Conversion (Colab Free-Tier — No Ngrok Needed)**\nUpload a song and a 10–30s voice clip, configure options on the right, run conversion, and play/download A/B results."
cell4_code = r"""#@title 🎙️ VocalMorph Interactive Converter { display-mode: "form" }
engine = "seed-vc" #@param ["seed-vc", "yingmusic", "hybrid-svc"]
semitone_shift = 0 #@param {type:"slider", min:-12, max:12, step:1}
diffusion_steps = 60 #@param {type:"slider", min:40, max:100, step:5}
inference_cfg_rate = 0.70 #@param {type:"slider", min:0.1, max:1.5, step:0.05}
reference_type = "singing" #@param ["singing", "speaking"]
use_karaoke = True #@param {type:"boolean"}
use_dereverb = False #@param {type:"boolean"}
output_format = "mp3" #@param ["mp3", "wav"]

import os, time
%cd /content/SVC
from google.colab import files
from IPython.display import Audio, display, Markdown
from engines.common.audio_utils import transcode_to_clean_wav
from worker import process_job

os.makedirs("storage/uploads", exist_ok=True)
os.makedirs("storage/stems", exist_ok=True)
os.makedirs("storage/outputs", exist_ok=True)

print("1️⃣ Upload your SONG (.mp3 / .wav / .flac / .m4a):")
song_up = files.upload()
raw_song = next(iter(song_up.keys()))

print("2️⃣ Upload your VOICE SAMPLE (10-30s clean singing or speech):")
ref_up = files.upload()
raw_ref = next(iter(ref_up.keys()))

job_id = f"colab_{int(time.time())}"
song_wav = f"storage/uploads/{job_id}_song.wav"
ref_wav = f"storage/uploads/{job_id}_sample.wav"

try:
    transcode_to_clean_wav(raw_song, song_wav)
    transcode_to_clean_wav(raw_ref, ref_wav)
finally:
    for tmp in (raw_song, raw_ref):
        if os.path.exists(tmp):
            os.remove(tmp)

# Save paths globally so Cell 5 can re-run with different engines/settings without re-uploading
LAST_SONG_WAV = song_wav
LAST_REF_WAV = ref_wav

job = {
    "job_id": job_id,
    "song_path": song_wav,
    "sample_path": ref_wav,
    "start_time": time.time(),
    "options": {
        "engine": engine,
        "semitone_shift": int(semitone_shift),
        "diffusion_steps": int(diffusion_steps),
        "inference_cfg_rate": float(inference_cfg_rate),
        "output_format": output_format,
        "use_karaoke": bool(use_karaoke),
        "use_dereverb": bool(use_dereverb),
        "reference_type": reference_type,
    },
}

process_job(job, lambda jid: print(f"[{job['status']} {job['progress']}%] {job['message']}"))

if job["status"] == "DONE":
    print(f"\n✅ Done in {job['elapsed_seconds']}s | Applied shift: {job.get('applied_shift', 0):+d} st")
    for w in job.get("warnings", []):
        print("⚠️", w)

    out_file = job["disk_outputs"]["final_mix_wav"] if output_format == "wav" else job["disk_outputs"]["final_mix_mp3"]
    vocals_wav = job["disk_outputs"]["vocals_wav"]

    display(Markdown("**Original Song:**"))
    display(Audio(song_wav))
    display(Markdown(f"**Converted Mix ({engine}):**"))
    display(Audio(job["disk_outputs"]["final_mix_wav"]))
    display(Markdown("**Converted Vocal Stem:**"))
    display(Audio(vocals_wav))

    files.download(out_file)
else:
    print("❌ Failed:", job.get("error"))
"""

cell5_md = "### **Cell 5 (Optional): Re-Run With Different Engine/Settings (No Re-Upload)**\nUses the song and voice sample already uploaded in Cell 4."
cell5_code = r"""#@title 🔁 Re-Run Without Re-Uploading { display-mode: "form" }
engine = "seed-vc" #@param ["seed-vc", "yingmusic", "hybrid-svc"]
semitone_shift = 0 #@param {type:"slider", min:-12, max:12, step:1}
diffusion_steps = 60 #@param {type:"slider", min:40, max:100, step:5}
inference_cfg_rate = 0.70 #@param {type:"slider", min:0.1, max:1.5, step:0.05}
reference_type = "singing" #@param ["singing", "speaking"]
use_karaoke = True #@param {type:"boolean"}
use_dereverb = False #@param {type:"boolean"}
use_finetune = False #@param {type:"boolean"}
output_format = "mp3" #@param ["mp3", "wav"]

import time
%cd /content/SVC
from google.colab import files
from IPython.display import Audio, display, Markdown
from worker import process_job

assert "LAST_SONG_WAV" in globals() and "LAST_REF_WAV" in globals(), "Run Cell 4 once first to upload files."

ckpt_override = globals().get("FINETUNED_CKPT") if use_finetune else None
if use_finetune and not ckpt_override:
    print("⚠️ use_finetune=True but FINETUNED_CKPT not found. Run the Fine-Tune cell first or using base checkpoint.")

job_id = f"colab_{int(time.time())}"
job = {
    "job_id": job_id,
    "song_path": LAST_SONG_WAV,
    "sample_path": LAST_REF_WAV,
    "start_time": time.time(),
    "options": {
        "engine": engine,
        "semitone_shift": int(semitone_shift),
        "diffusion_steps": int(diffusion_steps),
        "inference_cfg_rate": float(inference_cfg_rate),
        "output_format": output_format,
        "use_karaoke": bool(use_karaoke),
        "use_dereverb": bool(use_dereverb),
        "reference_type": reference_type,
        "checkpoint_override": ckpt_override,
    },
}

process_job(job, lambda jid: print(f"[{job['status']} {job['progress']}%] {job['message']}"))

if job["status"] == "DONE":
    out_file = job["disk_outputs"]["final_mix_wav"] if output_format == "wav" else job["disk_outputs"]["final_mix_mp3"]
    display(Markdown(f"**Converted Mix ({engine}):**"))
    display(Audio(job["disk_outputs"]["final_mix_wav"]))
    files.download(out_file)
else:
    print("❌ Failed:", job.get("error"))
"""

cell5b_md = "### **Cell 5b (Optional): Fine-Tune Seed-VC on Your Voice (200 Steps)**\nAdapts Seed-VC's 44.1 kHz singing model to your uploaded voice clip (`LAST_REF_WAV`) and sets `FINETUNED_CKPT` for Cell 5 (`use_finetune=True`)."
cell5b_code = r"""#@title 🎯 Fine-Tune Seed-VC on Your Voice { display-mode: "form" }
max_steps = 200 #@param {type:"slider", min:50, max:1000, step:50}
run_name = "custom_voice" #@param {type:"string"}

import os, glob, shutil, subprocess, sys
import soundfile as sf
%cd /content/SVC
from engines.seed_vc.setup_seed_vc import get_seed_vc_environment
from engines.common.audio_utils import prepare_reference_voice

assert "LAST_REF_WAV" in globals() and os.path.isfile(LAST_REF_WAV), "Run Cell 4 once first to upload your voice sample."

seed_vc_dir, _, cfg_path = get_seed_vc_environment()
ft_dir = os.path.join(seed_vc_dir, "ft_dataset", run_name)
shutil.rmtree(ft_dir, ignore_errors=True)
os.makedirs(ft_dir, exist_ok=True)

cleaned_ft = os.path.join(ft_dir, "cleaned_full.wav")
prepare_reference_voice(LAST_REF_WAV, cleaned_ft)
y, sr = sf.read(cleaned_ft)
os.remove(cleaned_ft)

# Split into ~4s slices so FT_Dataset has multiple clips for batching
slice_len = int(4.0 * sr)
if len(y) <= slice_len:
    sf.write(os.path.join(ft_dir, "clip_000.wav"), y, sr)
else:
    for idx, start in enumerate(range(0, len(y), slice_len)):
        seg = y[start:start + slice_len]
        if len(seg) >= int(1.5 * sr):
            sf.write(os.path.join(ft_dir, f"clip_{idx:03d}.wav"), seg, sr)

cmd = [
    sys.executable, "train.py",
    "--config", cfg_path,
    "--dataset-dir", ft_dir,
    "--run-name", run_name,
    "--batch-size", "2",
    "--max-steps", str(max_steps),
    "--max-epochs", "1000",
    "--save-every", str(min(100, max_steps)),
    "--num-workers", "0",
]
print("Starting Seed-VC fine-tuning:", " ".join(cmd))
subprocess.run(cmd, cwd=seed_vc_dir, check=True)

ckpts = sorted(glob.glob(os.path.join(seed_vc_dir, "runs", run_name, "*.pth")), key=os.path.getmtime)
assert ckpts, f"No fine-tuned checkpoint found in {seed_vc_dir}/runs/{run_name}"
FINETUNED_CKPT = ckpts[-1]
print(f"✅ Fine-tuning complete! FINETUNED_CKPT={FINETUNED_CKPT}")
print("Now check `use_finetune = True` in Cell 5 and run Cell 5!")
"""

cell6_md = "### **Cell 6 (Optional): Launch Backend API + Ngrok for Local Web UI**\nRun this cell when connecting your local Next.js frontend (`frontend/.env.local`) to Colab's GPU via ngrok."
cell6_code = r"""#@title 🌐 Start VocalMorph API Server + Ngrok Tunnel { display-mode: "form" }
NGROK_AUTHTOKEN = "" #@param {type:"string"}

import os
%cd /content/SVC

token = NGROK_AUTHTOKEN.strip() or os.environ.get("NGROK_AUTHTOKEN", "").strip()
if not token:
    try:
        from google.colab import userdata
        token = (userdata.get("NGROK_AUTHTOKEN") or "").strip()
    except Exception:
        pass

if not token:
    raise ValueError("Provide NGROK_AUTHTOKEN in the form field, Colab Secrets, or environment before starting ngrok.")

os.environ["NGROK_AUTHTOKEN"] = token
print("Starting app.py with ngrok tunnel... Copy the printed URL into frontend/.env.local as NEXT_PUBLIC_API_URL=<url>")
!python app.py
"""

nb.cells = [
    nbf.v4.new_markdown_cell(header_md),
    nbf.v4.new_markdown_cell(cell1_md),
    nbf.v4.new_code_cell(cell1_code.strip()),
    nbf.v4.new_markdown_cell(cell2_md),
    nbf.v4.new_code_cell(cell2_code.strip()),
    nbf.v4.new_markdown_cell(cell3_md),
    nbf.v4.new_code_cell(cell3_code.strip()),
    nbf.v4.new_markdown_cell(cell4_md),
    nbf.v4.new_code_cell(cell4_code.strip()),
    nbf.v4.new_markdown_cell(cell5_md),
    nbf.v4.new_code_cell(cell5_code.strip()),
    nbf.v4.new_markdown_cell(cell5b_md),
    nbf.v4.new_code_cell(cell5b_code.strip()),
    nbf.v4.new_markdown_cell(cell6_md),
    nbf.v4.new_code_cell(cell6_code.strip()),
]

with open("notebooks/singing_voice_conversion_colab.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Successfully updated notebooks/singing_voice_conversion_colab.ipynb")
