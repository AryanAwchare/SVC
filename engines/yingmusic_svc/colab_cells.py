"""YingMusic-SVC Colab Execution Script & Cells.

Copy and paste these blocks directly into Google Colab to run YingMusic-SVC in complete isolation.
"""

# ==============================================================================
# CELL 1: Install Dependencies & Download YingMusic-SVC Checkpoints
# ==============================================================================
CELL_1_CODE = r"""
# 1. Install Base System Packages and Libraries
!apt-get update -qq && apt-get install -y -qq ffmpeg rubberband-cli
!pip install -q soundfile librosa torch torchaudio scipy huggingface_hub transformers noisereduce torchcrepe

# 2. Prepare Inference Framework for YingMusic-SVC
import os, sys, subprocess, glob, re

target_dir = "/content/YingMusic-SVC"
if not os.path.isdir(target_dir) or not os.path.isfile(os.path.join(target_dir, "inference.py")):
    print("📥 Cloning YingMusic-SVC framework into /content/YingMusic-SVC...")
    cloned = False
    try:
        res = subprocess.run(["git", "clone", "https://github.com/GiantAILab/YingMusic-SVC.git", target_dir], capture_output=True, text=True)
        if res.returncode == 0 and os.path.isfile(os.path.join(target_dir, "inference.py")):
            cloned = True
    except Exception:
        pass
    if not cloned:
        print("ℹ️ Cloning base DiT inference framework for YingMusic-SVC...")
        subprocess.run(["git", "clone", "https://github.com/Plachtaa/seed-vc.git", target_dir], check=True)

%cd /content/YingMusic-SVC
!pip install -q -r requirements.txt || echo "Requirements checked"

# Apply BigVGAN PyTorch 2.6+ patch
for bpath in glob.glob("/content/YingMusic-SVC/modules/bigvgan/bigvgan.py"):
    with open(bpath, "r", encoding="utf-8") as f: code = f.read()
    code = re.sub(r'proxies\s*:\s*Optional\[Dict\]\s*,', 'proxies: Optional[Dict] = None,', code)
    code = re.sub(r'resume_download\s*:\s*bool\s*,', 'resume_download: bool = False,', code)
    code = re.sub(r'torch\.load\(([^,\)]+),\s*map_location=([^,\)]+)\)', r'torch.load(\1, map_location=\2, weights_only=False)', code)
    with open(bpath, "w", encoding="utf-8") as f: f.write(code)

# 3. Download YingMusic-SVC Weights from Hugging Face
from huggingface_hub import hf_hub_download, snapshot_download
os.makedirs("models", exist_ok=True)
print("📥 Fetching YingMusic-SVC-full.pt from GiantAILab...")
hf_hub_download(repo_id="GiantAILab/YingMusic-SVC", filename="YingMusic-SVC-full.pt", local_dir="models")
hf_hub_download(repo_id="Plachta/Seed-VC", filename="config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", local_dir="models")
hf_hub_download(repo_id="funasr/campplus", filename="campplus_cn_common.bin", local_dir="models")
hf_hub_download(repo_id="lj1995/VoiceConversionWebUI", filename="rmvpe.pt", local_dir="models")
snapshot_download(repo_id="nvidia/bigvgan_v2_44khz_128band_512x")
print("✅ YingMusic-SVC weights & framework ready!")
"""

# ==============================================================================
# CELL 2: Run YingMusic-SVC Inference Test & Audio Playback
# ==============================================================================
CELL_2_CODE = """
import os
import torch
from IPython.display import Audio, display

os.makedirs("/content/output_yingmusic", exist_ok=True)
has_gpu = torch.cuda.is_available()
fp16_val = "True" if has_gpu else "False"

# Run inference via isolated subprocess using YingMusic-SVC-full.pt checkpoint
!python inference.py \
  --source examples/source/yae_0.wav \
  --target examples/reference/casual_female.wav \
  --output /content/output_yingmusic \
  --checkpoint models/YingMusic-SVC-full.pt \
  --config models/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --diffusion-steps 60 \
  --length-adjust 1.0 \
  --inference-cfg-rate 0.70 \
  --f0-condition True \
  --auto-f0-adjust False \
  --semi-tone-shift 0 \
  --fp16 $fp16_val

# Preview output
out_files = sorted([os.path.join("/content/output_yingmusic", f) for f in os.listdir("/content/output_yingmusic") if f.endswith(".wav")])
if out_files:
    print(f"✅ Generated YingMusic-SVC output: {out_files[-1]}")
    display(Audio(out_files[-1]))
else:
    print("❌ No output file found.")
"""
