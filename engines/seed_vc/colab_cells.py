"""Seed-VC Colab Execution Script & Cells.

Copy and paste these blocks directly into Google Colab to run Seed-VC in complete isolation.
"""

# ==============================================================================
# CELL 1: Install Dependencies & Download Seed-VC
# ==============================================================================
CELL_1_CODE = """
# 1. Install Base System Packages and Libraries
!apt-get update -qq --fix-missing || true
!apt-get install -y -qq --fix-missing ffmpeg rubberband-cli || true
!pip install -q soundfile librosa torch torchaudio scipy huggingface_hub noisereduce torchcrepe

# 2. Clone Seed-VC and Prepare Environment
import os, sys, subprocess
!git clone https://github.com/Plachtaa/seed-vc.git /content/seed-vc
%cd /content/seed-vc
!grep -Ev '^(torch|torchaudio|torchvision|gradio)([=<>!~]|$)' requirements.txt | xargs -r pip install -q --no-deps || true

# 3. Download Models
from huggingface_hub import hf_hub_download, snapshot_download
os.makedirs("models", exist_ok=True)
hf_hub_download(repo_id="Plachta/Seed-VC", filename="DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", local_dir="models")
hf_hub_download(repo_id="Plachta/Seed-VC", filename="config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", local_dir="models")
hf_hub_download(repo_id="funasr/campplus", filename="campplus_cn_common.bin", local_dir="models")
hf_hub_download(repo_id="lj1995/VoiceConversionWebUI", filename="rmvpe.pt", local_dir="models")
snapshot_download(
    repo_id="nvidia/bigvgan_v2_44khz_128band_512x",
    allow_patterns=["config.json", "bigvgan_generator.pt", "*.py", "alias_free_activation/**"],
)
print("✅ Seed-VC weights & dependencies installed successfully!")
"""

# ==============================================================================
# CELL 2: Run Seed-VC Inference Test & Audio Playback
# ==============================================================================
CELL_2_CODE = """
import os
import torch
from IPython.display import Audio, display

os.makedirs("/content/output_seed_vc", exist_ok=True)
has_gpu = torch.cuda.is_available()
fp16_val = "True" if has_gpu else "False"

# Run inference via isolated subprocess
!python inference.py \
  --source examples/source/yae_0.wav \
  --target examples/reference/casual_female.wav \
  --output /content/output_seed_vc \
  --checkpoint models/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth \
  --config models/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml \
  --diffusion-steps 60 \
  --length-adjust 1.0 \
  --inference-cfg-rate 0.70 \
  --f0-condition True \
  --auto-f0-adjust False \
  --semi-tone-shift 0 \
  --fp16 $fp16_val

# Preview output
out_files = sorted([os.path.join("/content/output_seed_vc", f) for f in os.listdir("/content/output_seed_vc") if f.endswith(".wav")])
if out_files:
    print(f"✅ Generated output: {out_files[-1]}")
    display(Audio(out_files[-1]))
else:
    print("❌ No output file found.")
"""

