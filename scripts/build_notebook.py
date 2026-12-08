"""Builds the clean 4-cell singing_voice_conversion_colab.ipynb notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()

header_md = """# 🎙️ VocalMorph Studio: Production Singing Voice Conversion (Colab GPU + ngrok)
### Multi-Engine Architecture | Seed-VC (Fast, Natural) & YingMusic-SVC (Cross-Gender Robust)

---

## 📌 Architecture
1. **Isolated Subprocess Execution**: Both `Seed-VC` and `YingMusic-SVC` run in isolated CLI processes, ensuring 100% VRAM is freed upon completion.
2. **Selective Dependency & Weight Loading**: Only the selected engine's weights are fetched.
3. **Studio DSP Mastering Chain**: Automatic vocal de-essing, soft RMS compression, highpass filtering, plate reverb, and broadcast -14.0 LUFS loudness normalization.
4. **Dynamic API Routing**: Clients choose between `seed-vc` and `yingmusic` per job via `/api/jobs`.
"""

cell1_md = "### **Cell 1: Environment Verification & Base Requirements**\nInstalls FFmpeg, Rubber Band, Demucs, and FastAPI."
cell1_code = r"""# Cell 1: Environment Verification & Base Requirements Installation
import os
import sys
import shutil
import subprocess

# 0. In Google Colab, ensure project repo is cloned & current directory is set
if not os.path.exists("app.py") and os.path.exists("/content"):
    if not os.path.exists("/content/SVC"):
        print("📥 Cloning SVC repository to /content/SVC...")
        subprocess.run(["git", "clone", "https://github.com/AryanAwchare/SVC.git", "/content/SVC"], check=False)
    if os.path.exists("/content/SVC"):
        os.chdir("/content/SVC")
        subprocess.run(["git", "pull", "origin", "main"], check=False)
        print(f"📁 Switched working directory to: {os.getcwd()}")

# 1. Hardware Check
try:
    res = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    if res.returncode == 0:
        print("✅ GPU detected:\n" + res.stdout.strip()[:300])
    else:
        print("ℹ️ No GPU detected. Running in CPU mode (Cloud GPU recommended).")
except Exception:
    print("ℹ️ Running in CPU mode (Cloud GPU recommended).")

# 2. Install system packages
print("📦 Installing system audio packages (ffmpeg, rubberband-cli)...")
try:
    subprocess.run("apt-get update -qq && apt-get install -y -qq ffmpeg rubberband-cli librubberband-dev", shell=True, check=False)
except Exception as e:
    print(f"Notice: {e}")

# 3. Install base Python requirements
print("📦 Installing Python dependencies...")
subprocess.run(
    "pip install -q --upgrade pip setuptools wheel && "
    "pip install -q fastapi 'uvicorn[standard]' pyngrok python-multipart pydantic nest_asyncio && "
    "pip install -q audio-separator demucs pyloudnorm soundfile librosa torchaudio scipy omegaconf einops huggingface_hub noisereduce torchcrepe",
    shell=True, check=False
)

for p in ["/content", os.path.abspath(".")]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

print("✅ Cell 1 complete: Base audio environment and FastAPI ready!")
"""

cell2_md = "### **Cell 2 (Optional): Setup & Test Seed-VC in Isolation**\nDownloads Seed-VC weights and executes an isolated test run."
cell2_code = """# Download Seed-VC weights
!python engines/seed_vc/setup_seed_vc.py

# Run standalone CLI test in an isolated process
!bash engines/seed_vc/test_run.sh
"""

cell3_md = "### **Cell 3 (Optional): Setup & Test YingMusic-SVC in Isolation**\nDownloads YingMusic-SVC checkpoints and executes an isolated test run."
cell3_code = """# Download YingMusic-SVC weights
!python engines/yingmusic_svc/setup_yingmusic.py

# Run standalone CLI test in an isolated process
!bash engines/yingmusic_svc/test_run.sh
"""

cell4_md = "### **Cell 4: Launch VocalMorph Studio Server (FastAPI + Worker + ngrok)**\nStarts the API server and connects the live public ngrok tunnel."
cell4_code = """# Launch the server and worker daemon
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
    nbf.v4.new_code_cell(cell4_code.strip())
]

with open("notebooks/singing_voice_conversion_colab.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Successfully updated notebooks/singing_voice_conversion_colab.ipynb")

