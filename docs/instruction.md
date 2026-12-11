# Setup & Execution Instructions
## Singing Voice Conversion Website (Seed-VC MVP)

This document provides exact, reproducible setup and run commands for running both the frontend and backend locally on a CPU-only laptop, configuring serverless cloud GPU execution with Modal, and troubleshooting common developer friction points.

---

### 1. Prerequisites

Before starting, ensure your local development system has:
1. **Python 3.11+** installed (`python --version` should output 3.11.x or 3.12.x).
2. **Node.js 18+ & npm** (or `pnpm`) installed (`node --version` $\ge$ v18.17.0).
3. **FFmpeg** installed and accessible on your system PATH (`ffmpeg -version`).
   - *Windows (via winget):* `winget install Gyan.FFmpeg`
   - *Windows (via Chocolatey):* `choco install ffmpeg`
   - *Mac (via Homebrew):* `brew install ffmpeg`
   - *Linux (Ubuntu/Debian):* `sudo apt update && sudo apt install -y ffmpeg`
4. **Git** installed.

---

### 2. Environment Configuration (`.env`)

In the project root, create a `.env` file copied from `.env.example`:

```bash
cp .env.example .env
```

#### `.env` Key Reference (see `.env.example`)

```ini
DEBUG=false
API_HOST=0.0.0.0
API_PORT=8000
CLIENT_ORIGIN=http://localhost:3000,http://127.0.0.1:3000

# Optional ngrok tunnel for Google Colab GPU backend
NGROK_AUTHTOKEN=
NGROK_DOMAIN=

MAX_SONG_BYTES=52428800
MAX_SAMPLE_BYTES=10485760
MAX_SONG_DURATION_SEC=360
MAX_SAMPLE_DURATION_SEC=60
JOB_RETENTION_HOURS=24
RATE_LIMIT_PER_HOUR=10
```

---

### 3. Local Development (Backend + Frontend)

#### 3.1 Step A: Setup & Run Backend (FastAPI)

1. Open a terminal in the project root:
   ```bash
   python -m venv venv
   ```
2. Activate the virtual environment:
   - **Windows PowerShell:**
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     source venv/bin/activate
     ```
3. Install Python dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Start the FastAPI backend server from the project root:
   ```bash
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   ```
5. Verify health:
   Open `http://localhost:8000/api/health` in your browser or check OpenAPI docs at `http://localhost:8000/docs`.

---

#### 3.2 Step B: Setup & Run Frontend (Next.js)

1. Open a second terminal in the project root:
   ```bash
   cd frontend
   npm install
   ```
2. Start the development server:
   ```bash
   npm run dev
   ```
3. Open `http://localhost:3000` in your web browser.

---

#### 3.3 Step C: Verification Walkthrough (Mock Mode)

1. On `http://localhost:3000`, drag and drop any `.mp3` or `.wav` song.
2. Grant browser microphone permission and record a 10-second vocal sample (or upload a short voice clip).
3. Check the consent box.
4. Click **Convert My Song**.
5. Watch the real-time stage progression:
   - `Validating Audio` $\to$ `Separating Vocals` $\to$ `Converting Voice` $\to$ `Mixing` $\to$ `DONE`.
6. Play the track in the A/B comparison player, toggle between Original and Converted, and download both output files.
7. Click **Delete Data** and verify that local files in `backend/storage_data` are wiped cleanly.

---

### 4. Running the GPU Backend on Google Colab (with ngrok)

For students who do not want to set up paid cloud accounts or manage cloud credentials, you can run the entire backend and GPU inference pipeline inside a free **Google Colab (T4 GPU)** instance, connected to your local Next.js frontend via **ngrok**.

#### 4.1 Step-by-Step Colab Backend Launch
1. Open Google Colab and upload [`notebooks/singing_voice_conversion_colab.ipynb`](../notebooks/singing_voice_conversion_colab.ipynb).
2. Set runtime type to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. Run Cells 1–3 to clone the repo, install audio packages, and download engine checkpoints.
4. For the local web UI, run **Cell 6** (`Start VocalMorph API Server + Ngrok Tunnel`) with your `NGROK_AUTHTOKEN` from [dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken). (To convert directly inside Colab without ngrok, use Cells 4–5 instead.)
5. Wait for Cell 6 to print the public ngrok URL.
6. Colab will print your public API endpoint:
   ```
   🚀 PUBLIC API URL: https://xxxx-xx-xx-xx-xx.ngrok-free.app
   ```
7. In your local frontend directory, create or edit `frontend/.env.local`:
   ```ini
   NEXT_PUBLIC_API_URL=https://xxxx-xx-xx-xx-xx.ngrok-free.app
   ```
8. Start your local frontend:
   ```bash
   cd frontend
   npm run dev
   ```
   *Your local website will now stream all conversions directly through your free Google Colab GPU!*

---

### 5. Cloud GPU Setup & Deployment (Modal Option)

When you are ready to run real neural inference using Seed-VC and Demucs, configure Modal.

#### 4.1 Create Modal Account & Authenticate
1. Create a free account at [modal.com](https://modal.com). (Modal provides $30/month in free compute credits, which is more than enough for hundreds of test conversions).
2. Install the Modal CLI into your Python environment:
   ```bash
   pip install modal
   ```
3. Authenticate your machine with your Modal account:
   ```bash
   modal setup
   ```
   *This automatically creates your `~/.modal.toml` credentials.*

---

#### 4.2 Create Model Cache Volume

To avoid re-downloading 3+ GB of neural weights on every serverless container spin-up, we cache weights in a persistent Modal Network Volume:

1. Create the persistent volume:
   ```bash
   modal volume create seed-vc-weights
   ```
2. Run the caching script to pre-download the Seed-VC singing checkpoint, CAMPPlus speaker encoder, RMVPE pitch extractor, and Demucs separation weights:
   ```bash
   modal run worker/cache_weights.py
   ```
   *This populates `/root/models` inside the volume.*

---

#### 4.3 Deploy the GPU Worker Function

Deploy the serverless GPU app to Modal:

```bash
modal deploy worker/gpu_app.py
```

Modal will print your deployed app status and endpoint. The worker uses an A10G or T4 GPU with `container_idle_timeout=60`, meaning the GPU will shut down after 60 seconds of inactivity to incur **$0.00** idle costs.

---

#### 4.4 Switch Backend to Real Cloud GPU

In your root `.env` file, change:
```ini
USE_MOCK_GPU=false
```
Restart the FastAPI server (`uvicorn app.main:app --reload`). All conversion jobs submitted from the web UI will now be processed by your cloud GPU on Modal!

---

### 5. Running End-to-End Tests

#### Backend Automated Test Suite
Run unit tests, audio normalization tests, and API contract tests:
```bash
cd backend
pytest -v
```

#### End-to-End Evaluation Benchmark
Run the evaluation harness on a test song and reference clip:
```bash
python scripts/eval/run_eval.py \
  --song tests/fixtures/test_song.mp3 \
  --sample tests/fixtures/test_voice.wav \
  --output_dir ./eval_results
```
This logs stage-by-stage timings, audio metrics, and estimated GPU cost to `eval_results/eval_report.json`.

---

### 6. Troubleshooting & Common Pitfalls

| Issue / Error | Root Cause | Solution |
| :--- | :--- | :--- |
| **`FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'`** | FFmpeg is not installed or not in system PATH. | Install FFmpeg via `winget install Gyan.FFmpeg` (Windows) or `brew install ffmpeg` (Mac). Restart your terminal. |
| **CORS error in browser console (`Access-Control-Allow-Origin`)** | Frontend running on a port different from `CLIENT_ORIGIN`. | Ensure `.env` has `CLIENT_ORIGIN=http://localhost:3000` (or match whatever port `npm run dev` outputs). |
| **PowerShell script execution disabled (`Execution of scripts is disabled on this system`)** | Default Windows PowerShell security policy. | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` in PowerShell, then retry activating `venv`. |
| **CUDA Out of Memory (OOM) on Modal Worker** | Long audio chunk size during diffusion pass. | Ensure chunking is enabled in `worker/pipeline/chunking.py`. Default chunk size is 15 seconds with 2 seconds crossfade. |
| **Modal Cold Start Latency (> 40 seconds)** | First run downloading weights on the fly. | Make sure you ran `modal run worker/cache_weights.py` to persist all checkpoints in the `seed-vc-weights` volume. |
| **Browser Microphone Record Permission Denied** | Browser blocked mic access or localhost not treated as secure. | Click the lock/tune icon in the browser URL bar, set Microphone to "Allow", and reload. (Localhost is always treated as a secure context). |
