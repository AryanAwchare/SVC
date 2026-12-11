# VocalMorph Studio: Zero-Shot Singing Voice Conversion

> Transform any song into your own singing voice using zero-shot diffusion & flow-matching voice conversion (**Seed-VC** and **YingMusic-SVC**), neural stem separation (**BS-RoFormer / Demucs FT**), and studio -14 LUFS mastering.

---

## 1. Repository Layout

```
.
├── app.py                   # FastAPI API server, rate limiting, job state & routing
├── worker.py                # Sequential GPU/CPU worker & isolated subprocess runner
├── engines/
│   ├── common/audio_utils.py  # Reference cleaning, F0/key optimization, crossfade & mastering
│   ├── hybrid_svc/          # Hybrid-SVC (DDSP harmonic scaffold + residual DiT + Flow-GRPO)
│   ├── seed_vc/             # Seed-VC setup, isolated runner, Colab cells & test script
│   └── yingmusic_svc/       # YingMusic-SVC setup, isolated runner, Colab cells & test script
├── eval/                    # Objective acoustic metrics & benchmark scorecard CLI
├── research/                # Structured paper schema, DB & compatibility synthesis tools
├── frontend/                # Next.js 14 (App Router + TypeScript + Tailwind) web UI
├── notebooks/               # Colab GPU launcher notebook (interactive + optional ngrok API)
├── scripts/build_notebook.py
└── tests/                   # Automated pytest test suite
```

---

## 2. Quickstart

### Option A: Google Colab GPU Backend + Local Frontend
1. Open [`notebooks/singing_voice_conversion_colab.ipynb`](notebooks/singing_voice_conversion_colab.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`).
2. Run Cells 1–3 to clone the repo, install dependencies, and download weights.
3. Run **Cell 6** (`Start VocalMorph API Server + Ngrok Tunnel`) with your `NGROK_AUTHTOKEN` to launch `app.py` and print the public ngrok URL. (Or use Cells 4–5 directly inside Colab without ngrok.)
4. Put the printed ngrok URL in `frontend/.env.local` (and restart `npm run dev` if it is already running):
   ```ini
   NEXT_PUBLIC_API_URL=https://your-url.ngrok-free.dev
   ```
5. Start the frontend locally:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

### Option B: Local API + Frontend + Tests
Ensure `ffmpeg` (with `ffprobe`) is installed on your system `PATH`, then run:
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
pytest -v
```
With `frontend/.env.local` set to `NEXT_PUBLIC_API_URL=http://localhost:8000`, run `cd frontend && npm install && npm run dev`.
