#!/usr/bin/env bash
# Standalone shell test for Seed-VC engine on Colab
set -e

echo "=== [1/2] Setting up Seed-VC Environment ==="
python engines/seed_vc/setup_seed_vc.py

# Create a dummy or sample test audio if not present
mkdir -p storage/test_inputs storage/test_seed_vc_out
SAMPLE_VOCAL="storage/test_inputs/test_vocal.wav"
SAMPLE_REF="storage/test_inputs/test_ref.wav"

if [ ! -f "$SAMPLE_VOCAL" ]; then
    ffmpeg -y -f lavfi -i "sine=frequency=330:duration=5" -ar 44100 "$SAMPLE_VOCAL" -loglevel error
fi
if [ ! -f "$SAMPLE_REF" ]; then
    ffmpeg -y -f lavfi -i "sine=frequency=220:duration=5" -ar 44100 "$SAMPLE_REF" -loglevel error
fi

echo "=== [2/2] Running Isolated Seed-VC CLI ==="
python -m engines.seed_vc.runner \
  --vocals "$SAMPLE_VOCAL" \
  --ref "$SAMPLE_REF" \
  --output "storage/test_seed_vc_out" \
  --shift 0 \
  --steps 40 \
  --cfg 0.70

echo "✅ Seed-VC standalone test succeeded!"

