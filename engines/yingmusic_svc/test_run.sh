#!/usr/bin/env bash
# Standalone shell test for YingMusic-SVC engine on Colab
set -e

echo "=== [1/2] Setting up YingMusic-SVC Environment ==="
python engines/yingmusic_svc/setup_yingmusic.py

# Create dummy or sample test audio if not present
mkdir -p storage/test_inputs storage/test_yingmusic_out
SAMPLE_VOCAL="storage/test_inputs/test_vocal.wav"
SAMPLE_REF="storage/test_inputs/test_ref.wav"

if [ ! -f "$SAMPLE_VOCAL" ]; then
    ffmpeg -y -f lavfi -i "sine=frequency=330:duration=5" -ar 44100 "$SAMPLE_VOCAL" -loglevel error
fi
if [ ! -f "$SAMPLE_REF" ]; then
    ffmpeg -y -f lavfi -i "sine=frequency=220:duration=5" -ar 44100 "$SAMPLE_REF" -loglevel error
fi

echo "=== [2/2] Running Isolated YingMusic-SVC CLI ==="
python -m engines.yingmusic_svc.runner \
  --vocals "$SAMPLE_VOCAL" \
  --ref "$SAMPLE_REF" \
  --output "storage/test_yingmusic_out" \
  --shift 0

echo "✅ YingMusic-SVC standalone test succeeded!"

