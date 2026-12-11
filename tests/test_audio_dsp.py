"""Tests for DSP utilities: stereo normalization, crossfade unity gain, and key optimization."""
from unittest.mock import patch
import numpy as np
import pytest

from engines.common.audio_utils import (
    ensure_stereo,
    crossfade_chunks,
    _align_chunk_length,
    optimize_register_and_key_shift,
)


def test_ensure_stereo_handles_1d_and_single_channel_2d():
    mono_1d = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    s1 = ensure_stereo(mono_1d)
    assert s1.shape == (3, 2)
    assert np.allclose(s1[:, 0], s1[:, 1])

    # Single-channel 2D (1, N) returned by librosa.load(..., mono=False) on mono files
    mono_2d = np.array([[0.1, -0.2, 0.3, 0.4]], dtype=np.float32)
    s2 = ensure_stereo(mono_2d)
    assert s2.shape == (4, 2)
    assert np.allclose(s2[:, 0], s2[:, 1])

    stereo_cf = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float32)
    s3 = ensure_stereo(stereo_cf)
    assert s3.shape == (3, 2)


def test_crossfade_chunks_preserves_unity_gain():
    c1 = np.ones((1000, 2), dtype=np.float32)
    c2 = np.ones((1000, 2), dtype=np.float32)
    stitched = crossfade_chunks([c1, c2], overlap_samples=200)
    assert stitched.shape == (1800, 2)
    # Unity gain w1 + w2 = 1.0 across constant-1 signals must stay exactly 1.0
    assert np.allclose(stitched, 1.0, atol=1e-6)


def test_optimize_register_and_key_shift_octave_locking():
    # Large cross-gender pitch gap (~+12 semitones): 130 Hz -> 260 Hz
    with patch("engines.common.audio_utils.estimate_pitch_torchcrepe", side_effect=[130.0, 260.0]):
        v_shift, i_shift, warnings = optimize_register_and_key_shift("lead.wav", "ref.wav", user_shift=0)
        assert v_shift == 12
        assert i_shift == 0
        assert any("octave" in w.lower() for w in warnings)

    # Speaking reference inside ±5 st dead-zone: 150 Hz song, 130 Hz speaking (*1.25 = 162.5 Hz -> ~1.38 st)
    with patch("engines.common.audio_utils.estimate_pitch_torchcrepe", side_effect=[150.0, 130.0]):
        v_shift, i_shift, _ = optimize_register_and_key_shift(
            "lead.wav", "ref.wav", user_shift=0, reference_type="speaking"
        )
        assert (v_shift, i_shift) == (0, 0)


def test_optimize_register_and_key_shift_joint_rubberband():
    # Moderate 4-semitone gap with rubberband present
    with patch("engines.common.audio_utils.estimate_pitch_torchcrepe", side_effect=[200.0, 252.0]), \
         patch("engines.common.audio_utils.shutil.which", return_value="/usr/bin/rubberband"):
        v_shift, i_shift, _ = optimize_register_and_key_shift("lead.wav", "ref.wav", user_shift=0)
        assert v_shift == 4
        assert i_shift == 4


def test_align_chunk_length_prevents_duration_drift():
    longer = np.ones((1050, 2), dtype=np.float32)
    shorter = np.ones((950, 2), dtype=np.float32)
    c1 = _align_chunk_length(longer, 1000)
    c2 = _align_chunk_length(shorter, 1000)
    assert c1.shape == (1000, 2)
    assert c2.shape == (1000, 2)
    assert np.all(c2[950:] == 0.0)
    stitched = crossfade_chunks([c1, c2], overlap_samples=200)
    assert stitched.shape == (1800, 2)
