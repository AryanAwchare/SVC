"""Common audio and VRAM utilities for voice conversion engines."""
from .audio_utils import (
    clean_vram,
    wait_for_vram,
    transcode_to_clean_wav,
    validate_audio_44k,
    inspect_audio_container,
    ensure_stereo,
    crossfade_chunks,
    split_audio_array_at_silence,
    split_audio_at_silence,
    stitch_chunk_files,
    pitch_shift_rubberband,
    prepare_reference_voice,
    estimate_pitch_torchcrepe,
    compute_smart_key_shift,
    optimize_register_and_key_shift,
    master_and_mix_track,
)

__all__ = [
    "clean_vram",
    "wait_for_vram",
    "transcode_to_clean_wav",
    "validate_audio_44k",
    "inspect_audio_container",
    "ensure_stereo",
    "crossfade_chunks",
    "split_audio_array_at_silence",
    "split_audio_at_silence",
    "stitch_chunk_files",
    "pitch_shift_rubberband",
    "prepare_reference_voice",
    "estimate_pitch_torchcrepe",
    "compute_smart_key_shift",
    "optimize_register_and_key_shift",
    "master_and_mix_track",
]

