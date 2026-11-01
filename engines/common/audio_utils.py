"""Shared audio processing, pitch shift calculation, and VRAM management.

Supports both Cloud GPU servers (A10G, T4, V100) and CPU local/server environments.
"""
import os
import sys
import gc
import math
import logging
import subprocess
from typing import Tuple, List, Dict, Any, Optional

logger = logging.getLogger("VocalMorph.AudioUtils")


def is_cuda_available() -> bool:
    """Safely checks if PyTorch has access to an active CUDA GPU device."""
    try:
        import torch
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def clean_vram():
    """Immediately flushes GPU VRAM and triggers Python garbage collection.

    Safe on both GPU and CPU systems.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def wait_for_vram(min_free_gb: float = 3.5, timeout: int = 45):
    """Waits until sufficient GPU memory is released by previous subprocesses.

    On CPU machines, exits immediately without blocking.
    """
    if not is_cuda_available():
        return

    import time
    import torch

    t0 = time.time()
    while time.time() - t0 < timeout:
        clean_vram()
        try:
            free_bytes = torch.cuda.mem_get_info()[0]
            if free_bytes / (1024**3) >= min_free_gb:
                return
        except Exception:
            return
        time.sleep(2)
    clean_vram()


def transcode_to_clean_wav(input_path: str, output_wav_path: str, sr: int = 44100):
    """Decodes any uploaded audio format to a pristine 44.1kHz 16-bit WAV file."""
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-ar", str(sr), "-ac", "2",
        "-c:a", "pcm_s16le", output_wav_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transcode failed: {res.stderr[-300:]}")


def validate_audio_44k(path: str) -> bool:
    """Validates that a path points to a readable, non-empty audio file."""
    if not os.path.isfile(path) or os.path.getsize(path) < 100:
        return False
    try:
        import soundfile as sf
        return sf.info(path).duration > 0.1
    except Exception:
        return False


def prepare_reference_voice(
    ref_path: str,
    cleaned_out_path: str,
    sr: int = 44100,
    min_speech_sec: float = 3.0
) -> Tuple[str, Dict[str, Any]]:
    """Cleans reference voice sample, isolates active voiced speech, and normalizes."""
    import numpy as np
    import soundfile as sf
    import librosa
    import noisereduce as nr
    from scipy.signal import butter, sosfilt

    y, _ = librosa.load(ref_path, sr=sr, mono=True)
    clipping_ratio = float(np.mean(np.abs(y) >= 0.999))
    sos = butter(4, 80.0, btype="highpass", fs=sr, output="sos")
    y_filtered = sosfilt(sos, y)
    y_clean = nr.reduce_noise(y=y_filtered, sr=sr, stationary=True, prop_decrease=0.75)

    intervals = librosa.effects.split(y_clean, top_db=25)
    voiced_segments = [y_clean[s:e] for s, e in intervals if (e - s) >= int(0.12 * sr)]
    if not voiced_segments:
        raise ValueError("No voiced vocal phrases detected in reference audio.")

    voiced = np.concatenate(voiced_segments)
    voiced_duration = len(voiced) / sr
    if voiced_duration < min_speech_sec:
        raise ValueError(
            f"Insufficient active speech: found {voiced_duration:.1f}s (min required: {min_speech_sec}s)."
        )

    target_samples = int(18.0 * sr)
    window = voiced[:target_samples] if len(voiced) > target_samples else voiced
    peak = np.max(np.abs(window))
    if peak > 0:
        window = window / peak * 0.891

    sf.write(cleaned_out_path, window, sr)
    stats = {
        "voiced_duration_sec": round(voiced_duration, 2),
        "clipping_ratio": round(clipping_ratio, 4),
        "cleaned_peak_dbfs": round(float(20 * np.log10(np.max(np.abs(window)) + 1e-9)), 2)
    }
    return cleaned_out_path, stats


def estimate_pitch_torchcrepe(audio_path: str, device: Optional[str] = None) -> float:
    """Estimates the median F0 pitch in Hz using TorchCrepe.

    Automatically uses GPU if available, else falls back cleanly to CPU.
    """
    try:
        import torch
        import torchcrepe
        import librosa
        import numpy as np

        if device is None:
            device = "cuda" if is_cuda_available() else "cpu"

        y, sr = librosa.load(audio_path, sr=16000, mono=True, duration=45.0)
        audio_tensor = torch.tensor(y).unsqueeze(0).to(device)
        pitch, periodicity = torchcrepe.predict(
            audio_tensor, sr, hop_length=160, fmin=60.0, fmax=650.0,
            model="tiny", batch_size=2048, device=device, return_periodicity=True
        )
        f0 = pitch.squeeze(0).cpu().numpy()
        conf = periodicity.squeeze(0).cpu().numpy()
        valid = f0[(conf >= 0.45) & (f0 > 65.0)]
        return float(np.median(valid)) if len(valid) >= 10 else 0.0
    except Exception as e:
        logger.warning(f"[Pitch Track] torchcrepe failed ({e}); returning 0.0")
        return 0.0


def compute_smart_key_shift(
    src_vocals: str,
    target_sample: str,
    user_shift: int = 0,
    reference_type: str = "singing"
) -> Tuple[int, List[str]]:
    """Calculates semitone shift capped at [-7, +7] semitones.

    For speaking references, scales estimated singing F0 by 1.25x with a +-5 st dead-zone.
    """
    MAX_SHIFT = 7
    warnings: List[str] = []
    if user_shift != 0:
        return user_shift, warnings

    device = "cuda" if is_cuda_available() else "cpu"
    src_f0 = estimate_pitch_torchcrepe(src_vocals, device=device)
    ref_f0 = estimate_pitch_torchcrepe(target_sample, device=device)
    if src_f0 <= 0 or ref_f0 <= 0:
        return 0, warnings

    est_singing_f0 = ref_f0 * 1.25 if reference_type == "speaking" else ref_f0
    raw_gap = 12.0 * math.log2(est_singing_f0 / src_f0)

    if reference_type == "speaking" and abs(raw_gap) <= 5.0:
        return 0, warnings

    shift = int(round(raw_gap))
    unclamped = shift
    shift = max(-MAX_SHIFT, min(MAX_SHIFT, shift))
    if unclamped != shift or abs(shift) > 5:
        warn_msg = (
            f"The pitch range difference between reference and song is large. "
            f"A shift of {shift:+d} semitones was applied; naturalness may be affected."
        )
        warnings.append(warn_msg)
    return shift, warnings


def master_and_mix_track(
    converted_vocals_path: str,
    instrumental_path: str,
    backing_vocals_path: Optional[str] = None,
    out_wav: Optional[str] = None,
    out_mp3: Optional[str] = None,
    sr: int = 44100,
    target_lufs: float = -14.0
) -> Tuple[str, str]:
    """Combines converted vocal and untouched instrumental with studio mastering."""
    import numpy as np
    import soundfile as sf
    import librosa
    import pyloudnorm as pyln
    from scipy.signal import butter, sosfilt, fftconvolve
    from scipy.ndimage import uniform_filter1d

    lead, _ = librosa.load(converted_vocals_path, sr=sr, mono=False)
    inst, _ = librosa.load(instrumental_path, sr=sr, mono=False)
    lead = np.column_stack([lead, lead]) if lead.ndim == 1 else lead.T
    inst = np.column_stack([inst, inst]) if inst.ndim == 1 else inst.T

    # Backing vocals remain untouched in their original key
    if backing_vocals_path and os.path.exists(backing_vocals_path):
        bv, _ = librosa.load(backing_vocals_path, sr=sr, mono=False)
        bv = np.column_stack([bv, bv]) if bv.ndim == 1 else bv.T
        n_bv = min(len(inst), len(bv))
        inst[:n_bv] += bv[:n_bv] * 0.79

    n = min(len(lead), len(inst))
    lead, inst = lead[:n], inst[:n]

    # De-esser & compression
    sos_hp = butter(4, 80.0, btype="highpass", fs=sr, output="sos")
    sos_band = butter(3, [5500.0, 9500.0], btype="bandpass", fs=sr, output="sos")
    for ch in (0, 1):
        ch_v = sosfilt(sos_hp, lead[:, ch])
        sib = sosfilt(sos_band, ch_v)
        env = uniform_filter1d(np.abs(sib), size=64, mode="constant")
        thresh = (np.sqrt(np.mean(ch_v**2)) + 1e-9) * 1.8
        gain = np.where(env > thresh, thresh / (env + 1e-9), 1.0)
        deessed = (ch_v - sib) + (sib * gain)
        rms = np.sqrt(uniform_filter1d(deessed**2, size=512, mode="constant") + 1e-9)
        lvl_db = 20 * np.log10(rms + 1e-9)
        g_db = np.zeros_like(lvl_db)
        over = lvl_db > -18.0
        g_db[over] = (-18.0 + (lvl_db[over] - (-18.0)) / 2.5) - lvl_db[over]
        lead[:, ch] = deessed * (10 ** (g_db / 20.0))

    # Plate reverb
    n_rev = int(sr * 0.80)
    t = np.linspace(0, 0.80, n_rev)
    rng = np.random.default_rng(1234)
    sos_lp = butter(2, 3500.0, btype="lowpass", fs=sr, output="sos")
    ir_l = sosfilt(sos_lp, rng.normal(0, 1, n_rev) * np.exp(-6.5 * t))
    ir_r = sosfilt(sos_lp, rng.normal(0, 1, n_rev) * np.exp(-6.5 * t))
    sos_hpr = butter(2, 220.0, btype="highpass", fs=sr, output="sos")
    wet = np.column_stack([
        sosfilt(sos_hpr, fftconvolve(lead[:, 0], ir_l, mode="full")[:len(lead)]),
        sosfilt(sos_hpr, fftconvolve(lead[:, 1], ir_r, mode="full")[:len(lead)])
    ])
    p = np.max(np.abs(wet))
    if p > 0:
        wet = wet / p * np.max(np.abs(lead))
    lead_fx = lead * 0.92 + wet * 0.08

    # Sidechain ducking
    rms_l = uniform_filter1d(np.sqrt(np.mean(lead**2, axis=1)), size=int(0.08 * sr), mode="constant")
    inst = inst * np.where(rms_l > 0.02, 0.84, 1.0)[:, None]
    mixed = lead_fx * 1.12 + inst * 0.88

    meter = pyln.Meter(sr)
    try:
        loud = meter.integrated_loudness(mixed)
        if not (np.isnan(loud) or np.isneginf(loud)):
            mixed = pyln.normalize.loudness(mixed, loud, target_lufs)
    except Exception as e:
        logger.warning(f"[Mastering] Loudness warning: {e}")

    ceiling = 10 ** (-1.0 / 20.0)
    p_mix = np.max(np.abs(mixed))
    if p_mix > ceiling:
        mixed = mixed / p_mix * ceiling

    sf.write(out_wav, mixed, sr, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", out_wav, "-codec:a", "libmp3lame", "-b:a", "320k", out_mp3],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_wav, out_mp3
