"""Shared audio processing, pitch shift calculation, and VRAM management.

Supports both Cloud GPU servers (A10G, T4, V100) and CPU local/server environments.
"""
import os
import sys
import gc
import json
import math
import shutil
import tempfile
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


def inspect_audio_container(path: str) -> Dict[str, Any]:
    """Inspects an audio file container via ffprobe (with soundfile fallback).

    Raises ValueError if the file does not contain a valid audio stream.
    """
    if not os.path.isfile(path) or os.path.getsize(path) < 64:
        raise ValueError("Uploaded file is empty or missing.")

    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        res = subprocess.run(
            [
                ffprobe_bin, "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", path
            ],
            capture_output=True, text=True, timeout=30
        )
        if res.returncode != 0:
            raise ValueError("Invalid or corrupted audio container (ffprobe failed).")
        try:
            meta = json.loads(res.stdout or "{}")
        except json.JSONDecodeError as e:
            raise ValueError("Failed to parse ffprobe audio metadata.") from e

        streams = [s for s in meta.get("streams", []) if s.get("codec_type") == "audio"]
        if not streams:
            raise ValueError("No audio stream found inside uploaded file.")
        fmt = meta.get("format", {})
        dur_raw = fmt.get("duration") or streams[0].get("duration") or 0
        duration = float(dur_raw)
        if duration <= 0.1:
            raise ValueError("Audio duration is too short or unreadable.")
        return {
            "duration_sec": duration,
            "sample_rate": int(streams[0].get("sample_rate") or 0),
            "channels": int(streams[0].get("channels") or 0),
            "codec": streams[0].get("codec_name", "unknown"),
            "format_name": fmt.get("format_name", "unknown"),
        }

    try:
        import soundfile as sf
        info = sf.info(path)
        if info.duration <= 0.1:
            raise ValueError("Audio duration is too short.")
        return {
            "duration_sec": float(info.duration),
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "codec": info.subtype,
            "format_name": info.format,
        }
    except Exception as e:
        raise ValueError(f"Unsupported or corrupted audio file: {e}") from e


def ensure_stereo(audio_arr: Any) -> Any:
    """Normalizes 1D or 2D audio arrays (channel-first or sample-first) to (N, 2) stereo."""
    import numpy as np

    arr = np.asarray(audio_arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim == 2:
        # librosa.load(..., mono=False) returns (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        if arr.shape[1] == 1:
            return np.column_stack([arr[:, 0], arr[:, 0]])
        return arr[:, :2]
    raise ValueError(f"Unexpected audio tensor rank: {arr.ndim}")


def crossfade_chunks(chunks: List[Any], overlap_samples: int) -> Any:
    """Stitches audio chunks using unity-gain linear crossfade: w1(t) + w2(t) = 1.0."""
    import numpy as np

    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    if len(chunks) == 1 or overlap_samples <= 0:
        return np.concatenate(chunks, axis=0)

    out = np.asarray(chunks[0], dtype=np.float32).copy()
    for nxt_raw in chunks[1:]:
        nxt = np.asarray(nxt_raw, dtype=np.float32)
        fade_len = min(overlap_samples, len(out), len(nxt))
        if fade_len <= 0:
            out = np.concatenate([out, nxt], axis=0)
            continue
        t = np.linspace(0.0, 1.0, fade_len, endpoint=False, dtype=np.float32)
        w1 = 1.0 - t
        w2 = t
        if out.ndim == 2:
            w1 = w1[:, None]
            w2 = w2[:, None]
        blended = out[-fade_len:] * w1 + nxt[:fade_len] * w2
        out = np.concatenate([out[:-fade_len], blended, nxt[fade_len:]], axis=0)
    return out


def split_audio_array_at_silence(
    audio_arr: Any,
    sr: int = 44100,
    min_chunk_sec: float = 10.0,
    max_chunk_sec: float = 24.0,
    overlap_sec: float = 0.75,
) -> List[Tuple[Any, int, int]]:
    """Splits a long audio array into overlapping chunks at minimum-RMS phrase boundaries."""
    import numpy as np

    arr = np.asarray(audio_arr, dtype=np.float32)
    n_samples = arr.shape[0]
    max_samples = int(max_chunk_sec * sr)
    min_samples = int(min_chunk_sec * sr)
    overlap_samples = int(overlap_sec * sr)

    if n_samples <= max_samples or max_samples <= min_samples:
        return [(arr, 0, n_samples)]

    mono = arr.mean(axis=1) if arr.ndim == 2 else arr
    search_radius = int(2.0 * sr)
    win = max(1, int(0.05 * sr))

    chunks: List[Tuple[Any, int, int]] = []
    start = 0
    while start < n_samples:
        if n_samples - start <= max_samples:
            chunks.append((arr[start:n_samples], start, n_samples))
            break

        ideal_end = start + max_samples
        lo = max(start + min_samples, ideal_end - search_radius)
        hi = min(n_samples, ideal_end)
        if hi <= lo + win:
            split_pt = ideal_end
        else:
            seg = np.abs(mono[lo:hi])
            # Sliding energy sum to pick the quietest breath/pause boundary
            kernel = np.ones(win, dtype=np.float32)
            energy = np.convolve(seg ** 2, kernel, mode="valid")
            split_pt = lo + int(np.argmin(energy)) + (win // 2)

        chunks.append((arr[start:split_pt], start, split_pt))
        next_start = max(start + 1, split_pt - overlap_samples)
        start = next_start

    return chunks


def split_audio_at_silence(
    audio_path: str,
    out_dir: str,
    sr: int = 44100,
    min_chunk_sec: float = 10.0,
    max_chunk_sec: float = 24.0,
    overlap_sec: float = 0.75,
) -> List[Tuple[str, int, int]]:
    """Writes phrase-aligned overlapping WAV chunks for long vocal tracks."""
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    y, file_sr = sf.read(audio_path, always_2d=False)
    if file_sr != sr:
        import librosa
        y_cf, _ = librosa.load(audio_path, sr=sr, mono=False)
        y = ensure_stereo(y_cf)

    segments = split_audio_array_at_silence(
        y, sr=sr, min_chunk_sec=min_chunk_sec, max_chunk_sec=max_chunk_sec, overlap_sec=overlap_sec
    )
    out: List[Tuple[str, int, int]] = []
    for idx, (seg, s_idx, e_idx) in enumerate(segments):
        chunk_path = os.path.join(out_dir, f"chunk_{idx:03d}.wav")
        sf.write(chunk_path, seg, sr, subtype="PCM_16")
        out.append((chunk_path, s_idx, e_idx))
    return out


def _align_chunk_length(audio: Any, target_len: int) -> Any:
    """Trims or zero-pads a stereo (N, 2) chunk to match target_len samples."""
    import numpy as np

    if target_len <= 0 or len(audio) == target_len:
        return audio
    if len(audio) > target_len:
        return audio[:target_len]
    pad_len = target_len - len(audio)
    if audio.ndim == 2:
        return np.pad(audio, ((0, pad_len), (0, 0)), mode="constant")
    return np.pad(audio, (0, pad_len), mode="constant")


def stitch_chunk_files(
    chunk_paths: List[str],
    out_wav: str,
    overlap_sec: float = 0.75,
    sr: int = 44100,
    expected_lengths: Optional[List[int]] = None,
) -> str:
    """Loads converted chunk WAVs and stitches them with unity-gain crossfade."""
    import soundfile as sf

    loaded = []
    for idx, p in enumerate(chunk_paths):
        y, file_sr = sf.read(p, always_2d=False)
        if file_sr != sr:
            import librosa
            y_cf, _ = librosa.load(p, sr=sr, mono=False)
            y = ensure_stereo(y_cf)
        else:
            y = ensure_stereo(y)
        if expected_lengths and idx < len(expected_lengths):
            y = _align_chunk_length(y, int(expected_lengths[idx]))
        loaded.append(y)

    stitched = crossfade_chunks(loaded, int(overlap_sec * sr))
    sf.write(out_wav, stitched, sr, subtype="PCM_16")
    return out_wav


def pitch_shift_rubberband(input_wav: str, output_wav: str, semitones: int) -> bool:
    """Pitch-shifts an audio stem cleanly using rubberband CLI without altering tempo."""
    if semitones == 0:
        shutil.copy2(input_wav, output_wav)
        return True
    rb_bin = shutil.which("rubberband")
    if not rb_bin:
        return False
    res = subprocess.run(
        [rb_bin, "--crisp", "5", "--formant", "-p", str(semitones), input_wav, output_wav],
        capture_output=True, text=True, timeout=300
    )
    return res.returncode == 0 and os.path.isfile(output_wav)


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


def optimize_register_and_key_shift(
    src_vocals: str,
    target_sample: str,
    user_shift: int = 0,
    reference_type: str = "singing",
    allow_instrumental_shift: bool = True
) -> Tuple[int, int, List[str]]:
    """Computes key-locked vocal & instrumental semitone shifts.

    Returns (vocal_shift, instrumental_shift, warnings) so converted vocals never
    clash harmonically with the accompaniment.
    """
    warnings: List[str] = []
    if user_shift != 0:
        clamped = max(-12, min(12, int(user_shift)))
        if abs(clamped) not in (0, 12):
            warnings.append(
                f"Manual pitch shift ({clamped:+d} st) applied to vocals only; "
                "use ±12 st for octave-locked key matching."
            )
        return clamped, 0, warnings

    device = "cuda" if is_cuda_available() else "cpu"
    src_f0 = estimate_pitch_torchcrepe(src_vocals, device=device)
    ref_f0 = estimate_pitch_torchcrepe(target_sample, device=device)
    if src_f0 <= 0 or ref_f0 <= 0:
        return 0, 0, warnings

    est_singing_f0 = ref_f0 * 1.25 if reference_type == "speaking" else ref_f0
    raw_gap = 12.0 * math.log2(est_singing_f0 / src_f0)

    if reference_type == "speaking" and abs(raw_gap) <= 5.0:
        return 0, 0, warnings

    # Octave-lock when gap is near a full octave (>= 7 semitones) so backing track stays untouched
    if abs(raw_gap) >= 7.0:
        oct_shift = 12 if raw_gap > 0 else -12
        warnings.append(f"Applied key-locked {oct_shift:+d} st octave shift to match vocal register.")
        return oct_shift, 0, warnings

    # Moderate cross-register gap (3..6 st): jointly shift instrumental if rubberband is available
    rounded = int(round(raw_gap))
    if abs(rounded) >= 3 and allow_instrumental_shift and shutil.which("rubberband"):
        inst_shift = max(-4, min(4, rounded))
        warnings.append(
            f"Applied key-locked joint shift ({inst_shift:+d} st) to vocals and instrumental via Rubber Band."
        )
        return inst_shift, inst_shift, warnings

    return 0, 0, warnings


def master_and_mix_track(
    converted_vocals_path: str,
    instrumental_path: str,
    backing_vocals_path: Optional[str] = None,
    out_wav: Optional[str] = None,
    out_mp3: Optional[str] = None,
    sr: int = 44100,
    target_lufs: float = -14.0,
    original_lead_path: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """Combines converted vocal and untouched instrumental with studio mastering."""
    if not out_wav and not out_mp3:
        raise ValueError("At least one of out_wav or out_mp3 must be provided.")

    import numpy as np
    import soundfile as sf
    import librosa
    import pyloudnorm as pyln
    from scipy.signal import butter, sosfilt, fftconvolve
    from scipy.ndimage import uniform_filter1d

    lead_raw, _ = librosa.load(converted_vocals_path, sr=sr, mono=False)
    inst_raw, _ = librosa.load(instrumental_path, sr=sr, mono=False)
    lead = ensure_stereo(lead_raw)
    inst = ensure_stereo(inst_raw)

    # Backing vocals remain in key with the instrumental
    if backing_vocals_path and os.path.exists(backing_vocals_path):
        bv_raw, _ = librosa.load(backing_vocals_path, sr=sr, mono=False)
        bv = ensure_stereo(bv_raw)
        n_bv = min(len(inst), len(bv))
        if n_bv > 0:
            inst[:n_bv] += bv[:n_bv] * 0.79

    n = min(len(lead), len(inst))
    if n <= 0:
        raise ValueError("Cannot master empty audio stem (zero samples).")
    lead, inst = lead[:n].copy(), inst[:n].copy()

    # Optional dynamic RMS envelope matching against original lead vocal
    if original_lead_path and os.path.exists(original_lead_path):
        try:
            orig_raw, _ = librosa.load(original_lead_path, sr=sr, mono=False)
            orig = ensure_stereo(orig_raw)[:n]
            win = max(1, int(0.05 * sr))
            orig_env = np.sqrt(uniform_filter1d(np.mean(orig**2, axis=1), size=win, mode="constant") + 1e-9)
            conv_env = np.sqrt(uniform_filter1d(np.mean(lead**2, axis=1), size=win, mode="constant") + 1e-9)
            gain_curve = np.clip(orig_env / conv_env, 0.5, 2.0)
            lead = lead * gain_curve[:, None]
        except Exception as e:
            logger.debug(f"Envelope match notice: {e}")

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
    p_mix = float(np.max(np.abs(mixed)))
    if p_mix > ceiling:
        # Smooth soft-knee peak limiter above 75% of ceiling preserves integrated -14 LUFS loudness
        thresh = ceiling * 0.75
        headroom = ceiling - thresh
        abs_x = np.abs(mixed)
        over = abs_x > thresh
        limited = mixed.copy()
        limited[over] = np.sign(mixed[over]) * (
            thresh + headroom * np.tanh((abs_x[over] - thresh) / headroom)
        )
        mixed = np.clip(limited, -ceiling, ceiling)

    temp_wav = None
    wav_target = out_wav
    if wav_target is None:
        fd, temp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        wav_target = temp_wav

    try:
        sf.write(wav_target, mixed, sr, subtype="PCM_16")
        if out_mp3:
            subprocess.run(
                ["ffmpeg", "-y", "-i", wav_target, "-codec:a", "libmp3lame", "-b:a", "320k", out_mp3],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
            )
    finally:
        if temp_wav and os.path.exists(temp_wav):
            os.remove(temp_wav)

    return out_wav, out_mp3
