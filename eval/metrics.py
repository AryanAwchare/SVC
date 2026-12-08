"""Objective acoustic and mix-quality metrics for SVC benchmarking."""
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import numpy as np


@dataclass
class BenchmarkRecord:
    track_id: str
    engine: str
    f0_rmse_cents: Optional[float]
    vuv_accuracy: Optional[float]
    spectral_convergence: float
    bleed_leakage_ratio: Optional[float]
    peak_dbfs: float
    clipping_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_f0_rmse_cents(f0_ref_hz: np.ndarray, f0_pred_hz: np.ndarray) -> tuple[float, float]:
    """Computes pitch RMSE in cents on jointly voiced frames and V/UV agreement rate."""
    ref = np.asarray(f0_ref_hz, dtype=np.float64)
    pred = np.asarray(f0_pred_hz, dtype=np.float64)
    n = min(len(ref), len(pred))
    if n == 0:
        return 0.0, 0.0
    ref, pred = ref[:n], pred[:n]

    ref_voiced = ref > 20.0
    pred_voiced = pred > 20.0
    vuv_acc = float(np.mean(ref_voiced == pred_voiced))

    joint = ref_voiced & pred_voiced
    if not np.any(joint):
        return 0.0, vuv_acc

    cents_err = 1200.0 * np.log2(pred[joint] / ref[joint])
    rmse = float(np.sqrt(np.mean(cents_err ** 2)))
    return round(rmse, 3), round(vuv_acc, 4)


def compute_spectral_convergence(ref_audio: np.ndarray, pred_audio: np.ndarray, n_fft: int = 2048) -> float:
    """Computes magnitude STFT Frobenius-norm spectral convergence (lower is closer)."""
    from scipy.signal import stft

    r = np.asarray(ref_audio, dtype=np.float64).reshape(-1)
    p = np.asarray(pred_audio, dtype=np.float64).reshape(-1)
    n = min(len(r), len(p))
    if n < 64:
        return 0.0
    r, p = r[:n], p[:n]

    nperseg = min(n_fft, n)
    _, _, Zr = stft(r, nperseg=nperseg)
    _, _, Zp = stft(p, nperseg=nperseg)
    mag_r = np.abs(Zr)
    mag_p = np.abs(Zp)
    denom = np.linalg.norm(mag_r)
    if denom < 1e-9:
        return 0.0
    return round(float(np.linalg.norm(mag_r - mag_p) / denom), 5)


def compute_bleed_leakage_ratio(converted_vocal: np.ndarray, instrumental: np.ndarray) -> float:
    """Estimates normalized zero-lag energy correlation between converted vocal and instrumental."""
    v = np.asarray(converted_vocal, dtype=np.float64).reshape(-1)
    inst = np.asarray(instrumental, dtype=np.float64).reshape(-1)
    n = min(len(v), len(inst))
    if n == 0:
        return 0.0
    v, inst = v[:n], inst[:n]
    denom = np.linalg.norm(v) * np.linalg.norm(inst)
    if denom < 1e-9:
        return 0.0
    return round(float(abs(np.dot(v, inst)) / denom), 5)


def compute_clipping_and_peak_db(audio: np.ndarray) -> tuple[float, float]:
    """Returns (peak_dbfs, clipping_ratio) for an audio array."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -120.0, 0.0
    peak = float(np.max(np.abs(arr)))
    peak_db = round(float(20.0 * np.log10(peak + 1e-9)), 2)
    clip_ratio = round(float(np.mean(np.abs(arr) >= 0.999)), 6)
    return peak_db, clip_ratio


def evaluate_pair(
    track_id: str,
    engine: str,
    ref_vocal: np.ndarray,
    converted_vocal: np.ndarray,
    instrumental: Optional[np.ndarray] = None,
    f0_ref_hz: Optional[np.ndarray] = None,
    f0_pred_hz: Optional[np.ndarray] = None,
) -> BenchmarkRecord:
    """Computes full objective metric scorecard for a single converted vocal pair."""
    f0_rmse: Optional[float] = None
    vuv_acc: Optional[float] = None
    if f0_ref_hz is not None and f0_pred_hz is not None:
        f0_rmse, vuv_acc = compute_f0_rmse_cents(f0_ref_hz, f0_pred_hz)

    sc = compute_spectral_convergence(ref_vocal, converted_vocal)
    bleed = compute_bleed_leakage_ratio(converted_vocal, instrumental) if instrumental is not None else None
    peak_db, clip_ratio = compute_clipping_and_peak_db(converted_vocal)

    return BenchmarkRecord(
        track_id=track_id,
        engine=engine,
        f0_rmse_cents=f0_rmse,
        vuv_accuracy=vuv_acc,
        spectral_convergence=sc,
        bleed_leakage_ratio=bleed,
        peak_dbfs=peak_db,
        clipping_ratio=clip_ratio,
    )
