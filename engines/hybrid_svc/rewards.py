"""Mix-aware and bleed-invariant reward functions for Flow-GRPO alignment."""
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import numpy as np


@dataclass
class MixRewardWeights:
    w_timbre: float = 0.35
    w_pitch: float = 0.30
    w_bleed: float = 0.20
    w_mix_clarity: float = 0.15


@dataclass
class RewardBreakdown:
    total: float
    timbre_score: float
    pitch_score: float
    bleed_penalty: float
    mix_clarity_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom < 1e-9:
        return 0.0
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def compute_mix_aware_reward(
    converted_vocal: np.ndarray,
    target_speaker_emb: np.ndarray,
    pred_speaker_emb: np.ndarray,
    source_f0_hz: np.ndarray,
    pred_f0_hz: np.ndarray,
    instrumental: Optional[np.ndarray] = None,
    weights: Optional[MixRewardWeights] = None,
) -> RewardBreakdown:
    """Computes composite Flow-GRPO reward combining timbre, F0 fidelity, bleed, and mix clarity."""
    w = weights or MixRewardWeights()

    # 1. Timbre cosine similarity mapped into [0, 1]
    timbre_score = 0.5 * (_cosine_sim(target_speaker_emb, pred_speaker_emb) + 1.0)

    # 2. Pitch contour fidelity on jointly voiced frames
    f_src = np.asarray(source_f0_hz, dtype=np.float64)
    f_prd = np.asarray(pred_f0_hz, dtype=np.float64)
    n_f0 = min(len(f_src), len(f_prd))
    if n_f0 > 0:
        joint = (f_src[:n_f0] > 30.0) & (f_prd[:n_f0] > 30.0)
        if np.any(joint):
            cents = np.abs(1200.0 * np.log2(f_prd[:n_f0][joint] / f_src[:n_f0][joint]))
            pitch_score = float(np.exp(-np.mean(cents) / 100.0))
        else:
            pitch_score = 0.0
    else:
        pitch_score = 0.0

    # 3. Source instrumental/reverb bleed penalty & in-mix vocal clarity
    vocal = np.asarray(converted_vocal, dtype=np.float64).reshape(-1)
    if instrumental is not None:
        inst = np.asarray(instrumental, dtype=np.float64).reshape(-1)
        n = min(len(vocal), len(inst))
        if n > 0:
            v_s, i_s = vocal[:n], inst[:n]
            denom = np.linalg.norm(v_s) * np.linalg.norm(i_s)
            bleed_penalty = float(abs(np.dot(v_s, i_s)) / denom) if denom > 1e-9 else 0.0
            v_rms = float(np.sqrt(np.mean(v_s ** 2) + 1e-9))
            i_rms = float(np.sqrt(np.mean(i_s ** 2) + 1e-9))
            # Optimal vocal-to-accompaniment ratio sits around 1.0..1.5 (-0..+3.5 dB over inst)
            ratio = v_rms / i_rms
            mix_clarity = float(np.exp(-((ratio - 1.15) ** 2) / 0.8))
        else:
            bleed_penalty, mix_clarity = 0.0, 0.5
    else:
        bleed_penalty, mix_clarity = 0.0, 1.0

    total = (
        w.w_timbre * timbre_score
        + w.w_pitch * pitch_score
        - w.w_bleed * bleed_penalty
        + w.w_mix_clarity * mix_clarity
    )

    return RewardBreakdown(
        total=round(float(total), 5),
        timbre_score=round(timbre_score, 5),
        pitch_score=round(pitch_score, 5),
        bleed_penalty=round(bleed_penalty, 5),
        mix_clarity_score=round(mix_clarity, 5),
    )


def compute_grpo_advantages(rewards: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalizes a group of trajectory rewards into zero-mean, unit-variance GRPO advantages."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.size <= 1:
        return np.zeros_like(r)
    std = float(np.std(r))
    if std < eps:
        return np.zeros_like(r)
    return (r - float(np.mean(r))) / (std + eps)
