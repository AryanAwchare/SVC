"""Speaker tessitura, speaking-to-singing register, and formant scaling adapter."""
from dataclasses import dataclass
from typing import Tuple, List
import math
import numpy as np


@dataclass
class SpeakerTessituraProfile:
    median_f0_hz: float
    p10_f0_hz: float
    p90_f0_hz: float
    estimated_singing_f0_hz: float
    formant_scale: float
    is_speaking_ref: bool


def extract_tessitura_profile(
    f0_hz: np.ndarray,
    reference_type: str = "singing",
) -> SpeakerTessituraProfile:
    """Summarizes vocal register percentiles and speaking-to-singing center pitch."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    voiced = f0[f0 > 45.0]
    if voiced.size < 4:
        return SpeakerTessituraProfile(0.0, 0.0, 0.0, 0.0, 1.0, reference_type == "speaking")

    med = float(np.median(voiced))
    p10 = float(np.percentile(voiced, 10))
    p90 = float(np.percentile(voiced, 90))
    is_speaking = reference_type.lower() == "speaking"
    est_singing = med * 1.25 if is_speaking else med
    # Gentle vocal-tract formant scaling proxy anchored around 180 Hz neutral pitch
    formant_scale = float(np.clip((est_singing / 180.0) ** 0.12, 0.88, 1.14))

    return SpeakerTessituraProfile(
        median_f0_hz=round(med, 2),
        p10_f0_hz=round(p10, 2),
        p90_f0_hz=round(p90, 2),
        estimated_singing_f0_hz=round(est_singing, 2),
        formant_scale=round(formant_scale, 4),
        is_speaking_ref=is_speaking,
    )


def compute_register_shift_st(
    src_profile: SpeakerTessituraProfile,
    tgt_profile: SpeakerTessituraProfile,
    allow_instrumental_shift: bool = True,
) -> Tuple[int, int, List[str]]:
    """Computes chroma-locked (vocal_shift, instrumental_shift, warnings) from tessitura profiles."""
    warnings: List[str] = []
    if src_profile.median_f0_hz <= 0 or tgt_profile.estimated_singing_f0_hz <= 0:
        return 0, 0, warnings

    raw_gap = 12.0 * math.log2(tgt_profile.estimated_singing_f0_hz / src_profile.median_f0_hz)
    if tgt_profile.is_speaking_ref and abs(raw_gap) <= 5.0:
        return 0, 0, warnings

    if abs(raw_gap) >= 7.0:
        oct_shift = 12 if raw_gap > 0 else -12
        warnings.append(f"Selected octave-locked register shift ({oct_shift:+d} st).")
        return oct_shift, 0, warnings

    rounded = int(round(raw_gap))
    if abs(rounded) >= 3 and allow_instrumental_shift:
        joint = max(-4, min(4, rounded))
        warnings.append(f"Selected key-locked joint vocal+instrumental shift ({joint:+d} st).")
        return joint, joint, warnings

    return 0, 0, warnings
