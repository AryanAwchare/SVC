"""Hybrid-SVC package: DDSP harmonic scaffolding, tessitura adaptation, and Flow-GRPO."""
from .ddsp_scaffold import (
    estimate_spectral_envelope,
    synthesize_harmonic_scaffold,
    build_torch_harmonic_layer,
)
from .f0_adapter import (
    SpeakerTessituraProfile,
    extract_tessitura_profile,
    compute_register_shift_st,
)
from .rewards import (
    MixRewardWeights,
    RewardBreakdown,
    compute_mix_aware_reward,
    compute_grpo_advantages,
)

__all__ = [
    "estimate_spectral_envelope",
    "synthesize_harmonic_scaffold",
    "build_torch_harmonic_layer",
    "SpeakerTessituraProfile",
    "extract_tessitura_profile",
    "compute_register_shift_st",
    "MixRewardWeights",
    "RewardBreakdown",
    "compute_mix_aware_reward",
    "compute_grpo_advantages",
]
