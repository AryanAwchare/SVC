"""Tests for Phase 3 silence chunking and Phase 4–5 Hybrid-SVC (DDSP + Residual DiT + GRPO)."""
import numpy as np
import torch
from fastapi.testclient import TestClient

import app as app_module
from engines.common.audio_utils import split_audio_array_at_silence, crossfade_chunks
from engines.hybrid_svc.ddsp_scaffold import (
    estimate_spectral_envelope,
    synthesize_harmonic_scaffold,
    build_torch_harmonic_layer,
)
from engines.hybrid_svc.f0_adapter import extract_tessitura_profile, compute_register_shift_st
from engines.hybrid_svc.residual_dit import (
    ResidualConditioningBridge,
    compute_energy_balanced_flow_loss,
)
from engines.hybrid_svc.rewards import compute_mix_aware_reward, compute_grpo_advantages
from engines.hybrid_svc.runner import _apply_spectral_formant_guidance
from engines.hybrid_svc.train_grpo import run_sft_step, run_grpo_step
from engines.yingmusic_svc.runner import resolve_yingmusic_config


def test_silence_chunk_split_and_unity_crossfade_roundtrip():
    sr = 44100
    # 30 seconds of signal with quiet pauses at ~12s and ~22s
    t = np.linspace(0, 30.0, 30 * sr, endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    sig[12 * sr:12 * sr + int(0.4 * sr)] *= 0.01
    sig[22 * sr:22 * sr + int(0.4 * sr)] *= 0.01
    stereo = np.column_stack([sig, sig])

    chunks = split_audio_array_at_silence(
        stereo, sr=sr, min_chunk_sec=8.0, max_chunk_sec=14.0, overlap_sec=0.5
    )
    assert len(chunks) >= 3
    stitched = crossfade_chunks([c[0] for c in chunks], overlap_samples=int(0.5 * sr))
    assert stitched.shape == stereo.shape
    assert np.allclose(stitched, stereo, atol=1e-4)


def test_ddsp_harmonic_scaffold_and_torch_gradient_flow():
    sr = 44100
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    ref = 0.4 * np.sin(2 * np.pi * 220.0 * t) + 0.2 * np.sin(2 * np.pi * 440.0 * t)
    env = estimate_spectral_envelope(ref, sr=sr, hop_length=512)
    assert env.ndim == 2 and env.shape[1] == 1025

    f0 = np.full(40, 261.63, dtype=np.float32)
    scaffold = synthesize_harmonic_scaffold(f0, np.mean(env, axis=0, keepdims=True), sr=sr, hop_length=512)
    assert scaffold.shape == (40 * 512,)
    assert not np.isnan(scaffold).any()
    assert np.mean(scaffold ** 2) > 1e-4

    # Differentiable PyTorch HarmonicScaffoldLayer
    layer = build_torch_harmonic_layer(sr=sr, hop_length=512, num_harmonics=16)
    f0_t = torch.full((2, 8), 220.0)
    logits = torch.randn((2, 8, 16), requires_grad=True)
    wav = layer(f0_t, logits)
    assert wav.shape == (2, 8 * 512)
    wav.pow(2).mean().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_f0_tessitura_adapter():
    src = extract_tessitura_profile(np.array([120.0, 125.0, 130.0, 132.0]), reference_type="singing")
    tgt = extract_tessitura_profile(np.array([255.0, 260.0, 265.0, 270.0]), reference_type="singing")
    v_shift, i_shift, _ = compute_register_shift_st(src, tgt)
    assert (v_shift, i_shift) == (12, 0)


def test_residual_dit_sft_and_flow_grpo_updates():
    model = ResidualConditioningBridge(mel_bins=32, content_dim=16, speaker_dim=8, hidden_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    scaf = torch.randn(4, 16, 32)
    tgt = scaf + 0.2 * torch.randn(4, 16, 32)
    tok = torch.randn(4, 16, 16)
    spk = torch.randn(4, 8)

    sft_loss = run_sft_step(model, opt, scaf, tgt, tok, spk)
    assert np.isfinite(sft_loss)

    # Energy-balanced flow loss emphasizes top half of mel bins
    pred_v = torch.zeros(2, 8, 32)
    tgt_v = torch.cat([torch.ones(2, 8, 16), torch.zeros(2, 8, 16)], dim=-1)
    loss_low, _ = compute_energy_balanced_flow_loss(pred_v, tgt_v, high_band_weight=2.0)
    tgt_v_hi = torch.cat([torch.zeros(2, 8, 16), torch.ones(2, 8, 16)], dim=-1)
    loss_high, _ = compute_energy_balanced_flow_loss(pred_v, tgt_v_hi, high_band_weight=2.0)
    assert float(loss_high) > float(loss_low)

    # Mix-aware reward + GRPO advantage normalization
    r_good = compute_mix_aware_reward(
        converted_vocal=np.sin(np.linspace(0, 20, 1000)),
        target_speaker_emb=np.array([1.0, 0.0]),
        pred_speaker_emb=np.array([1.0, 0.0]),
        source_f0_hz=np.array([220.0, 220.0]),
        pred_f0_hz=np.array([220.0, 220.0]),
        instrumental=np.cos(np.linspace(0, 20, 1000)),
    )
    r_bad = compute_mix_aware_reward(
        converted_vocal=np.sin(np.linspace(0, 20, 1000)),
        target_speaker_emb=np.array([1.0, 0.0]),
        pred_speaker_emb=np.array([-1.0, 0.0]),
        source_f0_hz=np.array([220.0, 220.0]),
        pred_f0_hz=np.array([440.0, 440.0]),
        instrumental=np.sin(np.linspace(0, 20, 1000)),
    )
    assert r_good.total > r_bad.total

    adv = compute_grpo_advantages(np.array([r_good.total, r_bad.total, 0.5, 0.3]))
    assert abs(float(np.mean(adv))) < 1e-6
    assert abs(float(np.std(adv)) - 1.0) < 1e-4

    grpo_loss = run_grpo_step(model, opt, scaf, tok, spk, np.array([r_good.total, r_bad.total, 0.5, 0.3]))
    assert np.isfinite(grpo_loss)


def test_hybrid_svc_job_creation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ["storage/uploads", "storage/stems", "storage/outputs", "storage/jobs", "models/presets"]:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    with app_module.jobs_lock:
        app_module.jobs_db.clear()

    client = TestClient(app_module.app)
    res = client.post("/api/jobs", json={"engine": "hybrid-svc", "model_id": "zero-shot"})
    assert res.status_code == 200
    assert res.json()["engine"] == "hybrid-svc"


def test_spectral_formant_guidance_preserves_stereo_and_bounds():
    sr = 44100
    t = np.linspace(0, 0.25, sr // 4, endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2 * np.pi * 220.0 * t) + 0.15 * np.sin(2 * np.pi * 660.0 * t)
    stereo = np.column_stack([sig, sig * 0.8])
    env = np.mean(estimate_spectral_envelope(sig, sr=sr, hop_length=512), axis=0)
    guided = _apply_spectral_formant_guidance(stereo, env, blend=0.12, sr=sr)
    assert guided.shape == stereo.shape
    assert np.isfinite(guided).all()
    assert float(np.max(np.abs(guided))) <= 0.95


def test_yingmusic_config_resolution_prefers_44k_config(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a_wrong.yml").write_text("x: 1\n", encoding="utf-8")
    (tmp_path / "models").mkdir()
    preferred = tmp_path / "models" / "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
    preferred.write_text("sr: 44100\n", encoding="utf-8")
    assert resolve_yingmusic_config(str(tmp_path)) == str(preferred)
