"""Phase 4–5 SFT + Mix-Aware Flow-GRPO training CLI for Hybrid SVC."""
import os
import json
import argparse
import logging
from typing import List, Dict
import numpy as np
import torch
from .residual_dit import ResidualConditioningBridge, compute_energy_balanced_flow_loss
from .rewards import compute_grpo_advantages

logger = logging.getLogger("VocalMorph.HybridSVC.Train")


def run_sft_step(
    model: ResidualConditioningBridge,
    optimizer: torch.optim.Optimizer,
    scaffold_mel: torch.Tensor,
    target_mel: torch.Tensor,
    content_tokens: torch.Tensor,
    speaker_emb: torch.Tensor,
) -> float:
    """Executes one rectified-flow SFT optimization step on residual target_mel - scaffold_mel."""
    model.train()
    optimizer.zero_grad()

    residual_target = target_mel - scaffold_mel
    bsz = residual_target.shape[0]
    noise = torch.randn_like(residual_target)
    t = torch.rand(bsz, 1, device=residual_target.device)
    t_view = t.view(bsz, 1, 1)

    x_t = (1.0 - t_view) * noise + t_view * residual_target
    target_vel = residual_target - noise
    pred_vel = model(x_t, scaffold_mel, content_tokens, speaker_emb, t)

    loss, _ = compute_energy_balanced_flow_loss(pred_vel, target_vel)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


def run_grpo_step(
    model: ResidualConditioningBridge,
    optimizer: torch.optim.Optimizer,
    scaffold_mel: torch.Tensor,
    content_tokens: torch.Tensor,
    speaker_emb: torch.Tensor,
    group_rewards: np.ndarray,
    clip_eps: float = 0.2,
) -> float:
    """Applies one Group Relative Policy Optimization update over trajectory group scores."""
    advantages = compute_grpo_advantages(group_rewards)
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=scaffold_mel.device)

    model.train()
    optimizer.zero_grad()

    bsz = scaffold_mel.shape[0]
    noise = torch.randn_like(scaffold_mel)
    t = torch.full((bsz, 1), 0.5, device=scaffold_mel.device)
    pred_vel = model(noise, scaffold_mel, content_tokens, speaker_emb, t)

    # Surrogate policy objective weighted by normalized group advantage
    log_prob_proxy = -0.5 * (pred_vel ** 2).mean(dim=(1, 2))
    clamped_adv = torch.clamp(adv_t, -1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -(clamped_adv * log_prob_proxy).mean()
    pg_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(pg_loss.item())


def load_manifest(manifest_path: str) -> List[Dict[str, str]]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("Training manifest must be a non-empty JSON list.")
    return data


def main():
    parser = argparse.ArgumentParser(description="Train DDSP-Scaffolded Residual DiT + Flow-GRPO")
    parser.add_argument("--manifest", required=True, help="JSON manifest of {vocal, inst, ref} paths")
    parser.add_argument("--output-dir", default="models/hybrid_svc", help="Checkpoint output dir")
    parser.add_argument("--steps", type=int, default=2000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--mode", choices=["sft", "grpo"], default="sft", help="Training stage")
    parser.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Run a synthetic zero-tensor dry-run loop to verify gradients and checkpoint saving",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    manifest = load_manifest(args.manifest)
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loaded {len(manifest)} training entries on device={device} (mode={args.mode}).")

    if not args.synthetic_smoke_test:
        missing = [
            entry.get(k)
            for entry in manifest
            for k in ("vocal", "ref")
            if not entry.get(k) or not os.path.isfile(entry[k])
        ]
        if missing:
            raise FileNotFoundError(f"Manifest audio files missing: {missing[:3]}")
        raise RuntimeError(
            "Pre-extracted mel/Whisper token feature caches are required for full GPU training; "
            "pass --synthetic-smoke-test to run a dry-run gradient/checkpoint verification."
        )

    model = ResidualConditioningBridge().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    for step in range(1, min(args.steps, 5) + 1):
        scaf = torch.zeros((2, 64, 128), device=device)
        tgt = torch.zeros((2, 64, 128), device=device)
        tok = torch.zeros((2, 64, 256), device=device)
        spk = torch.zeros((2, 192), device=device)
        if args.mode == "sft":
            val = run_sft_step(model, optimizer, scaf, tgt, tok, spk)
        else:
            val = run_grpo_step(model, optimizer, scaf, tok, spk, np.array([0.8, 0.4]))
        logger.info(f"Step {step} ({args.mode}) loss={val:.5f}")

    ckpt_path = os.path.join(args.output_dir, f"hybrid_bridge_{args.mode}.pt")
    torch.save({"model_state_dict": model.state_dict(), "mode": args.mode}, ckpt_path)
    logger.info(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
