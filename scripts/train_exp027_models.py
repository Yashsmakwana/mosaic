"""MOSAIC Experiment 027 — Full-Corpus Tactical Contrastive Training Suite.

Trains preregistered conditions:
- C1: Existing Loss Retraining (T0: pure Smooth L1 value regression, lambda_c = 0.0)
- C2: Contrastive Auxiliary Loss (T1: Smooth L1 + unweighted contrastive margin loss)
- C3: Confidence-Weighted Contrastive Loss (T2: Smooth L1 + confidence-weighted contrastive margin loss)
- C4: Combined Multi-Objective Loss (T3: Smooth L1 + confidence contrastive + policy cross-entropy)

Saves checkpoints to experiments/exp027/checkpoints/
Generates experiments/exp027/training_manifest.json
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mosaic.neural.encoding import encode_board, move_uci_to_index
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp027.train_contrastive")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TacticalContrastiveDataset(Dataset):
    """Memory-efficient pre-encoded contrastive dataset."""

    def __init__(self, jsonl_path: Path):
        self.records: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

        logger.info(f"Pre-encoding {len(self.records)} positions for {jsonl_path.name}...")
        t0 = time.perf_counter()

        self.tensors_sound: List[torch.Tensor] = []
        self.tensors_blunder: List[torch.Tensor] = []
        self.tensors_root: List[torch.Tensor] = []
        self.targets_sound: List[float] = []
        self.confidences: List[float] = []
        self.sound_move_indices: List[int] = []

        for rec in self.records:
            b_root = chess.Board(rec["fen"])
            t_root = encode_board(b_root)

            # Child board after sound move
            m_sound = chess.Move.from_uci(rec["sound_move_uci"])
            b_sound = b_root.copy(stack=False)
            b_sound.push(m_sound)
            t_sound = encode_board(b_sound)

            # Child board after blunder move
            m_blunder = chess.Move.from_uci(rec["blunder_move_uci"])
            b_blunder = b_root.copy(stack=False)
            b_blunder.push(m_blunder)
            t_blunder = encode_board(b_blunder)

            self.tensors_root.append(t_root)
            self.tensors_sound.append(t_sound)
            self.tensors_blunder.append(t_blunder)
            self.targets_sound.append(float(rec["sound_target_eval"]))
            self.confidences.append(float(rec.get("confidence", 1.0)))
            self.sound_move_indices.append(move_uci_to_index(m_sound.uci()))

        elapsed = time.perf_counter() - t0
        logger.info(f"Pre-encoding complete in {elapsed:.2f}s ({len(self.records)/elapsed:.1f} pos/s).")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, int]:
        return (
            self.tensors_root[idx],
            self.tensors_sound[idx],
            self.tensors_blunder[idx],
            self.targets_sound[idx],
            self.confidences[idx],
            self.sound_move_indices[idx],
        )


def evaluate_contrastive_loss(
    model: SoftMoEMosaicModel,
    loader: DataLoader,
    device: torch.device,
    gamma: float = 0.25,
) -> Dict[str, float]:
    model.eval()
    total_samples = 0
    total_loss_base = 0.0
    total_loss_contrast = 0.0
    smooth_l1 = nn.SmoothL1Loss(reduction="none")

    with torch.no_grad():
        for x_root, x_sound, x_blunder, y_sound, conf, _ in loader:
            x_sound = x_sound.to(device)
            x_blunder = x_blunder.to(device)
            y_sound = y_sound.to(device, dtype=torch.float32)
            conf = conf.to(device, dtype=torch.float32)

            # Root perspective value is -v(child)
            out_s = model(x_sound)
            out_b = model(x_blunder)
            v_s_root = -out_s["value"]
            v_b_root = -out_b["value"]

            l_base = smooth_l1(v_s_root, y_sound).sum().item()
            # Margin violation: gamma - (v_sound - v_blunder)
            margin_diff = gamma - (v_s_root - v_b_root)
            l_contrast = (torch.clamp(margin_diff, min=0.0) * conf).sum().item()

            batch_sz = x_sound.size(0)
            total_samples += batch_sz
            total_loss_base += l_base
            total_loss_contrast += l_contrast

    n = max(1, total_samples)
    return {
        "val_base_loss": round(total_loss_base / n, 6),
        "val_contrast_loss": round(total_loss_contrast / n, 6),
        "val_total_loss": round((total_loss_base + 0.5 * total_loss_contrast) / n, 6),
    }


def train_condition(
    condition_id: str,
    condition_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    base_checkpoint_path: Path,
    out_checkpoint_path: Path,
    lambda_contrast: float = 0.5,
    use_confidence: bool = True,
    lambda_policy: float = 0.0,
    gamma: float = 0.25,
    epochs: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device_name: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device(device_name)

    logger.info(f"\n=================== TRAINING {condition_id}: {condition_name} ===================")
    logger.info(f"Params: lambda_contrast={lambda_contrast}, use_confidence={use_confidence}, lambda_policy={lambda_policy}, gamma={gamma}, epochs={epochs}")

    # Load baseline model
    model = SoftMoEMosaicModel(hidden_dim=256, num_blocks=3, num_experts=4)
    state = torch.load(base_checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.to(device)

    # Freeze backbone and other heads, unfreeze value_head (and policy_head if lambda_policy > 0)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.value_head.parameters():
        p.requires_grad = True
    if lambda_policy > 0.0:
        for p in model.policy_head.parameters():
            p.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    smooth_l1 = nn.SmoothL1Loss(reduction="none")
    ce_loss = nn.CrossEntropyLoss()

    # Baseline validation loss
    init_val = evaluate_contrastive_loss(model, val_loader, device, gamma=gamma)
    logger.info(f"Initial Val Loss: Base={init_val['val_base_loss']}, Contrast={init_val['val_contrast_loss']}")

    best_loss = 999.0
    best_weights = None
    epoch_history = []

    t0_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total_ep_loss = 0.0
        total_ep_base = 0.0
        total_ep_contrast = 0.0
        total_samples = 0

        for x_root, x_sound, x_blunder, y_sound, conf, move_idx in train_loader:
            x_sound = x_sound.to(device)
            x_blunder = x_blunder.to(device)
            y_sound = y_sound.to(device, dtype=torch.float32)
            conf = conf.to(device, dtype=torch.float32)

            optimizer.zero_grad()

            # Root perspective negamax: v_root = -v(child)
            out_s = model(x_sound)
            out_b = model(x_blunder)
            v_s_root = -out_s["value"]
            v_b_root = -out_b["value"]

            # 1. Base Smooth L1 value regression loss
            loss_base = smooth_l1(v_s_root, y_sound).mean()

            # 2. Contrastive margin loss
            loss_contrast = torch.tensor(0.0, device=device)
            if lambda_contrast > 0.0:
                margin_diff = gamma - (v_s_root - v_b_root)
                clamp_violation = torch.clamp(margin_diff, min=0.0)
                if use_confidence:
                    loss_contrast = (clamp_violation * conf).sum() / (conf.sum() + 1e-9)
                else:
                    loss_contrast = clamp_violation.mean()

            # 3. Policy loss (if applicable)
            loss_pol = torch.tensor(0.0, device=device)
            if lambda_policy > 0.0:
                x_root = x_root.to(device)
                move_idx = move_idx.to(device)
                out_root = model(x_root)
                loss_pol = ce_loss(out_root["policy_logits"], move_idx)

            # Combined total loss
            total_loss = loss_base + (lambda_contrast * loss_contrast) + (lambda_policy * loss_pol)
            total_loss.backward()
            optimizer.step()

            bs = x_sound.size(0)
            total_samples += bs
            total_ep_loss += total_loss.item() * bs
            total_ep_base += loss_base.item() * bs
            total_ep_contrast += loss_contrast.item() * bs

        n_samples = max(1, total_samples)
        ep_train_base = total_ep_base / n_samples
        ep_train_contrast = total_ep_contrast / n_samples

        val_metrics = evaluate_contrastive_loss(model, val_loader, device, gamma=gamma)
        logger.info(
            f"Epoch {ep}/{epochs} -> Train Base: {ep_train_base:.4f}, Contrast: {ep_train_contrast:.4f} | "
            f"Val Base: {val_metrics['val_base_loss']:.4f}, Contrast: {val_metrics['val_contrast_loss']:.4f}"
        )

        epoch_history.append({
            "epoch": ep,
            "train_base_loss": round(ep_train_base, 6),
            "train_contrast_loss": round(ep_train_contrast, 6),
            "val_base_loss": val_metrics["val_base_loss"],
            "val_contrast_loss": val_metrics["val_contrast_loss"],
        })

        # Save checkpoint based on lowest validation contrast loss (or base loss for C1)
        target_val_loss = val_metrics["val_base_loss"] if lambda_contrast == 0.0 else val_metrics["val_contrast_loss"]
        if target_val_loss < best_loss:
            best_loss = target_val_loss
            best_weights = copy.deepcopy(model.state_dict())

    train_elapsed = time.perf_counter() - t0_train
    logger.info(f"Training for {condition_id} completed in {train_elapsed:.2f}s.")

    # Save frozen checkpoint
    out_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if best_weights is not None:
        torch.save(best_weights, out_checkpoint_path)
    else:
        torch.save(model.state_dict(), out_checkpoint_path)

    ckpt_hash = sha256_file(out_checkpoint_path)
    logger.info(f"Saved checkpoint to {out_checkpoint_path} (SHA-256: {ckpt_hash})")

    return {
        "condition_id": condition_id,
        "condition_name": condition_name,
        "checkpoint_path": str(out_checkpoint_path).replace("\\", "/"),
        "sha256": ckpt_hash,
        "training_time_s": round(train_elapsed, 2),
        "best_val_loss": round(best_loss, 6),
        "history": epoch_history,
    }


def run_training_suite():
    setup_logging()
    logger.info("Starting MOSAIC Experiment 027 Training Suite...")

    exp027_dir = Path("experiments/exp027")
    ckpt_dir = exp027_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_pairs_path = exp027_dir / "data" / "train_pairs.jsonl"
    val_pairs_path = exp027_dir / "data" / "val_pairs.jsonl"
    base_ckpt = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")

    assert train_pairs_path.exists(), f"Missing {train_pairs_path}"
    assert val_pairs_path.exists(), f"Missing {val_pairs_path}"
    assert base_ckpt.exists(), f"Missing base checkpoint {base_ckpt}"

    # Load datasets
    train_dataset = TacticalContrastiveDataset(train_pairs_path)
    val_dataset = TacticalContrastiveDataset(val_pairs_path)

    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    conditions_to_train = [
        {
            "id": "C1",
            "name": "Retrained_Baseline_T0",
            "path": ckpt_dir / "c1_retrained_baseline.pt",
            "lambda_contrast": 0.0,
            "use_confidence": False,
            "lambda_policy": 0.0,
        },
        {
            "id": "C2",
            "name": "Contrastive_Auxiliary_T1",
            "path": ckpt_dir / "c2_contrastive_auxiliary.pt",
            "lambda_contrast": 0.5,
            "use_confidence": False,
            "lambda_policy": 0.0,
        },
        {
            "id": "C3",
            "name": "Confidence_Weighted_Contrastive_T2",
            "path": ckpt_dir / "c3_confidence_weighted.pt",
            "lambda_contrast": 0.5,
            "use_confidence": True,
            "lambda_policy": 0.0,
        },
        {
            "id": "C4",
            "name": "Combined_MultiObjective_T3",
            "path": ckpt_dir / "c4_combined_multiobj.pt",
            "lambda_contrast": 0.5,
            "use_confidence": True,
            "lambda_policy": 0.2,
        },
    ]

    training_manifest_results = []
    for cond in conditions_to_train:
        res = train_condition(
            condition_id=cond["id"],
            condition_name=cond["name"],
            train_loader=train_loader,
            val_loader=val_loader,
            base_checkpoint_path=base_ckpt,
            out_checkpoint_path=cond["path"],
            lambda_contrast=cond["lambda_contrast"],
            use_confidence=cond["use_confidence"],
            lambda_policy=cond["lambda_policy"],
            gamma=0.25,
            epochs=5,
        )
        training_manifest_results.append(res)

    # Save training_manifest.json
    manifest_path = exp027_dir / "training_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_id": "EXP-MOSAIC-027",
                "timestamp": "2026-10-11T17:16:00+05:30",
                "base_checkpoint": str(base_ckpt).replace("\\", "/"),
                "base_checkpoint_sha256": sha256_file(base_ckpt),
                "trained_conditions": training_manifest_results,
            },
            f,
            indent=2,
        )
    logger.info(f"Training suite complete. Manifest saved to {manifest_path}")


if __name__ == "__main__":
    run_training_suite()
