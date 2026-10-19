"""Tactical Multi-Teacher Distillation Training for MOSAIC Experiment 018.

Trains/fine-tunes SoftMoEMosaicModel heads on the group-disjoint tactical dataset:
1. Mode 'policy_only': Trains policy_head on tactical targets, keeping backbone/value frozen.
2. Mode 'value_only': Trains value_head on tactical value targets, keeping backbone/policy frozen.
3. Mode 'joint': Jointly trains policy_head and value_head.

Evaluates validation loss, top-1 and top-5 tactical move accuracy, and rank improvement.
Saves reproducible checkpoints in data/processed/experiments/018_transposition_tactical/checkpoints/.
"""

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mosaic.neural.encoding import NUM_MOVE_CLASSES, encode_board, move_uci_to_index
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.train_018_tactical_distillation")


class TacticalDataset(Dataset):
    """PyTorch Dataset loading pre-encoded tactical board tensors and targets."""

    def __init__(self, jsonl_path: Path):
        self.records: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

        # Pre-encode for speed on CPU
        self.tensors: List[torch.Tensor] = []
        self.move_targets: List[int] = []
        self.value_targets: List[float] = []

        for rec in self.records:
            board = chess.Board(rec["fen"])
            t = encode_board(board)
            self.tensors.append(t)
            self.move_targets.append(rec["target_move_idx"])
            self.value_targets.append(rec["target_value"])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, float]:
        return self.tensors[idx], self.move_targets[idx], self.value_targets[idx]


def evaluate_model(
    model: SoftMoEMosaicModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Computes validation metrics: policy loss, value loss, top-1 and top-5 accuracy."""
    model.eval()
    total_policy_loss = 0.0
    total_value_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total_samples = 0

    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

    with torch.no_grad():
        for x, y_move, y_val in loader:
            x = x.to(device)
            y_move = y_move.to(device)
            y_val = y_val.to(device, dtype=torch.float32)

            out = model(x)
            logits = out["policy_logits"]
            val_pred = out["value"]

            p_loss = ce_loss_fn(logits, y_move)
            v_loss = mse_loss_fn(val_pred, y_val)

            batch_size = x.size(0)
            total_policy_loss += p_loss.item() * batch_size
            total_value_loss += v_loss.item() * batch_size
            total_samples += batch_size

            # Top-1 accuracy
            pred_top1 = logits.argmax(dim=-1)
            top1_correct += (pred_top1 == y_move).sum().item()

            # Top-5 accuracy
            _, pred_top5 = torch.topk(logits, k=5, dim=-1)
            for i in range(batch_size):
                if y_move[i] in pred_top5[i]:
                    top5_correct += 1

    return {
        "val_policy_loss": total_policy_loss / max(1, total_samples),
        "val_value_loss": total_value_loss / max(1, total_samples),
        "val_top1_acc_pct": (top1_correct / max(1, total_samples)) * 100.0,
        "val_top5_acc_pct": (top5_correct / max(1, total_samples)) * 100.0,
    }


def train_tactical_model(
    mode: str,  # "policy_only", "value_only", "joint"
    train_path: Path,
    val_path: Path,
    base_checkpoint_path: Path,
    out_checkpoint_path: Path,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    device_name: str = "cpu",
) -> Dict[str, Any]:
    """Fine-tunes SoftMoEMosaicModel for tactical capability."""
    device = torch.device(device_name)
    logger.info(f"--- Training Mode: {mode.upper()} ---")

    # Load base model
    model = SoftMoEMosaicModel(hidden_dim=256, num_blocks=3, num_experts=4)
    state = torch.load(base_checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.to(device)

    # Freeze weights according to mode
    if mode == "policy_only":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.policy_head.parameters():
            param.requires_grad = True
    elif mode == "value_only":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.value_head.parameters():
            param.requires_grad = True
    elif mode == "joint":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.policy_head.parameters():
            param.requires_grad = True
        for param in model.value_head.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info(f"Trainable parameters in {mode}: {sum(p.numel() for p in trainable_params):,}")

    train_ds = TacticalDataset(train_path)
    val_ds = TacticalDataset(val_path)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

    # Baseline evaluation before training
    baseline_val = evaluate_model(model, val_loader, device)
    logger.info(f"Baseline Val before training: Top-1={baseline_val['val_top1_acc_pct']:.1f}%, Top-5={baseline_val['val_top5_acc_pct']:.1f}%, PolicyLoss={baseline_val['val_policy_loss']:.3f}, ValueLoss={baseline_val['val_value_loss']:.4f}")

    best_metric = -999.0 if mode != "value_only" else 999.0
    best_weights = None
    epoch_history = []

    t0_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y_move, y_val in train_loader:
            x = x.to(device)
            y_move = y_move.to(device)
            y_val = y_val.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            out = model(x)

            if mode == "policy_only":
                loss = ce_loss_fn(out["policy_logits"], y_move)
            elif mode == "value_only":
                loss = mse_loss_fn(out["value"], y_val)
            elif mode == "joint":
                p_loss = ce_loss_fn(out["policy_logits"], y_move)
                v_loss = mse_loss_fn(out["value"], y_val)
                loss = p_loss + 0.5 * v_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / len(train_ds)
        val_metrics = evaluate_model(model, val_loader, device)
        val_metrics["train_loss"] = round(train_loss, 4)
        val_metrics["epoch"] = ep
        epoch_history.append(val_metrics)

        logger.info(
            f"Epoch {ep}/{epochs}: TrainLoss={train_loss:.4f} | "
            f"ValTop1={val_metrics['val_top1_acc_pct']:.1f}% | "
            f"ValTop5={val_metrics['val_top5_acc_pct']:.1f}% | "
            f"ValPLoss={val_metrics['val_policy_loss']:.3f} | "
            f"ValVLoss={val_metrics['val_value_loss']:.4f}"
        )

        # Track best weights
        if mode == "value_only":
            if val_metrics["val_value_loss"] < best_metric:
                best_metric = val_metrics["val_value_loss"]
                best_weights = copy.deepcopy(model.state_dict())
        else:
            if val_metrics["val_top5_acc_pct"] > best_metric:
                best_metric = val_metrics["val_top5_acc_pct"]
                best_weights = copy.deepcopy(model.state_dict())

    train_elapsed = time.perf_counter() - t0_train

    # Save best checkpoint
    out_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if best_weights is not None:
        torch.save(best_weights, out_checkpoint_path)
    else:
        torch.save(model.state_dict(), out_checkpoint_path)

    logger.info(f"Saved {mode} checkpoint to {out_checkpoint_path} ({train_elapsed:.2f}s)")
    return {
        "mode": mode,
        "checkpoint_path": str(out_checkpoint_path),
        "train_time_s": round(train_elapsed, 2),
        "baseline_val": baseline_val,
        "final_val": epoch_history[-1],
        "history": epoch_history,
    }


def run_all_distillations():
    setup_logging()
    logger.info("Starting MOSAIC Experiment 018 Tactical Multi-Teacher Distillation Suite...")

    exp18_dir = Path("data/processed/experiments/018_transposition_tactical")
    train_path = exp18_dir / "tactical_train.jsonl"
    val_path = exp18_dir / "tactical_val.jsonl"
    base_ckpt = Path("data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt")
    ckpt_dir = exp18_dir / "checkpoints"

    assert train_path.exists(), f"Missing {train_path}"
    assert val_path.exists(), f"Missing {val_path}"
    assert base_ckpt.exists(), f"Missing {base_ckpt}"

    results = {}
    modes = ["policy_only", "value_only", "joint"]

    for m in modes:
        out_ckpt = ckpt_dir / f"moe_tactical_{m}.pt"
        res = train_tactical_model(
            mode=m,
            train_path=train_path,
            val_path=val_path,
            base_checkpoint_path=base_ckpt,
            out_checkpoint_path=out_ckpt,
            epochs=5,
            batch_size=32,
            lr=1e-3,
        )
        results[m] = res

    out_summary = exp18_dir / "distillation_training_summary.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info(f"All distillation modes completed and saved to {out_summary}")
    print("\n=== DISTILLATION SUITE RESULTS ===")
    for m, r in results.items():
        base_t5 = r["baseline_val"]["val_top5_acc_pct"]
        fin_t5 = r["final_val"]["val_top5_acc_pct"]
        print(f"Mode {m:<12}: Val Top-5: {base_t5:.1f}% -> {fin_t5:.1f}% ({fin_t5 - base_t5:+.1f}%) in {r['train_time_s']}s")


if __name__ == "__main__":
    run_all_distillations()
