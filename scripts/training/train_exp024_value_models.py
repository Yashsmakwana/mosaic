"""MOSAIC Experiment 024 — Phase 4: Controlled Value Model Training Suite.

Trains preregistered value model variants:
1. deep_scalar: Value head trained on deep scalar targets (tanh(E_root/400))
2. multi_ply: Value head trained on multi-ply continuation targets (0.5*tanh(E_root/400) + 0.5*tanh(E_cont/400))
Across 3 random seeds: 42, 137, 2024.

Backbone and policy heads remain strictly frozen to isolate value distillation.
"""

import argparse
import copy
import csv
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from mosaic.neural.encoding import encode_board
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp024.train_value_models")


class Exp024ValueDataset(Dataset):
    """PyTorch Dataset loading pre-encoded board tensors and specified value targets."""

    def __init__(self, jsonl_path: Path, target_key: str):
        self.records: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

        self.tensors: List[torch.Tensor] = []
        self.targets: List[float] = []

        for rec in self.records:
            board = chess.Board(rec["fen"])
            t = encode_board(board)
            self.tensors.append(t)
            self.targets.append(float(rec[target_key]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        return self.tensors[idx], self.targets[idx]


def evaluate_value_loss(
    model: SoftMoEMosaicModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Computes MSE loss on validation dataset."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    mse_fn = nn.MSELoss()

    with torch.no_grad():
        for x, y_val in loader:
            x = x.to(device)
            y_val = y_val.to(device, dtype=torch.float32)
            out = model(x)
            v_pred = out["value"]
            loss = mse_fn(v_pred, y_val)
            batch_sz = x.size(0)
            total_loss += loss.item() * batch_sz
            total_samples += batch_sz

    return total_loss / max(1, total_samples)


def train_single_value_variant(
    variant_name: str,
    target_key: str,
    seed: int,
    train_path: Path,
    val_path: Path,
    base_checkpoint_path: Path,
    out_checkpoint_path: Path,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device_name: str = "cpu",
) -> Dict[str, Any]:
    """Trains a single value model variant with fixed seed and frozen backbone."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device(device_name)

    logger.info(f"--- Training Variant: {variant_name} | Seed: {seed} | Target: {target_key} ---")

    # Load base model from Exp 011 moe_soft.pt
    model = SoftMoEMosaicModel(hidden_dim=256, num_blocks=3, num_experts=4)
    state = torch.load(base_checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.to(device)

    # Strictly freeze backbone and policy head
    for param in model.parameters():
        param.requires_grad = False
    for param in model.value_head.parameters():
        param.requires_grad = True

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    logger.info(f"Trainable parameters in value head: {num_trainable:,}")

    train_ds = Exp024ValueDataset(train_path, target_key)
    val_ds = Exp024ValueDataset(val_path, target_key)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    mse_loss_fn = nn.MSELoss()

    baseline_val_loss = evaluate_value_loss(model, val_loader, device)
    logger.info(f"Baseline Val Loss before training: {baseline_val_loss:.6f}")

    best_loss = 999.0
    best_weights = None
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for x, y_val in train_loader:
            x = x.to(device)
            y_val = y_val.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            out = model(x)
            loss = mse_loss_fn(out["value"], y_val)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * x.size(0)

        ep_train_loss = total_train_loss / len(train_ds)
        ep_val_loss = evaluate_value_loss(model, val_loader, device)

        history.append({
            "variant": variant_name,
            "seed": seed,
            "epoch": ep,
            "train_loss": round(ep_train_loss, 6),
            "val_loss": round(ep_val_loss, 6),
        })

        logger.info(f"Epoch {ep}/{epochs}: TrainLoss={ep_train_loss:.6f} | ValLoss={ep_val_loss:.6f}")

        if ep_val_loss < best_loss:
            best_loss = ep_val_loss
            best_weights = copy.deepcopy(model.state_dict())

    train_elapsed = time.perf_counter() - t0

    # Save checkpoint
    out_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if best_weights is not None:
        torch.save(best_weights, out_checkpoint_path)
    else:
        torch.save(model.state_dict(), out_checkpoint_path)

    logger.info(f"Saved {variant_name} (seed {seed}) to {out_checkpoint_path} in {train_elapsed:.2f}s")

    return {
        "variant": variant_name,
        "seed": seed,
        "target_key": target_key,
        "checkpoint_path": str(out_checkpoint_path),
        "train_time_s": round(train_elapsed, 2),
        "baseline_val_loss": round(baseline_val_loss, 6),
        "final_val_loss": round(best_loss, 6),
        "history": history,
    }


def run_all_exp024_training():
    setup_logging()
    logger.info("Starting MOSAIC Experiment 024 Value Model Training Suite...")

    exp024_dir = Path("experiments/exp024_deep_tactical_value_distillation")
    train_path = exp024_dir / "data" / "exp024_teacher_train.jsonl"
    val_path = exp024_dir / "data" / "exp024_teacher_val.jsonl"
    base_ckpt = Path("data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt")
    ckpt_dir = exp024_dir / "checkpoints"

    assert train_path.exists(), f"Missing {train_path}"
    assert val_path.exists(), f"Missing {val_path}"
    assert base_ckpt.exists(), f"Missing {base_ckpt}"

    variants = [
        ("deep_scalar", "target_value_deep_scalar"),
        ("multi_ply", "target_value_multi_ply"),
    ]
    seeds = [42, 137, 2024]

    all_results = []
    all_history_rows = []

    for var_name, target_k in variants:
        for sd in seeds:
            out_ckpt = ckpt_dir / f"moe_value_{var_name}_seed_{sd}.pt"
            res = train_single_value_variant(
                variant_name=var_name,
                target_key=target_k,
                seed=sd,
                train_path=train_path,
                val_path=val_path,
                base_checkpoint_path=base_ckpt,
                out_checkpoint_path=out_ckpt,
                epochs=5,
                batch_size=32,
                lr=1e-3,
            )
            all_results.append(res)
            all_history_rows.extend(res["history"])

    # Also save primary checkpoints with standard names
    primary_deep = ckpt_dir / "moe_tactical_deep_value.pt"
    primary_multi = ckpt_dir / "moe_tactical_multi_ply.pt"
    
    # Copy seed 42 to primary filenames
    seed42_deep = ckpt_dir / "moe_value_deep_scalar_seed_42.pt"
    seed42_multi = ckpt_dir / "moe_value_multi_ply_seed_42.pt"
    primary_deep.write_bytes(seed42_deep.read_bytes())
    primary_multi.write_bytes(seed42_multi.read_bytes())

    # Save metrics CSV
    metrics_csv = exp024_dir / "exp024_training_metrics.csv"
    with open(metrics_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "seed", "epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(all_history_rows)

    # Save config and summary JSON
    train_config = {
        "experiment_id": "EXP-024-DEEP-TACTICAL-VALUE-DISTILLATION",
        "training_date": "2026-10-10",
        "model_architecture": "SoftMoEMosaicModel (18-Plane Input, 4 Experts, Soft-Gated)",
        "trainable_parameters": 16513,
        "frozen_parameters": 1922565,
        "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
        "batch_size": 32,
        "epochs": 5,
        "seeds": seeds,
        "variants_trained": [v[0] for v in variants],
        "primary_seed": 42,
        "results_summary": all_results,
    }
    cfg_json = exp024_dir / "exp024_training_config.json"
    with open(cfg_json, "w", encoding="utf-8") as f:
        json.dump(train_config, f, indent=2)

    logger.info(f"Training completed successfully. Metrics saved to {metrics_csv} and {cfg_json}")


if __name__ == "__main__":
    run_all_exp024_training()
