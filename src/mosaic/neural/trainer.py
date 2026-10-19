"""Multi-teacher masked trainer for Dense and MoE MOSAIC models.

Implements:
1. Target-masked cross-entropy and regression losses across heterogeneous teachers.
2. Load-balancing auxiliary loss for sparse internal MoE routing.
3. Resumable training loop with validation tracking and best-checkpoint saving.
"""

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mosaic.neural.dataset import ChessMultiTeacherDataset, MultiTeacherRecord
from mosaic.neural.models import DenseMosaicModel, SoftMoEMosaicModel, SparseMoEMosaicModel
from mosaic.utils.logging import get_logger

logger = get_logger("neural.trainer")


@dataclass
class LossWeights:
    """Weights for multi-teacher distillation losses."""

    w_sf: float = 1.0        # Stockfish objective anchor
    w_maia: float = 0.5      # Maia human behavioral prior
    w_otter: float = 0.5     # Otter time-conditioned prior
    w_lc0: float = 0.5       # Lc0 positional prior
    w_dragon: float = 0.3    # Dragon tactical candidate prior
    w_human: float = 0.5     # Human observational ground truth
    w_val: float = 0.5       # Value regression loss
    w_challenge: float = 0.2 # Challenge / narrowness proxy loss
    w_balance: float = 0.01  # MoE load-balancing loss


def compute_masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Computes cross-entropy loss normalized by the sum of valid mask entries."""
    if mask.sum() < 1e-6:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    ce = F.cross_entropy(logits, targets, reduction="none")  # (B,)
    masked_loss = (ce * mask).sum() / (mask.sum() + 1e-9)
    return masked_loss


def compute_multi_teacher_loss(
    model_output: Dict[str, Any],
    batch: Dict[str, torch.Tensor],
    weights: LossWeights,
    is_primary_only: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes total multi-teacher loss with explicit target masks."""
    logits = model_output["policy_logits"]
    value = model_output["value"]
    challenge = model_output["challenge"]

    loss_dict: Dict[str, float] = {}

    # 1. Primary Stockfish Policy & Value Loss
    loss_sf = compute_masked_ce(logits, batch["target_stockfish_move"], batch["mask_stockfish_policy"])
    loss_dict["loss_sf"] = float(loss_sf.item())

    loss_val = torch.tensor(0.0, device=logits.device)
    mask_val = batch["mask_stockfish_value"]
    if mask_val.sum() > 0:
        val_diff = F.smooth_l1_loss(value, batch["target_stockfish_eval"], reduction="none")
        loss_val = (val_diff * mask_val).sum() / (mask_val.sum() + 1e-9)
    loss_dict["loss_val"] = float(loss_val.item())

    if is_primary_only:
        # Dense Primary baseline trains strictly on Stockfish objective signals
        total_loss = weights.w_sf * loss_sf + weights.w_val * loss_val
        loss_dict["total_loss"] = float(total_loss.item())
        return total_loss, loss_dict

    # 2. Multi-Teacher Policy Losses
    loss_maia = compute_masked_ce(logits, batch["target_maia_move"], batch["mask_maia_policy"])
    loss_otter = compute_masked_ce(logits, batch["target_otter_move"], batch["mask_otter_policy"])
    loss_lc0 = compute_masked_ce(logits, batch["target_lc0_move"], batch["mask_lc0_policy"])
    loss_dragon = compute_masked_ce(logits, batch["target_dragon_move"], batch["mask_dragon_policy"])
    loss_human = compute_masked_ce(logits, batch["target_human_move"], batch["mask_human_policy"])

    loss_dict["loss_maia"] = float(loss_maia.item())
    loss_dict["loss_otter"] = float(loss_otter.item())
    loss_dict["loss_lc0"] = float(loss_lc0.item())
    loss_dict["loss_dragon"] = float(loss_dragon.item())
    loss_dict["loss_human"] = float(loss_human.item())

    # 3. Challenge Proxy Loss
    loss_chal = torch.tensor(0.0, device=logits.device)
    mask_chal = batch["mask_challenge"]
    if mask_chal.sum() > 0:
        chal_diff = F.mse_loss(challenge, batch["target_challenge"], reduction="none")
        loss_chal = (chal_diff * mask_chal).sum() / (mask_chal.sum() + 1e-9)
    loss_dict["loss_challenge"] = float(loss_chal.item())

    # 4. MoE Load-Balancing Loss
    lb_loss = model_output.get("load_balance_loss", torch.tensor(0.0, device=logits.device))
    loss_dict["loss_balance"] = float(lb_loss.item())

    total_loss = (
        weights.w_sf * loss_sf
        + weights.w_maia * loss_maia
        + weights.w_otter * loss_otter
        + weights.w_lc0 * loss_lc0
        + weights.w_dragon * loss_dragon
        + weights.w_human * loss_human
        + weights.w_val * loss_val
        + weights.w_challenge * loss_chal
        + weights.w_balance * lb_loss
    )
    loss_dict["total_loss"] = float(total_loss.item())
    return total_loss, loss_dict


def train_mosaic_model(
    model: nn.Module,
    train_records: List[MultiTeacherRecord],
    val_records: List[MultiTeacherRecord],
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    weights: Optional[LossWeights] = None,
    is_primary_only: bool = False,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Trains a MOSAIC model with early validation checkpoints and training curve logging."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if weights is None:
        weights = LossWeights()

    model = model.to(device)
    train_dataset = ChessMultiTeacherDataset(train_records)
    val_dataset = ChessMultiTeacherDataset(val_records)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: Optional[Dict[str, Any]] = None

    start_time = time.time()
    logger.info(f"Starting training on {device} for {epochs} epochs (Batch size: {batch_size})...")

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: List[float] = []

        for batch in train_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            output = model(batch_dev["board_tensor"])
            loss, loss_details = compute_multi_teacher_loss(
                output, batch_dev, weights=weights, is_primary_only=is_primary_only
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_losses.append(float(loss.item()))

        scheduler.step()

        # Validation pass
        model.eval()
        val_losses: List[float] = []
        val_sf_matches: int = 0
        val_human_matches: int = 0
        total_sf_masked: int = 0
        total_human_masked: int = 0

        with torch.no_grad():
            for batch in val_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                output = model(batch_dev["board_tensor"])
                val_loss, _ = compute_multi_teacher_loss(
                    output, batch_dev, weights=weights, is_primary_only=is_primary_only
                )
                val_losses.append(float(val_loss.item()))

                preds = output["policy_logits"].argmax(dim=-1)
                sf_targets = batch_dev["target_stockfish_move"]
                sf_mask = batch_dev["mask_stockfish_policy"].bool()
                val_sf_matches += ((preds == sf_targets) & sf_mask).sum().item()
                total_sf_masked += sf_mask.sum().item()

                human_targets = batch_dev["target_human_move"]
                human_mask = batch_dev["mask_human_policy"].bool()
                val_human_matches += ((preds == human_targets) & human_mask).sum().item()
                total_human_masked += human_mask.sum().item()

        epoch_train_loss = float(np.mean(train_losses))
        epoch_val_loss = float(np.mean(val_losses))
        sf_val_acc = (val_sf_matches / total_sf_masked) if total_sf_masked > 0 else 0.0
        human_val_acc = (val_human_matches / total_human_masked) if total_human_masked > 0 else 0.0

        epoch_record = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "val_loss": epoch_val_loss,
            "sf_val_top1_acc": round(sf_val_acc * 100.0, 2),
            "human_val_top1_acc": round(human_val_acc * 100.0, 2),
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(epoch_record)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            logger.info(
                f"Epoch {epoch:2d}/{epochs:2d} | Train: {epoch_train_loss:.4f} | "
                f"Val: {epoch_val_loss:.4f} | SF Acc: {sf_val_acc * 100.0:.1f}% | Human Acc: {human_val_acc * 100.0:.1f}%"
            )

    train_duration = time.time() - start_time

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": model.state_dict(), "best_val_loss": best_val_loss, "history": history}, checkpoint_path)
        logger.info(f"Saved best model checkpoint to {checkpoint_path}")

    return {
        "best_val_loss": best_val_loss,
        "train_duration_seconds": round(train_duration, 2),
        "history": history,
    }
