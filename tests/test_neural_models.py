"""Unit tests for Dense, Sparse MoE, and Soft MoE neural models."""

import pytest
import torch

from mosaic.neural.encoding import NUM_MOVE_CLASSES
from mosaic.neural.models import (
    BoardBackbone,
    DenseMosaicModel,
    SoftMoEMosaicModel,
    SparseMoEMosaicModel,
)


def test_board_backbone_forward():
    """Verify BoardBackbone maps (B, 18, 8, 8) to (B, hidden_dim)."""
    backbone = BoardBackbone(hidden_dim=256, num_blocks=2)
    x = torch.randn(4, 18, 8, 8)
    z = backbone(x)

    assert z.shape == (4, 256)
    assert not torch.isnan(z).any()


def test_dense_mosaic_model():
    """Verify DenseMosaicModel forward pass and parameter counting."""
    model = DenseMosaicModel(hidden_dim=256, num_blocks=2)
    x = torch.randn(2, 18, 8, 8)
    out = model(x)

    assert out["policy_logits"].shape == (2, NUM_MOVE_CLASSES)
    assert out["value"].shape == (2,)
    assert out["challenge"].shape == (2,)

    # Value in [-1, 1], Challenge in [0, 1]
    assert (out["value"] >= -1.0).all() and (out["value"] <= 1.0).all()
    assert (out["challenge"] >= 0.0).all() and (out["challenge"] <= 1.0).all()

    counts = model.count_parameters()
    assert counts["total_parameters"] > 500_000
    assert counts["active_parameters"] == counts["total_parameters"]


def test_sparse_moe_mosaic_model():
    """Verify SparseMoEMosaicModel routing, top-k selection, and load balancing loss."""
    model = SparseMoEMosaicModel(hidden_dim=256, num_blocks=2, num_experts=4, top_k=2)
    x = torch.randn(4, 18, 8, 8)
    out = model(x)

    assert out["policy_logits"].shape == (4, NUM_MOVE_CLASSES)
    assert out["router_probs"].shape == (4, 4)
    assert out["topk_indices"].shape == (4, 2)
    assert out["topk_weights"].shape == (4, 2)

    # Weights sum to 1.0
    assert torch.allclose(out["topk_weights"].sum(dim=-1), torch.ones(4), atol=1e-5)

    # Load balancing loss is positive scalar
    lb_loss = out["load_balance_loss"]
    assert lb_loss.ndim == 0
    assert lb_loss.item() > 0.0

    counts = model.count_parameters()
    assert counts["total_parameters"] > counts["active_parameters"]
    assert counts["num_experts"] == 4
    assert counts["top_k"] == 2


def test_model_save_load_consistency(tmp_path):
    """Verify checkpoint save and load consistency."""
    model = DenseMosaicModel(hidden_dim=256, num_blocks=2)
    save_file = tmp_path / "test_model.pt"

    torch.save(model.state_dict(), save_file)
    assert save_file.exists()

    loaded_model = DenseMosaicModel(hidden_dim=256, num_blocks=2)
    loaded_model.load_state_dict(torch.load(save_file))

    x = torch.randn(1, 18, 8, 8)
    model.eval()
    loaded_model.eval()

    with torch.no_grad():
        out_orig = model(x)["policy_logits"]
        out_loaded = loaded_model(x)["policy_logits"]
    assert torch.allclose(out_orig, out_loaded, atol=1e-6)
