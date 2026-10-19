"""Neural chess architectures: Dense Baseline, Sparse MoE, and Soft-Gated MoE.

Models predict:
1. Move policy logits over the 4,544 universal move vocabulary.
2. Position value estimate in [-1.0, 1.0].
3. Strategic challenge / defensive narrowness proxy in [0.0, 1.0].

The internal experts in SparseMoEMosaicModel are trainable neural subnetworks
governed by an internal learned gating network, completely independent of external engines.
"""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from mosaic.neural.encoding import BOARD_CHANNELS, NUM_MOVE_CLASSES


class ResidualBlock(nn.Module):
    """Standard 2-layer convolutional residual block."""

    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class BoardBackbone(nn.Module):
    """Compact shared convolutional residual encoder for chess boards.

    Maps (B, 18, 8, 8) -> (B, hidden_dim).
    """

    def __init__(self, in_channels: int = BOARD_CHANNELS, hidden_dim: int = 256, num_blocks: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv_in = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(64)

        self.blocks = nn.ModuleList([ResidualBlock(64) for _ in range(num_blocks)])

        # Downsample to 32 channels before dense projection
        self.conv_out = nn.Conv2d(64, 32, kernel_size=1, bias=False)
        self.bn_out = nn.BatchNorm2d(32)

        self.fc = nn.Linear(32 * 8 * 8, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.blocks:
            h = block(h)
        h = F.relu(self.bn_out(self.conv_out(h)))
        flat = h.flatten(start_dim=1)
        z = F.relu(self.ln(self.fc(flat)))
        return z


class ExpertBlock(nn.Module):
    """Trainable internal neural expert subnetwork."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PolicyHead(nn.Module):
    """Move policy prediction head over universal 4,544 move vocabulary."""

    def __init__(self, hidden_dim: int = 256, num_moves: int = NUM_MOVE_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_moves),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ValueHead(nn.Module):
    """Position evaluation head outputting normalized scalar in [-1.0, 1.0]."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ChallengeHead(nn.Module):
    """Auxiliary strategic challenge / defensive narrowness proxy head."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# =========================================================================
# Model A: Dense MOSAIC Baseline
# =========================================================================

class DenseMosaicModel(nn.Module):
    """Compact standalone neural chess model with shared dense parameters."""

    def __init__(self, hidden_dim: int = 256, num_blocks: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.backbone = BoardBackbone(hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.dense_ffn = ExpertBlock(hidden_dim=hidden_dim)

        self.policy_head = PolicyHead(hidden_dim=hidden_dim)
        self.value_head = ValueHead(hidden_dim=hidden_dim)
        self.challenge_head = ChallengeHead(hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.backbone(x)
        z = z + self.dense_ffn(z)

        policy_logits = self.policy_head(z)
        value = self.value_head(z)
        challenge = self.challenge_head(z)

        return {
            "policy_logits": policy_logits,
            "value": value,
            "challenge": challenge,
            "features": z,
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable, "active_parameters": total}


# =========================================================================
# Model B: Sparse Mixture-of-Experts (MOSAIC-MoE)
# =========================================================================

class SparseMoEMosaicModel(nn.Module):
    """Internal Sparse Mixture-of-Experts neural model with learned Top-k gating."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        num_experts: int = 4,
        top_k: int = 2,
        exploration_noise: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.exploration_noise = exploration_noise

        self.backbone = BoardBackbone(hidden_dim=hidden_dim, num_blocks=num_blocks)

        # Learned internal router
        self.router = nn.Linear(hidden_dim, num_experts)

        # Trainable internal neural experts
        self.experts = nn.ModuleList([ExpertBlock(hidden_dim=hidden_dim) for _ in range(num_experts)])

        self.policy_head = PolicyHead(hidden_dim=hidden_dim)
        self.value_head = ValueHead(hidden_dim=hidden_dim)
        self.challenge_head = ChallengeHead(hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        batch_size = x.size(0)
        z = self.backbone(x)

        # Router logits and softmax probabilities
        router_logits = self.router(z)  # (B, num_experts)

        # Exploration noise during training if enabled
        if self.training and self.exploration_noise > 0.0:
            noise = torch.randn_like(router_logits) * self.exploration_noise
            router_probs = F.softmax(router_logits + noise, dim=-1)
        else:
            router_probs = F.softmax(router_logits, dim=-1)  # (B, num_experts)

        # Top-k selection
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)  # (B, k)
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)  # Renormalize

        # Compute sparse expert mixture
        expert_out = torch.zeros_like(z)
        for i in range(self.top_k):
            idx_i = topk_indices[:, i]  # (B,)
            weight_i = topk_weights[:, i].unsqueeze(-1)  # (B, 1)

            # Evaluate each unique selected expert in this top-k slot
            for e_idx in range(self.num_experts):
                mask = (idx_i == e_idx)
                if mask.any():
                    z_sub = z[mask]
                    e_sub = self.experts[e_idx](z_sub)
                    expert_out[mask] = expert_out[mask] + weight_i[mask] * e_sub

        z_combined = z + expert_out

        # Compute auxiliary Switch-Transformer load balancing loss:
        # L_bal = E * sum_e (f_e * P_e), where f_e is fraction dispatched, P_e is avg prob
        density = torch.zeros(self.num_experts, device=x.device)
        for e_idx in range(self.num_experts):
            density[e_idx] = (topk_indices == e_idx).float().sum() / (batch_size * self.top_k)
        avg_prob = router_probs.mean(dim=0)
        load_balance_loss = self.num_experts * torch.sum(density * avg_prob)

        # Compute routing entropy: H = - sum(P * log(P))
        routing_entropy = -(router_probs * torch.log(router_probs + 1e-9)).sum(dim=-1).mean()

        policy_logits = self.policy_head(z_combined)
        value = self.value_head(z_combined)
        challenge = self.challenge_head(z_combined)

        return {
            "policy_logits": policy_logits,
            "value": value,
            "challenge": challenge,
            "features": z_combined,
            "router_probs": router_probs,
            "topk_indices": topk_indices,
            "topk_weights": topk_weights,
            "load_balance_loss": load_balance_loss,
            "routing_entropy": routing_entropy,
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Active parameters: backbone + router + (k * single_expert) + heads
        backbone_p = sum(p.numel() for p in self.backbone.parameters())
        router_p = sum(p.numel() for p in self.router.parameters())
        expert_p = sum(p.numel() for p in self.experts[0].parameters())
        heads_p = (
            sum(p.numel() for p in self.policy_head.parameters())
            + sum(p.numel() for p in self.value_head.parameters())
            + sum(p.numel() for p in self.challenge_head.parameters())
        )
        active = backbone_p + router_p + (self.top_k * expert_p) + heads_p

        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "active_parameters": active,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
        }


# =========================================================================
# Model C: Soft-Gated MoE Baseline
# =========================================================================

class SoftMoEMosaicModel(nn.Module):
    """Soft-gated mixture of experts (dense weighting across all experts)."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        num_experts: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts

        self.backbone = BoardBackbone(hidden_dim=hidden_dim, num_blocks=num_blocks)
        self.router = nn.Linear(hidden_dim, num_experts)
        self.experts = nn.ModuleList([ExpertBlock(hidden_dim=hidden_dim) for _ in range(num_experts)])

        self.policy_head = PolicyHead(hidden_dim=hidden_dim)
        self.value_head = ValueHead(hidden_dim=hidden_dim)
        self.challenge_head = ChallengeHead(hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        z = self.backbone(x)
        router_logits = self.router(z)
        weights = F.softmax(router_logits, dim=-1)  # (B, num_experts)

        # Soft mixture of all experts
        expert_out = torch.zeros_like(z)
        for e_idx in range(self.num_experts):
            w_e = weights[:, e_idx].unsqueeze(-1)
            expert_out = expert_out + w_e * self.experts[e_idx](z)

        z_combined = z + expert_out
        routing_entropy = -(weights * torch.log(weights + 1e-9)).sum(dim=-1).mean()

        policy_logits = self.policy_head(z_combined)
        value = self.value_head(z_combined)
        challenge = self.challenge_head(z_combined)

        return {
            "policy_logits": policy_logits,
            "value": value,
            "challenge": challenge,
            "features": z_combined,
            "router_probs": weights,
            "load_balance_loss": torch.tensor(0.0, device=x.device),
            "routing_entropy": routing_entropy,
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        return {"total_parameters": total, "trainable_parameters": total, "active_parameters": total}
