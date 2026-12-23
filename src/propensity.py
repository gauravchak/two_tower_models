"""Propensity estimators for two-tower retrieval debiasing.

Identifiability distinction (important!):
  - On positive-only implicit datasets (e.g., MovieLens-1M) there are NO
    logged unclicked impressions and NO logging propensities `pi_beta`. You
    CANNOT train a neural `P(shown | u, i)` without impressions (positive-only
    BCE collapses to 1; positive-vs-random BCE conflates exposure with
    relevance!). Use `EmpiricalItemPropensity` there and label it honestly as
    a popularity/frequency proxy.
  - On impression-logged datasets (e.g., KuaiRec, Open Bandit Dataset, or our
    synthetic biased-logging test), use `DetachedPropensityEstimator`, trained
    strictly against binary exposure/logging indicators (or KL/CE vs logged
    action frequencies), and always `.detach()` its predicted weights before
    passing them into retrieval loss!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmpiricalItemPropensity(nn.Module):
    """Laplace-smoothed empirical item frequency prior Q(i) from train split only."""

    def __init__(self, num_items: int, counts: torch.Tensor, smoothing: float = 1.0) -> None:
        super().__init__()
        if num_items <= 0:
            raise ValueError("num_items must be positive")
        counts_f = counts.float()
        if counts_f.shape != (num_items,):
            raise ValueError(f"Expected counts shape {(num_items,)}, got {tuple(counts_f.shape)}")
        probs = (counts_f + smoothing) / (counts_f.sum() + smoothing * num_items)
        self.register_buffer("probs", probs.clamp(min=1e-12))
        self.register_buffer("log_probs", torch.log(probs.clamp(min=1e-12)))

    @classmethod
    def from_item_ids(
        cls, num_items: int, train_item_ids: torch.Tensor, smoothing: float = 1.0
    ) -> "EmpiricalItemPropensity":
        counts = torch.bincount(train_item_ids.long(), minlength=num_items)[:num_items]
        return cls(num_items=num_items, counts=counts, smoothing=smoothing)

    def get_log_prob(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.log_probs[item_ids.long()]

    def get_prob(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.probs[item_ids.long()]


class DetachedPropensityEstimator(nn.Module):
    """Auxiliary propensity estimator `pi_beta_hat(x, pos) = P(exposed | x, pos)`.

    Designed strictly for impression-logged data (where `exposed in {0, 1}` is
    observed across both shown and unshown candidates, OR in synthetic tests).
    Predictions returned via `predict_log_propensity` are detached so the
    retrieval optimizer cannot game or collapse the weight denominator.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        max_positions: int = 100,
        pos_emb_dim: int = 8,
        min_prob: float = 1e-4,
    ) -> None:
        super().__init__()
        self.max_positions = max_positions
        self.min_prob = min_prob
        self.pos_emb = nn.Embedding(max_positions, pos_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim + pos_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_logits(
        self,
        features: torch.Tensor,               # [B, F] (should be detached if from tower)
        position: torch.Tensor | None = None,  # [B]
    ) -> torch.Tensor:
        x = features.detach().float()
        if position is None:
            pos = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        else:
            pos = position.long().clamp(0, self.max_positions - 1)
        pe = self.pos_emb(pos)
        return self.net(torch.cat([x, pe], dim=-1)).squeeze(-1)  # [B]

    def loss(
        self,
        features: torch.Tensor,
        exposed: torch.Tensor,                 # [B] binary {0, 1}
        position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward_logits(features, position)
        return F.binary_cross_entropy_with_logits(logits, exposed.float())

    @torch.no_grad()
    def predict_log_propensity(
        self,
        features: torch.Tensor,
        position: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward_logits(features, position)
        probs = torch.sigmoid(logits).clamp(min=self.min_prob, max=1.0)
        return torch.log(probs).detach()
