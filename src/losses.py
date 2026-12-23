"""Retrieval loss functions for two-tower candidate generation.

Progression (all operating in float32 for numerical safety):
  1. `in_batch_ce_loss` — plain `ce.mean()` baseline (optional L2 norm,
     temperature, and accidental-hit duplicate-item masking).
  2. `logq_sampled_softmax_loss` — Yi et al. (2019) `logQ` correction
     subtracted from candidate logits to debias in-batch/sampled *negatives*.
  3. `ips_tsallis_retrieval_loss` — per-example weighted loss `(w * per_ex)`
     combining:
       - tempered/clipped IPS weight `w_i = min(w_max, pi_beta_i^(-alpha))`
         for positive *exposure* bias (orthogonal to `logQ`!), and
       - Tsallis `q in [0, 1]` stop-grad gradient surrogate
         `sg(p_i^(1-q)) * ce_i`, whose gradient equals
         `-p_i^(-q) * grad(p_i) = -p_i^(1-q) * grad(log p_i)`.

Important mathematical notes:
  - `sg(p_i^(1-q)) * (-log p_i)` is a *gradient surrogate*, NOT the scalar
    Tsallis q-entropy (for `q = 0`, `sg(p_i) * (-log p_i)` peaks at `p = 1/e`
    even though its gradient `-grad(p_i)` is exact).
  - Exact special cases (when `snips=False` and `alpha=0`):
      * `q = 1.0` -> exact `F.cross_entropy(logits, targets)`
      * `q = 0.5` -> gradient equals `-2 * grad(sqrt(p_i))`
      * `q = 0.0` -> gradient equals `-grad(p_i)`
  - At `q = 0.0` with batch size B, initial `p_i ~ 1/B`, so raw gradient
    magnitudes are ~B x smaller than at `q = 1.0` (and tail items vanish
    faster). Use `snips=True` to keep IPS effective LR invariant to batch
    propensity scale, while keeping the Tsallis factor unnormalized so `q`
    controls per-example weighting honestly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_similarity_logits(
    user_embedding: torch.Tensor,   # [B, D]
    item_embeddings: torch.Tensor,  # [C, D] (usually C = B in-batch)
    use_l2_norm: bool = False,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute [B, C] float32 similarity logits with optional L2 norm & temperature."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    u = user_embedding.float()
    v = item_embeddings.float()
    if use_l2_norm:
        u = F.normalize(u, p=2, dim=-1)
        v = F.normalize(v, p=2, dim=-1)
    return torch.matmul(u, v.t()) / temperature


def mask_duplicate_items(
    logits: torch.Tensor,          # [B, C]
    item_ids: torch.Tensor,        # [C] (or [B] when C == B)
    targets: torch.Tensor,         # [B] column index of each row's positive
) -> torch.Tensor:
    """Mask accidental duplicate-item negatives with -inf in float32.

    Always leaves each row's own target column unmasked so cross-entropy
    never divides by zero. Note: same-user duplicates across rows are left
    unmasked in v1.
    """
    logits_f = logits.float()
    pos_ids = item_ids[targets].unsqueeze(1)          # [B, 1]
    dup_mask = item_ids.unsqueeze(0) == pos_ids       # [B, C]
    target_mask = torch.zeros_like(dup_mask)
    target_mask.scatter_(1, targets.unsqueeze(1), True)
    dup_mask = dup_mask & (~target_mask)
    return logits_f.masked_fill(dup_mask, float("-inf"))


def ips_tsallis_retrieval_loss(
    logits: torch.Tensor,                          # [B, C]
    targets: torch.Tensor | None = None,           # [B], defaults to arange(B)
    log_pi_beta: torch.Tensor | None = None,       # [B] exposure log-propensity of positives
    alpha: float = 0.0,                            # IPS exponent on pi_beta^(-alpha)
    q: float = 1.0,                                # Tsallis q in [0, 1] (fixed sweep)
    max_w: float = 20.0,                           # Upper clip on IPS weights
    snips: bool = True,                            # Self-normalized IPS (sum(w*l)/sum(w))
    log_q_cand: torch.Tensor | None = None,        # [C] negative-sampling logQ (orthogonal!)
    item_ids: torch.Tensor | None = None,          # [C] for duplicate-item masking
    sample_weights: torch.Tensor | None = None,    # [B] optional non-negative reward weights
    eps: float = 1e-8,
) -> torch.Tensor:
    """Unified retrieval loss covering CE, LogQ, IPS/SNIPS, and Tsallis q."""
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")

    B, C = logits.shape
    if targets is None:
        if C < B:
            raise ValueError(f"Expected C >= B when targets is None, got logits shape {(B, C)}")
        targets = torch.arange(B, device=logits.device)

    logits_f = logits.float()

    # 1. Negative-sampling bias correction (orthogonal to positive IPS weight).
    if log_q_cand is not None:
        if log_q_cand.shape != (C,):
            raise ValueError(f"log_q_cand must have shape {(C,)}, got {tuple(log_q_cand.shape)}")
        logits_f = logits_f - log_q_cand.float().detach().unsqueeze(0)

    # 2. Accidental-hit masking (diagonal / target column always protected).
    if item_ids is not None:
        if item_ids.shape != (C,):
            raise ValueError(f"item_ids must have shape {(C,)}, got {tuple(item_ids.shape)}")
        logits_f = mask_duplicate_items(logits_f, item_ids, targets)

    # 3. Per-example cross-entropy in float32: ce_i = -log p_theta(pos_i | u_i).
    ce = F.cross_entropy(logits_f, targets, reduction="none")  # [B]

    # 4. Tsallis q stop-grad gradient surrogate:
    #      q = 1.0 -> 1 * ce            (grad = -grad(p_i) / p_i)
    #      q = 0.5 -> sg(p_i^0.5) * ce  (grad = -2 * grad(sqrt(p_i)))
    #      q = 0.0 -> sg(p_i^1.0) * ce  (grad = -grad(p_i))
    if q == 1.0:
        per_ex = ce
    else:
        with torch.no_grad():
            p_i = torch.exp(-ce).clamp(min=eps, max=1.0)
            tsallis_w = p_i.pow(1.0 - q)
        per_ex = tsallis_w * ce

    # 5. Tempered & clipped IPS weights for positive exposure bias.
    if alpha > 0.0:
        if log_pi_beta is None:
            raise ValueError("log_pi_beta is required when alpha > 0")
        if log_pi_beta.shape != (B,):
            raise ValueError(f"log_pi_beta must have shape {(B,)}, got {tuple(log_pi_beta.shape)}")
        w = torch.exp((-alpha * log_pi_beta.float().detach()).clamp(max=20.0))
        w = w.clamp(max=max_w)
    else:
        w = torch.ones(B, dtype=torch.float32, device=logits_f.device)

    # 6. Combine with optional external sample weights (e.g. net_user_value >= 0).
    if sample_weights is not None:
        sw = sample_weights.float().clamp(min=0.0)
        w = w * sw

    denom = w.sum()
    if denom <= 0.0:
        # Guard all-zero-weight batches cleanly (return differentiable 0, never NaN).
        return per_ex.sum() * 0.0

    if snips:
        return (w * per_ex).sum() / denom.clamp(min=eps)
    return (w * per_ex).mean()


def in_batch_ce_loss(
    user_embedding: torch.Tensor,
    item_embeddings: torch.Tensor,
    use_l2_norm: bool = False,
    temperature: float = 1.0,
    item_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Baseline `ce.mean()` in-batch softmax loss."""
    logits = compute_similarity_logits(user_embedding, item_embeddings, use_l2_norm, temperature)
    return ips_tsallis_retrieval_loss(logits, alpha=0.0, q=1.0, snips=False, item_ids=item_ids)


def logq_sampled_softmax_loss(
    user_embedding: torch.Tensor,
    item_embeddings: torch.Tensor,
    log_q_cand: torch.Tensor,
    use_l2_norm: bool = True,
    temperature: float = 0.07,
    item_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-batch sampled softmax with Yi et al. (2019) `logQ` negative debiasing."""
    logits = compute_similarity_logits(user_embedding, item_embeddings, use_l2_norm, temperature)
    return ips_tsallis_retrieval_loss(
        logits, alpha=0.0, q=1.0, snips=False, log_q_cand=log_q_cand, item_ids=item_ids
    )
