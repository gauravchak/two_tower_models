#!/usr/bin/env python3
"""Synthetic biased-logging validation where TRUE `pi_beta` is known.

Why this exists: MovieLens-1M lacks logged unclicked impressions, so a neural
`pi_beta_hat` cannot be identified there. Here we construct a ground-truth
factorized world with:
  - Heavy popularity exposure skew (`pi_beta(i)` spans ~100x from head to tail)
  - Binary exposure indicator `exposed ~ Bernoulli(pi_beta(i))`
  - True user-item relevance `r(u, i)` independent of exposure skew
We verify that:
  1. `DetachedPropensityEstimator` recovers true `pi_beta(i)` (high Pearson r).
  2. IPS/SNIPS using `pi_beta_hat` improves unbiased Tail Recall@20 over `ce.mean()`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.losses import compute_similarity_logits, ips_tsallis_retrieval_loss
from src.propensity import DetachedPropensityEstimator


def run_synthetic_benchmark(seed: int = 42) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_users, num_items, dim = 300, 120, 16
    true_u = F.normalize(torch.randn(num_users, dim), dim=-1)
    true_i = F.normalize(torch.randn(num_items, dim), dim=-1)

    # Heavy Zipf-like exposure skew independent of relevance!
    ranks = np.arange(1, num_items + 1, dtype=np.float32)
    raw_pi = 0.85 / (ranks ** 0.85)
    raw_pi = np.clip(raw_pi, 0.015, 0.85)
    true_pi = torch.from_numpy(raw_pi)  # [num_items]
    head_mask = np.zeros(num_items, dtype=bool)
    head_mask[:24] = True  # top 20%

    # Sample impression log (user, item, exposed, clicked_if_exposed).
    n_impr = 160000
    u_impr = torch.randint(0, num_users, (n_impr,))
    i_impr = torch.randint(0, num_items, (n_impr,))
    exposed = (torch.rand(n_impr) < true_pi[i_impr]).float()
    # True positive relevance: top-12 items per user are relevant (~10% base rate).
    all_rel = torch.matmul(true_u, true_i.t())
    rel_topk = torch.topk(all_rel, k=12, dim=1).indices
    pos_matrix = torch.zeros(num_users, num_items, dtype=torch.bool)
    pos_matrix.scatter_(1, rel_topk, True)
    clicked = exposed * pos_matrix[u_impr, i_impr].float()

    # Stage 1: train DetachedPropensityEstimator on impression exposure logs!
    item_feats = torch.eye(num_items)
    prop_est = DetachedPropensityEstimator(feature_dim=num_items, hidden_dim=32, max_positions=4)
    p_opt = torch.optim.Adam(prop_est.parameters(), lr=3e-2)
    for _ in range(200):
        idx = torch.randint(0, n_impr, (2048,))
        loss_p = prop_est.loss(item_feats[i_impr[idx]], exposed[idx])
        p_opt.zero_grad()
        loss_p.backward()
        p_opt.step()

    pred_log_pi = prop_est.predict_log_propensity(item_feats)
    pred_pi = torch.exp(pred_log_pi).numpy()
    corr = float(np.corrcoef(raw_pi, pred_pi)[0, 1])
    mae = float(np.mean(np.abs(raw_pi - pred_pi)))

    # Stage 2: train two-tower on observed clicks only (CE vs IPS with pi_beta_hat vs oracle).
    click_idx = torch.where(clicked > 0.5)[0]
    cu, ci = u_impr[click_idx], i_impr[click_idx]

    def train_eval(mode: str) -> dict:
        torch.manual_seed(seed)
        ue_tbl = nn.Embedding(num_users, dim)
        ie_tbl = nn.Embedding(num_items, dim)
        nn.init.normal_(ue_tbl.weight, std=0.05)
        nn.init.normal_(ie_tbl.weight, std=0.05)
        opt = torch.optim.Adam(list(ue_tbl.parameters()) + list(ie_tbl.parameters()), lr=2e-2)
        for _ in range(300):
            b = torch.randint(0, len(cu), (256,))
            bu, bi = cu[b], ci[b]
            logits = compute_similarity_logits(ue_tbl(bu), ie_tbl(bi), use_l2_norm=True, temperature=0.1)
            if mode == "ce":
                loss = ips_tsallis_retrieval_loss(logits, alpha=0.0, q=1.0, snips=True, item_ids=bi)
            elif mode == "ips_hat":
                loss = ips_tsallis_retrieval_loss(
                    logits, log_pi_beta=pred_log_pi[bi], alpha=1.0, q=1.0, max_w=50.0, snips=True, item_ids=bi
                )
            else:  # oracle
                loss = ips_tsallis_retrieval_loss(
                    logits, log_pi_beta=torch.log(true_pi[bi]), alpha=1.0, q=1.0, max_w=50.0, snips=True, item_ids=bi
                )
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            u_n = F.normalize(ue_tbl.weight, dim=-1)
            i_n = F.normalize(ie_tbl.weight, dim=-1)
            sc = torch.matmul(u_n, i_n.t())
            topk = torch.topk(sc, k=12, dim=1).indices.numpy()
        hits = tail_hits = tail_n = head_hits = head_n = 0
        for u in range(num_users):
            for tgt in rel_topk[u].numpy():
                h = int(tgt in topk[u])
                hits += h
                if head_mask[tgt]:
                    head_n += 1
                    head_hits += h
                else:
                    tail_n += 1
                    tail_hits += h
        return {
            "R@12": round(100.0 * hits / (num_users * 12), 2),
            "Head_R@12": round(100.0 * head_hits / max(head_n, 1), 2),
            "Tail_R@12": round(100.0 * tail_hits / max(tail_n, 1), 2),
        }

    out = {
        "n_clicks": int(len(cu)),
        "propensity_pearson_r": round(corr, 4),
        "propensity_mae": round(mae, 4),
        "ce": train_eval("ce"),
        "ips_pi_beta_hat": train_eval("ips_hat"),
        "ips_oracle": train_eval("oracle"),
    }
    return out


if __name__ == "__main__":
    res = run_synthetic_benchmark()
    print(json.dumps(res, indent=2))
    out_p = Path("results/synthetic_ips.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
