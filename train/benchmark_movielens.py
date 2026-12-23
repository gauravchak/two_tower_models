#!/usr/bin/env python3
"""Orthogonal two-tower retrieval benchmark on MovieLens-1M (CPU-friendly).

Compares:
  1. `ce_raw`           — plain unnormalized dot-product `ce.mean()` baseline
  2. `ce_l2`            — L2-norm + temp=0.1 `ce.mean()` (dup-masked)
  3. `logq`             — `ce_l2` + Yi et al. (2019) `logQ` negative correction
  4. `ips_a0.5`         — `ce_l2` + power-IPS `alpha=0.5` (SNIPS, popularity proxy!)
  5. `ips_a1.0`         — `ce_l2` + full IPS `alpha=1.0` (SNIPS, popularity proxy!)
  6. `tsallis_q0.0`     — `ce_l2` + Tsallis `q=0.0` (expected prob grad)
  7. `tsallis_q0.5`     — `ce_l2` + Tsallis `q=0.5`
  8. `tsallis_q1.0`     — `ce_l2` + Tsallis `q=1.0` (same as `ce_l2`, sanity check)
  9. `logq_tsallis_q0.5`— `logQ` + Tsallis `q=0.5`
 10. `ips_a0.5_q0.5`    — power-IPS `alpha=0.5` + Tsallis `q=0.5`

Note: MovieLens-1M has NO logged unclicked impressions or true `pi_beta`, so
`log_pi_beta` here is explicitly a **popularity frequency proxy** computed
strictly from the train split (`EmpiricalItemPropensity`). For true `pi_beta`
recovery validation of `DetachedPropensityEstimator`, see
`train/benchmark_synthetic_ips.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import RetrievalSplit, evaluate_full_corpus, load_movielens_1m
from src.losses import compute_similarity_logits, ips_tsallis_retrieval_loss
from src.propensity import EmpiricalItemPropensity


class CompactTwoTower(nn.Module):
    """Minimal fast two-tower model for controlled loss ablations on IDs."""

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)

    def encode_users(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_emb(user_ids)

    def encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_emb(item_ids)


CONFIGS: List[Dict] = [
    {"name": "ce_raw",            "l2": False, "temp": 1.0, "logq": False, "alpha": 0.0, "q": 1.0, "dup_mask": False},
    {"name": "ce_l2",             "l2": True,  "temp": 0.1, "logq": False, "alpha": 0.0, "q": 1.0, "dup_mask": True},
    {"name": "logq",              "l2": True,  "temp": 0.1, "logq": True,  "alpha": 0.0, "q": 1.0, "dup_mask": True},
    {"name": "ips_a0.5",          "l2": True,  "temp": 0.1, "logq": False, "alpha": 0.5, "q": 1.0, "dup_mask": True},
    {"name": "ips_a1.0",          "l2": True,  "temp": 0.1, "logq": False, "alpha": 1.0, "q": 1.0, "dup_mask": True},
    {"name": "tsallis_q0.0",      "l2": True,  "temp": 0.1, "logq": False, "alpha": 0.0, "q": 0.0, "dup_mask": True},
    {"name": "tsallis_q0.5",      "l2": True,  "temp": 0.1, "logq": False, "alpha": 0.0, "q": 0.5, "dup_mask": True},
    {"name": "tsallis_q1.0",      "l2": True,  "temp": 0.1, "logq": False, "alpha": 0.0, "q": 1.0, "dup_mask": True},
    {"name": "logq_tsallis_q0.5", "l2": True,  "temp": 0.1, "logq": True,  "alpha": 0.0, "q": 0.5, "dup_mask": True},
    {"name": "ips_a0.5_q0.5",     "l2": True,  "temp": 0.1, "logq": False, "alpha": 0.5, "q": 0.5, "dup_mask": True},
]


def run_one_config(
    split: RetrievalSplit,
    prop: EmpiricalItemPropensity,
    cfg: Dict,
    epochs: int,
    batch_size: int,
    emb_dim: int,
    lr: float,
    seed: int,
    device: str,
    max_w: float = 20.0,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CompactTwoTower(split.num_users, split.num_items, emb_dim=emb_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    u_tr = torch.from_numpy(split.train_users).to(device)
    i_tr = torch.from_numpy(split.train_items).to(device)
    n_tr = u_tr.shape[0]
    prop = prop.to(device)

    all_item_ids = torch.arange(split.num_items, device=device)
    val_u_t = torch.from_numpy(split.val_users).to(device)
    test_u_t = torch.from_numpy(split.test_users).to(device)

    best_val_r20 = -1.0
    best_ep = 0
    best_test = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        loss_sum = 0.0
        steps = 0
        for st in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[st : st + batch_size]
            bu = u_tr[idx]
            bi = i_tr[idx]
            ue = model.encode_users(bu)
            ie = model.encode_items(bi)
            logits = compute_similarity_logits(ue, ie, use_l2_norm=cfg["l2"], temperature=cfg["temp"])
            log_p = prop.get_log_prob(bi)
            # For IPS on a normalized item frequency prior Q(i) (~1/num_items),
            # divide by mean Q (1/num_items) so weights center around ~1.0
            # instead of every item saturating `max_w=20.0` (SNIPS is scale-invariant).
            log_pi_rel = log_p + float(np.log(split.num_items))
            loss = ips_tsallis_retrieval_loss(
                logits=logits,
                log_pi_beta=log_pi_rel if cfg["alpha"] > 0 else None,
                alpha=cfg["alpha"],
                q=cfg["q"],
                max_w=max_w,
                snips=True,
                log_q_cand=log_p if cfg["logq"] else None,
                item_ids=bi if cfg["dup_mask"] else None,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            steps += 1

        if ep in (1, max(1, epochs // 2), epochs) or ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                item_all = model.encode_items(all_item_ids)
                val_u = model.encode_users(val_u_t)
                vm = evaluate_full_corpus(
                    val_u, item_all, split.val_items, split.val_seen_items,
                    split.head_item_mask, use_l2_norm=cfg["l2"],
                )
            if vm["R@20"] >= best_val_r20:
                best_val_r20 = vm["R@20"]
                best_ep = ep
                with torch.no_grad():
                    test_u = model.encode_users(test_u_t)
                    best_test = evaluate_full_corpus(
                        test_u, item_all, split.test_items, split.test_seen_items,
                        split.head_item_mask, use_l2_norm=cfg["l2"],
                    )

    wall = round(time.perf_counter() - t0, 1)
    return {
        "name": cfg["name"],
        "config": cfg,
        "best_epoch": best_ep,
        "best_val_R@20": best_val_r20,
        "test": best_test,
        "wall_sec": wall,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="results/movielens_1m_sweep.jsonl")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--emb-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--only", default="", help="Comma-separated config names")
    args = parser.parse_args()

    split = load_movielens_1m(Path(args.data_dir))
    print(
        f"[data] {split.name}: users={split.num_users}, items={split.num_items}, "
        f"train={len(split.train_items)}, val={len(split.val_items)}, test={len(split.test_items)}, "
        f"head_items={int(split.head_item_mask.sum())}"
    )
    prop = EmpiricalItemPropensity.from_item_ids(
        split.num_items, torch.from_numpy(split.train_items), smoothing=1.0
    )

    cfgs = CONFIGS
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cfgs = [c for c in CONFIGS if c["name"] in wanted]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for cfg in cfgs:
        res = run_one_config(
            split, prop, cfg, args.epochs, args.batch_size,
            args.emb_dim, args.lr, args.seed, args.device,
        )
        results.append(res)
        t = res["test"]
        print(
            f"{cfg['name']:18s} | ep={res['best_epoch']:2d} | "
            f"R@10={t['R@10']:5.2f} R@20={t['R@20']:5.2f} R@50={t['R@50']:5.2f} | "
            f"NDCG@10={t['NDCG@10']:5.2f} | Head={t['Head_R@20']:5.2f} Tail={t['Tail_R@20']:5.2f} | "
            f"Cov@20={t['Coverage@20']:5.2f} | {res['wall_sec']:5.1f}s",
            flush=True,
        )

    out_path.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    print(f"[done] Saved {len(results)} results to {out_path}")


if __name__ == "__main__":
    main()
