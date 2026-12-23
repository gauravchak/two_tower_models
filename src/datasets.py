"""Clean dataset adapter & MovieLens-1M implicit retrieval loader.

Defines a small `RetrievalSplit` contract so future impression-logged datasets
(KuaiRec, Open Bandit Dataset) can plug straight into the same benchmark harness.

MovieLens-1M protocol (leak-free):
  - Implicit positives: `rating >= 4`.
  - Per-user chronological leave-two-out (tie-broken deterministically by
    `(timestamp, row_idx)`): users with `< 3` positives are dropped.
    * `val`  = second-to-last positive (condition on `train_history`)
    * `test` = last positive           (condition on `train_history + [val]`)
  - `EmpiricalItemPropensity` (`Q(i)`) and Head (top 20%) / Tail (bottom 80%)
    item buckets are computed **strictly from `train_items`**.
"""

from __future__ import annotations

import collections
import dataclasses
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


@dataclasses.dataclass
class RetrievalSplit:
    """Dataset-agnostic implicit retrieval split for two-tower benchmarks."""

    name: str
    num_users: int
    num_items: int
    train_users: np.ndarray            # [N_train]
    train_items: np.ndarray            # [N_train]
    val_users: np.ndarray              # [N_val]
    val_items: np.ndarray              # [N_val]
    val_seen_items: List[List[int]]    # len N_val: train items to mask at eval
    test_users: np.ndarray             # [N_test]
    test_items: np.ndarray             # [N_test]
    test_seen_items: List[List[int]]   # len N_test: train + val items to mask at eval
    train_item_counts: np.ndarray      # [num_items] strictly from train_items
    head_item_mask: np.ndarray         # [num_items] bool, top 20% by train count
    has_logged_propensities: bool = False


def download_movielens_1m(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    ratings_path = data_dir / "ml-1m" / "ratings.dat"
    if ratings_path.exists():
        return ratings_path
    zip_path = data_dir / "ml-1m.zip"
    if not zip_path.exists():
        print(f"[data] Downloading {ML1M_URL} ...")
        urllib.request.urlretrieve(ML1M_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    if not ratings_path.exists():
        raise FileNotFoundError(f"Expected {ratings_path} after unzipping {zip_path}")
    return ratings_path


def load_movielens_1m(
    data_dir: Path = Path("data"),
    min_rating: int = 4,
    head_frac: float = 0.20,
) -> RetrievalSplit:
    ratings_path = download_movielens_1m(data_dir)
    user_events: Dict[int, List[Tuple[int, int, int]]] = collections.defaultdict(list)
    with ratings_path.open("r", encoding="latin-1") as f:
        for row_idx, line in enumerate(f):
            parts = line.strip().split("::")
            if len(parts) != 4:
                continue
            uid, iid, rating, ts = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            if rating >= min_rating:
                user_events[uid].append((ts, row_idx, iid))

    # Keep users with >= 3 positives so every user has >=1 train, 1 val, 1 test.
    kept_users = sorted(u for u, evs in user_events.items() if len(evs) >= 3)
    user_map = {u: idx for idx, u in enumerate(kept_users)}

    item_set = set()
    train_u, train_i = [], []
    val_u, val_i, val_seen = [], [], []
    test_u, test_i, test_seen = [], [], []

    # Build contiguous item IDs strictly from retained interactions.
    temp_train: Dict[int, List[int]] = {}
    temp_val: Dict[int, int] = {}
    temp_test: Dict[int, int] = {}
    for orig_u in kept_users:
        evs = sorted(user_events[orig_u], key=lambda x: (x[0], x[1]))
        items = [x[2] for x in evs]
        u = user_map[orig_u]
        tr = items[:-2]
        v = items[-2]
        te = items[-1]
        temp_train[u] = tr
        temp_val[u] = v
        temp_test[u] = te
        item_set.update(tr)
        item_set.add(v)
        item_set.add(te)

    # Re-index items 0..num_items-1 deterministically.
    item_map = {orig_i: idx for idx, orig_i in enumerate(sorted(item_set))}
    num_items = len(item_map)
    for u in range(len(kept_users)):
        tr_ids = [item_map[i] for i in temp_train[u]]
        v_id = item_map[temp_val[u]]
        te_id = item_map[temp_test[u]]
        for iid in tr_ids:
            train_u.append(u)
            train_i.append(iid)
        val_u.append(u)
        val_i.append(v_id)
        val_seen.append(sorted(set(tr_ids)))
        test_u.append(u)
        test_i.append(te_id)
        test_seen.append(sorted(set(tr_ids + [v_id])))

    train_items_arr = np.asarray(train_i, dtype=np.int64)
    counts = np.bincount(train_items_arr, minlength=num_items).astype(np.int64)

    # Head = top 20% items by train interaction count; Tail = bottom 80%.
    order = np.argsort(-counts, kind="stable")
    k_head = max(1, int(round(head_frac * num_items)))
    head_mask = np.zeros(num_items, dtype=bool)
    head_mask[order[:k_head]] = True

    return RetrievalSplit(
        name="MovieLens-1M",
        num_users=len(kept_users),
        num_items=num_items,
        train_users=np.asarray(train_u, dtype=np.int64),
        train_items=train_items_arr,
        val_users=np.asarray(val_u, dtype=np.int64),
        val_items=np.asarray(val_i, dtype=np.int64),
        val_seen_items=val_seen,
        test_users=np.asarray(test_u, dtype=np.int64),
        test_items=np.asarray(test_i, dtype=np.int64),
        test_seen_items=test_seen,
        train_item_counts=counts,
        head_item_mask=head_mask,
        has_logged_propensities=False,
    )


def evaluate_full_corpus(
    user_embs: torch.Tensor,          # [N_eval, D]
    item_embs: torch.Tensor,          # [num_items, D]
    targets: np.ndarray,              # [N_eval]
    seen_items: List[List[int]],      # len N_eval
    head_item_mask: np.ndarray,       # [num_items] bool
    ks: Tuple[int, ...] = (10, 20, 50),
    use_l2_norm: bool = True,
    batch_size: int = 512,
) -> Dict[str, float]:
    """Exact full-corpus masked evaluation: Recall@K, NDCG@10, Head/Tail R@20, Coverage@20."""
    import math
    import torch.nn.functional as F

    max_k = max(ks)
    u_all = F.normalize(user_embs.float(), p=2, dim=-1) if use_l2_norm else user_embs.float()
    v_all = F.normalize(item_embs.float(), p=2, dim=-1) if use_l2_norm else item_embs.float()
    v_t = v_all.t()

    n_eval = u_all.shape[0]
    recalls = {k: 0 for k in ks}
    ndcg10 = 0.0
    head_n = head_hit20 = 0
    tail_n = tail_hit20 = 0
    covered_20 = set()

    with torch.no_grad():
        for start in range(0, n_eval, batch_size):
            end = min(start + batch_size, n_eval)
            scores = torch.matmul(u_all[start:end], v_t)  # [b, C]
            for local_i, global_i in enumerate(range(start, end)):
                seen = seen_items[global_i]
                if seen:
                    scores[local_i, seen] = float("-inf")
            _, topk = torch.topk(scores, k=max_k, dim=1)
            topk_np = topk.cpu().numpy()
            for local_i, global_i in enumerate(range(start, end)):
                tgt = int(targets[global_i])
                preds = topk_np[local_i]
                is_head = bool(head_item_mask[tgt])
                for k in ks:
                    if tgt in preds[:k]:
                        recalls[k] += 1
                hit_pos = np.where(preds[:10] == tgt)[0]
                if len(hit_pos) > 0:
                    ndcg10 += 1.0 / math.log2(int(hit_pos[0]) + 2.0)
                hit20 = int(tgt in preds[:20])
                if is_head:
                    head_n += 1
                    head_hit20 += hit20
                else:
                    tail_n += 1
                    tail_hit20 += hit20
                covered_20.update(int(x) for x in preds[:20])

    out = {f"R@{k}": round(100.0 * recalls[k] / n_eval, 2) for k in ks}
    out["NDCG@10"] = round(100.0 * ndcg10 / n_eval, 2)
    out["Head_R@20"] = round(100.0 * head_hit20 / max(head_n, 1), 2)
    out["Tail_R@20"] = round(100.0 * tail_hit20 / max(tail_n, 1), 2)
    out["Coverage@20"] = round(100.0 * len(covered_20) / item_embs.shape[0], 2)
    return out
