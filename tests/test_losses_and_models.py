"""Comprehensive tests for losses, propensity, all model subclasses, and training."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.baseline_mips_module import BaselineMIPSModule
from src.losses import (
    compute_similarity_logits,
    in_batch_ce_loss,
    ips_tsallis_retrieval_loss,
    logq_sampled_softmax_loss,
    mask_duplicate_items,
)
from src.propensity import DetachedPropensityEstimator, EmpiricalItemPropensity
from src.two_tower_base_plus_main_ranker_reward_model import TwoTowerWithMainRankerReward
from src.two_tower_base_retrieval import TwoTowerBaseRetrieval
from src.two_tower_plus_light_ranker import TwoTowerPlusLightRanker
from src.two_tower_plus_light_ranker_plus_main_ranker_kd import TwoTowerPlusLightRankerWithKD
from src.two_tower_with_debiasing import TwoTowerWithDebiasing
from src.two_tower_with_position_debiased_weights import TwoTowerWithPositionDebiasedWeights
from src.two_tower_with_user_debiased_weights import TwoTowerWithUserDebiasedWeights


def _make_common_kwargs():
    mips = BaselineMIPSModule(corpus_size=50, embedding_dim=16)
    return dict(
        num_items=5,
        user_id_hash_size=40,
        user_id_embedding_dim=16,
        user_features_size=6,
        item_id_hash_size=50,
        item_id_embedding_dim=16,
        item_features_size=6,
        user_value_weights=[1, 2],  # ints -> must become float32 buffer!
        mips_module=mips,
    )


def test_tsallis_exact_gradients_q_0_05_1():
    torch.manual_seed(0)
    base_logits = torch.randn(8, 8)
    targets = torch.arange(8)

    # q = 1.0 -> exact F.cross_entropy (value AND gradient)
    l1 = base_logits.clone().requires_grad_(True)
    l1_ref = base_logits.clone().requires_grad_(True)
    loss_1 = ips_tsallis_retrieval_loss(l1, targets=targets, alpha=0.0, q=1.0, snips=False)
    ref_1 = F.cross_entropy(l1_ref, targets)
    assert torch.allclose(loss_1, ref_1, atol=1e-6)
    loss_1.backward()
    ref_1.backward()
    assert torch.allclose(l1.grad, l1_ref.grad, atol=1e-6)

    # q = 0.5 -> gradient equals mean(-2 * grad(sqrt(p_i)))
    l05 = base_logits.clone().requires_grad_(True)
    l05_ref = base_logits.clone().requires_grad_(True)
    loss_05 = ips_tsallis_retrieval_loss(l05, targets=targets, alpha=0.0, q=0.5, snips=False)
    p05 = torch.softmax(l05_ref, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    ref_05 = (-2.0 * torch.sqrt(p05)).mean()
    loss_05.backward()
    ref_05.backward()
    assert torch.allclose(l05.grad, l05_ref.grad, atol=1e-5)

    # q = 0.0 -> gradient equals mean(-grad(p_i))
    l0 = base_logits.clone().requires_grad_(True)
    l0_ref = base_logits.clone().requires_grad_(True)
    loss_0 = ips_tsallis_retrieval_loss(l0, targets=targets, alpha=0.0, q=0.0, snips=False)
    p0 = torch.softmax(l0_ref, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    ref_0 = (-p0).mean()
    loss_0.backward()
    ref_0.backward()
    assert torch.allclose(l0.grad, l0_ref.grad, atol=1e-5)


def test_uniform_logq_equals_ce():
    torch.manual_seed(1)
    u = torch.randn(10, 8)
    v = torch.randn(10, 8)
    uniform_log_q = torch.full((10,), -torch.log(torch.tensor(10.0)).item())
    a = in_batch_ce_loss(u, v, use_l2_norm=True, temperature=0.1)
    b = logq_sampled_softmax_loss(u, v, uniform_log_q, use_l2_norm=True, temperature=0.1)
    assert torch.allclose(a, b, atol=1e-5)


def test_duplicate_mask_protects_diagonal():
    logits = torch.zeros(4, 4)
    item_ids = torch.tensor([10, 20, 10, 30])
    targets = torch.arange(4)
    masked = mask_duplicate_items(logits, item_ids, targets)
    # Diagonal must remain finite (0.0); duplicate (0,2) and (2,0) must be -inf.
    assert torch.isfinite(torch.diag(masked)).all()
    assert torch.isneginf(masked[0, 2]) and torch.isneginf(masked[2, 0])
    assert torch.isfinite(masked[0, 1]) and torch.isfinite(masked[1, 3])


def test_all_zero_sample_weights_no_nan():
    logits = torch.randn(6, 6, requires_grad=True)
    zeros = torch.zeros(6)
    loss = ips_tsallis_retrieval_loss(logits, sample_weights=zeros, alpha=0.0, q=1.0)
    assert torch.isfinite(loss) and float(loss.item()) == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and float(logits.grad.abs().max()) == 0.0


def test_all_model_subclasses_forward_backward_and_buffers():
    kw = _make_common_kwargs()
    hist_kw = dict(**kw, user_history_seqlen=8)
    B = 8
    uid = torch.randint(0, 40, (B,))
    uf = torch.randn(B, 6)
    uh = torch.randint(0, 50, (B, 8))
    iid = torch.randint(0, 50, (B,))
    itf = torch.randn(B, 6)
    pos = torch.randint(0, 120, (B,))  # tests >99 clamp safety!
    labels = torch.randint(0, 2, (B, 2)).float()

    models = [
        TwoTowerBaseRetrieval(**kw),
        TwoTowerWithUserDebiasedWeights(**hist_kw),
        TwoTowerWithPositionDebiasedWeights(**hist_kw),
        TwoTowerWithDebiasing(**hist_kw),
        TwoTowerPlusLightRanker(num_mips_items=10, num_ranker_user_embeddings=3, **hist_kw),
        TwoTowerWithMainRankerReward(**hist_kw),
    ]
    for m in models:
        assert "user_value_weights" in dict(m.named_buffers())
        assert m.user_value_weights.dtype == torch.float32
        assert "corpus" in dict(m.mips_module.named_buffers())
        top = m(uid, uf, uh)
        assert top.shape == (B, kw["num_items"])
        loss = m.train_forward(uid, uf, uh, iid, itf, pos, labels)
        assert torch.isfinite(loss)
        loss.backward()

    # Check KD placeholder raises NotImplementedError cleanly with matching signature.
    kd = TwoTowerPlusLightRankerWithKD(num_mips_items=10, num_ranker_user_embeddings=3, **hist_kw)
    with pytest.raises(NotImplementedError):
        kd.train_forward(uid, uf, uh, iid, itf, pos, torch.zeros(B, 4))


def test_debiasing_detaches_retrieval_embedding_and_pos_head():
    kw = _make_common_kwargs()
    m = TwoTowerWithDebiasing(user_history_seqlen=8, **kw)
    ue = torch.randn(8, 16, requires_grad=True)
    nuv = torch.ones(8)
    pos = torch.arange(8)
    debiased, aux_loss = m.debias_net_user_value(nuv, pos, ue)
    # Backward through debiasing alone must NOT leak gradient into user_embedding.
    (debiased.sum() + aux_loss).backward()
    assert ue.grad is None or float(ue.grad.abs().max()) == 0.0


def test_tiny_batch_overfit():
    torch.manual_seed(7)
    kw = _make_common_kwargs()
    m = TwoTowerBaseRetrieval(**kw, use_l2_norm=True, temperature=0.1)
    opt = torch.optim.Adam(m.parameters(), lr=2e-2)
    B = 8
    uid = torch.arange(B)
    uf = torch.randn(B, 6)
    uh = torch.zeros(B, 4, dtype=torch.long)
    iid = torch.arange(B)
    itf = torch.randn(B, 6)
    pos = torch.zeros(B, dtype=torch.long)
    labels = torch.ones(B, 2)

    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = m.train_forward(uid, uf, uh, iid, itf, pos, labels, mask_duplicates=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.1


def test_empirical_and_detached_propensity_recovery():
    train_ids = torch.tensor([0] * 80 + [1] * 15 + [2] * 5)
    emp = EmpiricalItemPropensity.from_item_ids(num_items=3, train_item_ids=train_ids, smoothing=0.0)
    assert torch.allclose(emp.probs, torch.tensor([0.8, 0.15, 0.05]), atol=1e-6)

    # Verify DetachedPropensityEstimator recovers known Bernoulli exposure rates.
    torch.manual_seed(3)
    true_pi = torch.tensor([0.85, 0.25, 0.05])
    feats = torch.eye(3)
    est = DetachedPropensityEstimator(feature_dim=3, hidden_dim=16, max_positions=2)
    opt = torch.optim.Adam(est.parameters(), lr=0.05)
    for _ in range(150):
        idx = torch.randint(0, 3, (512,))
        exp = (torch.rand(512) < true_pi[idx]).float()
        opt.zero_grad()
        est.loss(feats[idx], exp).backward()
        opt.step()
    pred_pi = torch.exp(est.predict_log_propensity(feats))
    assert float((pred_pi - true_pi).abs().max()) < 0.08
