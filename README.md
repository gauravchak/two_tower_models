# two_tower_models

This is companion repository to [two tower models](https://recsysml.substack.com/p/two-tower-models-for-retrieval-of), a commonly used approach to retrieval / candidate generation in recommender systems. The goal of this repository is to show how to increase the alignment of retrieval with ranking.

## [two_tower_base_retrieval.py](./src/two_tower_base_retrieval.py)

This shows a sample implementation of two tower models in PyTorch.
![impl_two_tower_base_retrieval](./images/impl_two_tower_base_retrieval.png)

### [user_history_encoder.py](./src/user_history_encoder.py)

While the base implementation does a good job of encoding causality based on user features and what is specific to the user's interests, it does not learn what can be inferred from user history. In this file we build a module to encode user history. We encode using both mean-pooling and stacked self attention.
In practise, you might need a preprocessing layer that combines multiple types of interactions, depicted here as the green series "L_{i}" and the blue series "K_{i}".
In the history encoding youy could have a NN module that takes the differnt interactions, presumably each of those being boolean and represented as an action embedding, and the item embedding and emits a combined embedding, depicted as the purple "C_{i}" series. This is what we apply mean-pooling and self attention on top of.

![user_history_encoder](./images/user_history_encoder.png)

### [two_tower_with_user_history_encoder.py](./src/two_tower_with_user_history_encoder.py)

This uses the UserHistoryEncoder above to add to the user tower.

### [two_tower_with_debiasing.py](./src/two_tower_with_debiasing.py)

Since we are using net user value to estimate the relevance, isolating the part of the user value that is truly impacted by the item by removing the part explained by position and user value helps to get a clean signal.

![debiasing_the_label_of_two_tower_models](./images/debiasing_the_label_of_two_tower_models.png)

## [two_tower_plus_light_ranker.py](./src/two_tower_plus_light_ranker.py)

This extends TwoTowerWithPositionDebiasedWeights from above and implements a pointwise ranking module,
broadly described in [Revisting neural accelerators](https://arxiv.org/abs/2306.04039).
We chose this since implementing a light ranking in the retrieval system is an intuitive way to
increase consistency with main ranking.

## [two_tower_plus_light_ranker_plus_main_ranker_kd.py](./src/two_tower_plus_light_ranker_plus_main_ranker_kd.py)

Then we extend this to adding knowledge distillation from ranking models. This is similar 
to the approach described in [How to reduce the cost of ranking by knowledge distillation](https://recsysml.substack.com/p/how-to-reduce-cost-of-ranking-by)

## [two_tower_base_plus_main_ranker_reward_model.py](./src/two_tower_base_plus_main_ranker_reward_model.py)

In this step we add a further layer of funnel consistency where, inspired by
[RLHF](https://arxiv.org/abs/1909.08593), we use the ranking model as a "reward model"
and learn how to make the retrieval more aligned with the ranking model.

## [baseline_mips_module.py](./src/baseline_mips_module.py)

This is a helper file with a matrix multiplication approach to maximum inner product search (`update_corpus()` replaces the buffer with learned item embeddings).
This helps us in having a PyTorch implementation to write tests on.

## Loss Suite, Propensity Estimators & MovieLens-1M Benchmark

[`src/losses.py`](./src/losses.py) provides a clean, float32-safe progression from baseline `ce.mean()` to `logQ` negative-sampling debiasing, tempered/clipped IPS/SNIPS, and fixed-`q` Tsallis stop-grad gradient surrogates (`q ∈ {0.0, 0.5, 1.0}`), while [`src/propensity.py`](./src/propensity.py) separates train-split empirical frequency priors (`EmpiricalItemPropensity`) from impression-trained auxiliary propensity heads (`DetachedPropensityEstimator`, validated against ground-truth `π_β` in [`train/benchmark_synthetic_ips.py`](./train/benchmark_synthetic_ips.py): Pearson `r = 0.9648`, MAE `0.0119`).

<p align="center">
  <img src="./images/movielens_1m_ablation.png" width="100%" alt="Figure 1: MovieLens-1M two-tower retrieval ablation across CE, LogQ, popularity-IPS, and Tsallis q" />
  <br />
  <sub><b>Figure 1.</b> <i>MovieLens-1M full-corpus retrieval ablation</i> (<code>rating ≥ 4</code>, chronological leave-two-out, 6,035 users, 3,533 items, seen items masked at eval, <code>dim=64, bs=512, 12 epochs, lr=5e-3</code>, seed 42). <b>(A)</b> Overall, Head (top 20% train items), and Tail (bottom 80% train items) Recall@20. <b>(B)</b> Head–Tail Pareto frontier with marker area proportional to Coverage@20. Note that popularity-based <code>pop-IPS</code> uses item frequency <i>Q</i>(<i>i</i>) as a proxy because MovieLens-1M has no logged impressions — demonstrating empirically why dividing positive loss by <i>Q</i>(<i>i</i>)<sup>α</sup> conflates exposure with true relevance.</sub>
</p>

| Config | Best Ep | `R@10` | `R@20` | `R@50` | `NDCG@10` | `Head R@20` | `Tail R@20` | `Cov@20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ce_raw` *(unnorm dot)* | 1 | 4.24 | 7.94 | 15.10 | 2.02 | 7.40 | 8.87 | 72.2% |
| `ce_l2` *(L2 + τ=0.1, `q=1.0`)* | 12 | 4.41 | 8.37 | 16.39 | 2.10 | 7.12 | **10.55** | 99.6% |
| **`logq`** *(neg debias, `q=1.0`)* | 10 | **7.92** | **14.83** | **27.89** | **3.88** | **21.66** | 2.91 | 55.0% |
| **`logq_tsallis_q0.5`** *(neg debias + `q=0.5`)* | 10 | 6.45 | 11.58 | 23.74 | 3.19 | 13.40 | 8.41 | 88.5% |
| `tsallis_q0.5` | 5 | 4.08 | 7.17 | 14.18 | 1.92 | 5.58 | 9.96 | 99.9% |
| `tsallis_q0.0` *(vanishing grad)* | 1 | 2.45 | 4.57 | 8.38 | 1.19 | 4.95 | 3.91 | **100.0%** |
| `ips_a0.5` *(pop-IPS proxy, α=0.5)* | 10 | 2.97 | 5.40 | 11.12 | 1.45 | 3.47 | 8.78 | **100.0%** |
| `ips_a1.0` *(pop-IPS proxy, α=1.0)* | 12 | 2.15 | 3.48 | 6.98 | 1.06 | 1.36 | 7.19 | 99.3% |
| `ips_a0.5_q0.5` | 6 | 1.99 | 3.23 | 6.25 | 0.89 | 1.28 | 6.64 | 99.0% |

*Key takeaways from **Figure 1**: (1) `logQ` negative-sampling correction boosts overall `R@20` by +77% (`8.37 → 14.83`), but collapses Tail Recall (`10.55 → 2.91`). (2) Combining **`logQ` + Tsallis `q = 0.5`** lands cleanly on the Pareto frontier (`R@20 = 11.58`, `Tail = 8.41`, `Cov = 88.5%`). (3) `tsallis_q0.0` stalls early (`4.57`), echoing Commitment Tuning's vanishing-gradient behavior. (4) Applying `pop-IPS` on MovieLens-1M hurts both overall and Head Recall because frequency mixes exposure with relevance — motivating true impression-logged benchmarks (KuaiRec / Open Bandit Dataset) next.*

### Run Tests & Benchmarks
```bash
pytest -v
python -m train.train --num_epochs 2 --device cpu
python train/benchmark_synthetic_ips.py
python train/benchmark_movielens.py --epochs 12 --device cpu
```

# References

1. [Seminal paper on two tower models in Youtube](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)

------

_Disclaimer:_ These are the personal creations/opinions of the author(s). Any artifacts, opinions stated here are theirs and not representative of their current or prior employer(s). Apart from publicly available information, any other information here is not claimed to refer to any company including ones the author(s) may have worked in or been associated with.
