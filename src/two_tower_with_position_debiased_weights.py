"""
This derives from TwoTowerWithUserHistoryEncoder and adds position debiasing to the example weights.

This is a specific example of what you can do in terms of modifying the weights. 
There is a lot more to try here. Softmax loss unfortunately is very sensitive to
how you are defining the positives. Hence, such experimentation is high ROI.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.two_tower_with_user_history_encoder import TwoTowerWithUserHistoryEncoder


class TwoTowerWithPositionDebiasedWeights(TwoTowerWithUserHistoryEncoder):
    """
    This derives from TwoTowerWithUserHistoryEncoder and adds position debiasing to
    the example weights. If you recall during training of two tower models we would
    compute softmax loss from all data points but then we would multiply the loss
    with an example level non-negative weight "net_user_value". This is expected to
    be 0 for hard negatives. This is how we in effect only learn from positives.

    Softmax loss unfortunately is very sensitive to how you are defining positives.
    Even a little allocation of positive weight to random items can hurt performance.
    """

    def __init__(
        self,
        num_items: int,
        user_id_hash_size: int,
        user_id_embedding_dim: int,
        user_features_size: int,
        user_history_seqlen: int,
        item_id_hash_size: int,
        item_id_embedding_dim: int,
        item_features_size: int,
        user_value_weights: List[float],
        mips_module: nn.Module,
    ) -> None:
        """
        params:
            num_items: the number of items to return per user/query
            user_id_hash_size: the size of the embedding table for users
            user_id_embedding_dim (DU): internal dimension
            user_features_size (IU): input feature size for users
            user_history_seqlen (H): length of the user history sequence
            item_id_hash_size: the size of the embedding table for items
            item_id_embedding_dim (DI): internal dimension
            item_features_size: (II) input feature size for items
            cross_features_size: (IC) size of cross features
            user_value_weights: T dimensional weights, such that a linear
                combination of point-wise immediate rewards is the best predictor
                of long term user satisfaction.
            mips_module: a module that computes the Maximum Inner Product Search (MIPS)
                over the item embeddings given the user embedding.
        """
        super().__init__(
            num_items=num_items,
            user_id_hash_size=user_id_hash_size,
            user_id_embedding_dim=user_id_embedding_dim,
            user_features_size=user_features_size,
            user_history_seqlen=user_history_seqlen,
            item_id_hash_size=item_id_hash_size,
            item_id_embedding_dim=item_id_embedding_dim,
            item_features_size=item_features_size,
            user_value_weights=user_value_weights,
            mips_module=mips_module,
        )
        # Create an embedding arch to process position
        self.position_bias_net_user_value = nn.Embedding(
            num_embeddings=100, embedding_dim=1
        )

    def debias_net_user_value(
        self,
        net_user_value: torch.Tensor,  # [B]
        position: torch.Tensor,        # [B]
        user_embedding: torch.Tensor,  # [B, DI]
        max_w: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reward-expectation debiasing by E[nuv | position] (distinct from exposure IPS)."""
        max_pos = self.position_bias_net_user_value.num_embeddings - 1
        pos_safe = position.long().clamp(0, max_pos)
        raw = self.position_bias_net_user_value(pos_safe).squeeze(-1)  # [B]
        estimated = F.softplus(raw) + 1e-3                             # [B]
        aux_loss = F.mse_loss(input=estimated, target=net_user_value.detach(), reduction="mean")
        debiased = (net_user_value / estimated.detach()).clamp(max=max_w)
        return debiased, aux_loss
