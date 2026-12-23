"""
This derives from TwoTowerWithUserHistoryEncoder and adds both user and
position debiasing to the example weights.

We do user debiasing similar to TwoTowerWithUserDebiasedWeights
and position debiasing similar to TwoTowerWithPositionDebiasedWeights.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.two_tower_with_user_history_encoder import TwoTowerWithUserHistoryEncoder


class TwoTowerWithDebiasing(TwoTowerWithUserHistoryEncoder):
    """
    This derives from TwoTowerWithUserHistoryEncoder and adds both user and
    position debiasing to the example weights.

    We do user debiasing similar to TwoTowerWithUserDebiasedWeights
    and position debiasing similar to TwoTowerWithPositionDebiasedWeights.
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
        # Create an MLP to process user_embedding and position bias.
        self.user_debias_net_user_value = nn.Sequential(
            nn.Linear(item_id_embedding_dim + 1, 1)
        )

    def debias_net_user_value(
        self,
        net_user_value: torch.Tensor,  # [B]
        position: torch.Tensor,        # [B]
        user_embedding: torch.Tensor,  # [B, DI]
        max_w: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Combined reward-expectation debiasing by E[nuv | position, user].

        Fixes:
          - Squeezes E_nuv_position from [B, 1] -> [B] (prevents [B, B] MSE broadcast!).
          - Detaches user_embedding and E_nuv_position fed into user head so the two
            heads don't fight or leak into retrieval embeddings.
          - Uses softplus + eps and mean MSE, then detaches & clips final weight.
        """
        max_pos = self.position_bias_net_user_value.num_embeddings - 1
        pos_safe = position.long().clamp(0, max_pos)
        pos_raw = self.position_bias_net_user_value(pos_safe).squeeze(-1)  # [B]
        e_nuv_pos = F.softplus(pos_raw) + 1e-3                             # [B]

        user_in = torch.cat([user_embedding.detach(), e_nuv_pos.detach().unsqueeze(-1)], dim=-1)
        user_raw = self.user_debias_net_user_value(user_in).squeeze(-1)    # [B]
        e_nuv_user = F.softplus(user_raw) + 1e-3                           # [B]

        target = net_user_value.detach()
        pos_loss = F.mse_loss(input=e_nuv_pos, target=target, reduction="mean")
        user_loss = F.mse_loss(input=e_nuv_user, target=target, reduction="mean")

        debiased = (net_user_value / e_nuv_user.detach()).clamp(max=max_w)
        return debiased, user_loss + pos_loss
