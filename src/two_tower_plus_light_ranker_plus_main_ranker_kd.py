from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.two_tower_plus_light_ranker import TwoTowerPlusLightRanker


class TwoTowerPlusLightRankerWithKD(TwoTowerPlusLightRanker):
    """
    This derives from TwoTowerPlusLightRanker and adds knowledge distillation.

    This uses logged scores from the late stage ranker as a label for the
    light ranker that is trained jointly in TwoTowerPlusLightRanker.
    To do that, we assume the light ranker predicts a few more auxiliary logits.
    These are only used during train_forward and not during inference. These
    are used to compute the loss against the logged "soft labels" from the late
    stage ranker.
    """
    def __init__(
        self,
        num_items: int,
        num_mips_items: int,
        num_ranker_user_embeddings: int,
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
            num_mips_items: the number of items to retrieve using the mips module
            num_ranker_user_embeddings: the number of user embeddings for light ranker
            user_id_hash_size: the size of the embedding table for users
            user_id_embedding_dim (DU): internal dimension
            user_features_size (IU): input feature size for users
            user_history_seqlen (H): length of the user history sequence
            item_id_hash_size: the size of the embedding table for items
            item_id_embedding_dim (DI): internal dimension
            item_features_size: (II) input feature size for items
            user_value_weights: T dimensional weights, such that a linear
                combination of point-wise immediate rewards is the best predictor
                of long term user satisfaction.
            mips_module: a module that computes the Maximum Inner Product Search (MIPS)
                over the item embeddings given the user embedding.
        """
        super().__init__(
            num_items=num_items,
            num_mips_items=num_mips_items,
            num_ranker_user_embeddings=num_ranker_user_embeddings,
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

    def train_forward(
        self,
        user_id: torch.Tensor,       # [B]
        user_features: torch.Tensor, # [B, IU]
        user_history: torch.Tensor,  # [B, H]
        item_id: torch.Tensor,       # [B]
        item_features: torch.Tensor, # [B, II]
        position: torch.Tensor,      # [B]
        labels: torch.Tensor,        # [B, 2 * T]
    ) -> torch.Tensor:
        """Experimental placeholder (not yet implemented)."""
        raise NotImplementedError(
            "TwoTowerPlusLightRankerWithKD.train_forward is experimental and not yet implemented."
        )
