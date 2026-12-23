"""
This is a baseline implementation of a two-tower based candidate generator
(retrieval) in a recommender system.
Ref: https://recsysml.substack.com/p/two-tower-models-for-retrieval-of

In training we create a user embedding from user features. In this example, we
are ignoring user history features. They will be handled in a follow on derived
class. We compute item embeddings for the items in the batch and use the user
embedding and item embeddings to compute a softmax loss. We assume the training
data comprises of all items impressed by the user. Hence it includes both
positive and hard negatives. We weight the loss by the net_user_value, which
is a linear combination of point-wise immediate rewards. Hence the loss is
effectively derived only from the "positives", as is assumed in two-tower
models.
"""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline_mips_module import BaselineMIPSModule
from src.losses import compute_similarity_logits, ips_tsallis_retrieval_loss


class TwoTowerBaseRetrieval(nn.Module):
    """Two-tower model for candidate retrieval in recommender systems."""

    def __init__(
        self,
        num_items: int,
        user_id_hash_size: int,
        user_id_embedding_dim: int,
        user_features_size: int,
        item_id_hash_size: int,
        item_id_embedding_dim: int,
        item_features_size: int,
        user_value_weights: List[float],
        mips_module: BaselineMIPSModule,
        use_l2_norm: bool = False,
        temperature: float = 1.0,
        padding_idx: Optional[int] = None,
    ) -> None:
        """
        Initialize the TwoTowerBaseRetrieval model.

        params:
            num_items: the number of items to return per user/query
            user_id_hash_size: the size of the embedding table for users
            user_id_embedding_dim (DU): internal dimension
            user_features_size (IU): input feature size for users
            item_id_hash_size: the size of the embedding table for items
            item_id_embedding_dim (DI): internal dimension
            item_features_size: (II) input feature size for items
            user_value_weights: T dimensional weights, such that a linear
                combination of point-wise immediate rewards is the best
                predictor of long term user satisfaction.
            mips_module: a module that computes the Maximum Inner Product
                Search (MIPS) over the item embeddings given the user
                embedding.
        """
        super().__init__()
        self.num_items = num_items
        # Register as float32 buffer so .to(device) moves it safely and ints don't stay int64.
        self.register_buffer(
            "user_value_weights",
            torch.tensor(user_value_weights, dtype=torch.float32),
        )
        self.mips_module = mips_module
        self.use_l2_norm = use_l2_norm
        self.temperature = temperature
        self.padding_idx = padding_idx

        # Create the machinery for user tower

        # 1. Create a module to represent user preference by a table lookup.
        # Please see https://github.com/gauravchak/user_preference_modeling
        # for other ways to represent user preference embedding.
        self.user_id_embedding_arch = nn.Embedding(
            user_id_hash_size, user_id_embedding_dim
        )
        # 2. Create an arch to process the user_features. We are using one
        # hidden layer of 256 dimensions. This is just a reasonable default.
        # You can experiment with other architectures.
        self.user_features_arch = nn.Sequential(
            nn.Linear(user_features_size, 256),
            nn.ReLU(),
            nn.Linear(256, user_id_embedding_dim),
        )
        # 3. Create an arch to process the user_tower_input
        # Input dimension =
        #   user_id_embedding_dim from get_user_embedding,
        #      essentially based on user_id
        #   + user_id_embedding_dim from user_features_arch,
        #      essentially based on user_features
        # Output dimension = item_id_embedding_dim
        # The output of this arch will be used for MIPS module.
        # Hence the output dimension needs to be same as the item tower output.
        self.user_tower_arch = nn.Linear(
            in_features=2 * user_id_embedding_dim,
            out_features=item_id_embedding_dim,
        )

        # Create the archs for item tower
        # 1. Embedding layers for item id
        self.item_id_embedding_arch = nn.Embedding(
            item_id_hash_size, item_id_embedding_dim, padding_idx=padding_idx
        )
        # 2. Create an arch to process the item_features
        self.item_features_arch = nn.Sequential(
            nn.Linear(item_features_size, 256),
            nn.ReLU(),
            nn.Linear(256, item_id_embedding_dim),
        )
        # 3. Create an arch to process the item_tower_input
        self.item_tower_arch = nn.Linear(
            in_features=2 * item_id_embedding_dim,  # concat id and features
            out_features=item_id_embedding_dim,
        )

    def get_user_embedding(
        self,
        user_id: torch.Tensor,  # [B]
        user_features: torch.Tensor,  # [B, IU]
    ) -> torch.Tensor:
        """
        Extract user representation via memorization/generalization
        The API is same as the multiple ways of user representation implemented
        in https://github.com/gauravchak/user_preference_modeling
        In particular, we recommend trying the Mixture of Represenations
        implementation in https://github.com/gauravchak/user_preference_modeling/blob/main/src/user_mo_representations.py#L62

        In this implementation we use an embedding table lookup approach.
        """
        user_id_embedding = self.user_id_embedding_arch(user_id)
        return user_id_embedding

    def process_user_features(
        self,
        user_id: torch.Tensor,  # [B]
        user_features: torch.Tensor,  # [B, IU]
        user_history: torch.Tensor,  # [B, H]
    ) -> torch.Tensor:
        """
        Process the user features to compute the input to user tower arch.

        Args:
            user_id (torch.Tensor): Tensor containing the user IDs. Shape: [B]
            user_features (torch.Tensor): Tensor containing the user features. Shape: [B, IU]
            user_history (torch.Tensor): For each batch an H length history of ids. Shape: [B, H]
                In this base implementation this is unused. In subclasses this
                affects the computation.

        Returns:
            torch.Tensor: Shape: [B, 2 * DU]
        """
        user_id_embedding = self.get_user_embedding(
            user_id=user_id, user_features=user_features
        )  # [B, DU]

        # Process user features
        user_features_embedding = self.user_features_arch(
            user_features
        )  # [B, DU]

        # Concatenate the inputs. This will be used in future to compute
        # the next user embedding.
        user_tower_input = torch.cat(
            [user_id_embedding, user_features_embedding], dim=1
        )
        return user_tower_input

    def compute_user_embedding(
        self,
        user_id: torch.Tensor,  # [B]
        user_features: torch.Tensor,  # [B, IU]
        user_history: torch.Tensor,  # [B, H]
    ) -> torch.Tensor:
        """
        Compute the user embedding. This will be used to query mips.

        Args:
            user_id: the user id
            user_features: the user features. We are assuming these are all dense features.
                In practice you will probably want to support sparse embedding features as well.
            user_history: for each user, the history of items they have interacted with.
                This is a tensor of item ids. Here we are assuming that the history is
                a fixed length, but in practice you will probably want to support variable
                length histories. jagged tensors are a good way to do this.
                This is NOT USED in this implementation. It is handled in a follow on derived class.

        Returns:
            torch.Tensor: Tensor containing query user embeddings. Shape: [B, DI]
        """
        user_tower_input = self.process_user_features(
            user_id=user_id, user_features=user_features, user_history=user_history
        )
        # Compute the user embedding
        user_embedding = self.user_tower_arch(user_tower_input)  # [B, DI]
        return user_embedding

    def compute_item_embeddings(
        self,
        item_id: torch.Tensor,  # [B]
        item_features: torch.Tensor,  # [B, II]
    ) -> torch.Tensor:
        """
        Process item_id and item_features to compute item embeddings.

        Args:
            item_id (torch.Tensor): Tensor containing item IDs. Shape: [B]
            item_features (torch.Tensor): Tensor containing item features. Shape: [B, II]

        Returns:
            torch.Tensor: Tensor containing item embeddings. Shape: [B, DI]
        """
        # Process item id
        item_id_embedding = self.item_id_embedding_arch(item_id)
        # Process item features
        item_features_embedding = self.item_features_arch(item_features)
        # Concatenate the inputs and pass them through item_tower_arch to
        # compute the item embedding.
        item_tower_input = torch.cat(
            [item_id_embedding, item_features_embedding], dim=1
        )
        # Compute the item embedding
        item_embedding = self.item_tower_arch(item_tower_input)  # [B, DI]
        return item_embedding

    def forward(
        self,
        user_id: torch.Tensor,  # [B]
        user_features: torch.Tensor,  # [B, IU]
        user_history: torch.Tensor,  # [B, H]
    ) -> torch.Tensor:
        """This is used for inference.

        Compute the user embedding and return the top num_items items using the mips module.

        Args:
            user_id (torch.Tensor): Tensor representing the user ID. Shape: [B]
            user_features (torch.Tensor): Tensor representing the user features. Shape: [B, IU]
            user_history (torch.Tensor): Tensor representing the user history. Shape: [B, H]

        Returns:
            torch.Tensor: Tensor representing the top num_items items. Shape: [B, num_items]
        """
        # Compute the user embedding
        user_embedding = self.compute_user_embedding(
            user_id, user_features, user_history
        )
        # Query the mips module to get the top num_items items and their
        # embeddings. The embeddings aren't strictly necessary in the base
        # implementation.
        top_items, _, _ = self.mips_module(
            query_embedding=user_embedding, num_items=self.num_items
        )  # indices [B, num_items], mips_scores [B, NI], embeddings [B, NI, DI]  # noqa
        return top_items

    def debias_net_user_value(
        self,
        net_user_value: torch.Tensor,  # [B]
        position: torch.Tensor,  # [B]
        user_embedding: torch.Tensor,  # [B, DI]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns the processed net_user_value and any losses to be added
        to the loss function.
        The idea here is to model the user value as a function of purely
        user and context features. This way the user and item interaction
        can be tasked to only predict what is incremental over what could
        have been predicted using user and position (context).

        Args:
            net_user_value (torch.Tensor): The net user value tensor [B].
            position (torch.Tensor): The position tensor of shape [B].
            user_embedding: same as what is used in MIPS  # [B, DI]

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the
            processed net_user_value tensor and any losses to be added
            to the loss function.

        This is written as a function and not in train_forward to make
        it easier to implement in a derived class.
        """
        return net_user_value, 0

    def compute_training_loss(
        self,
        user_embedding: torch.Tensor,                      # [B, DI]
        item_embeddings: torch.Tensor,                     # [B, DI]
        position: torch.Tensor,                            # [B]
        labels: torch.Tensor,                              # [B, T]
        item_ids: Optional[torch.Tensor] = None,           # [B] for dup masking
        log_q_cand: Optional[torch.Tensor] = None,         # [B] negative-sampling logQ
        log_pi_beta: Optional[torch.Tensor] = None,        # [B] positive exposure log-propensity
        alpha: float = 0.0,
        q: float = 1.0,
        max_w: float = 20.0,
        snips: bool = True,
    ) -> torch.Tensor:
        scores = compute_similarity_logits(
            user_embedding,
            item_embeddings,
            use_l2_norm=self.use_l2_norm,
            temperature=self.temperature,
        )  # [B, B]

        # [B, T] * [T] -> [B]
        net_user_value = torch.sum(labels.float() * self.user_value_weights, dim=-1)

        # Optional reward-expectation debiasing (distinct from exposure IPS on pi_beta).
        net_user_value, additional_loss = self.debias_net_user_value(
            net_user_value=net_user_value,
            position=position,
            user_embedding=user_embedding,
        )
        net_user_value = torch.clamp(net_user_value, min=0.0)

        # If a batch has zero positive weight, return differentiable 0 rather than
        # dividing by a clamped epsilon that turns all negatives into weight 1.0.
        loss = ips_tsallis_retrieval_loss(
            logits=scores,
            log_pi_beta=log_pi_beta,
            alpha=alpha,
            q=q,
            max_w=max_w,
            snips=snips,
            log_q_cand=log_q_cand,
            item_ids=item_ids,
            sample_weights=net_user_value,
        )
        return loss + additional_loss

    def train_forward(
        self,
        user_id: torch.Tensor,                             # [B]
        user_features: torch.Tensor,                       # [B, IU]
        user_history: torch.Tensor,                        # [B, H]
        item_id: torch.Tensor,                             # [B]
        item_features: torch.Tensor,                       # [B, II]
        position: torch.Tensor,                            # [B]
        labels: torch.Tensor,                              # [B, T]
        mask_duplicates: bool = False,
        log_q_cand: Optional[torch.Tensor] = None,
        log_pi_beta: Optional[torch.Tensor] = None,
        alpha: float = 0.0,
        q: float = 1.0,
        max_w: float = 20.0,
        snips: bool = True,
    ) -> torch.Tensor:
        """
        This function computes the loss during training.

        Args:
            user_id (torch.Tensor): User IDs. Shape: [B].
            user_features (torch.Tensor): User features. Shape: [B, IU].
            user_history (torch.Tensor): User history. Shape: [B, H].
            item_id (torch.Tensor): Item IDs. Shape: [B].
            item_features (torch.Tensor): Item features. Shape: [B, II].
            position (torch.Tensor): Position. Shape: [B].
            labels (torch.Tensor): Labels. Shape: [B, T].

        Returns:
            float: The computed loss.

        Notes:
            - The loss is computed using softmax loss and weighted by the net_user_value.
            - Optionally, the net_user_value can be debiased by the part explained purely by position.
            - The loss is clamped to preserve positive net_user_value and normalized between 0 and 1.
        """
        # Compute the user embedding
        user_embedding = self.compute_user_embedding(
            user_id, user_features, user_history
        )  # [B, DI]
        # Compute item embeddings
        item_embeddings = self.compute_item_embeddings(
            item_id, item_features
        )  # [B, DI]

        loss = self.compute_training_loss(
            user_embedding=user_embedding,
            item_embeddings=item_embeddings,
            position=position,
            labels=labels,
            item_ids=item_id if mask_duplicates else None,
            log_q_cand=log_q_cand,
            log_pi_beta=log_pi_beta,
            alpha=alpha,
            q=q,
            max_w=max_w,
            snips=snips,
        )
        return loss  # ()
