"""Basic Maximum Inner Product Search (MIPS) using PyTorch."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineMIPSModule(nn.Module):
    def __init__(
        self,
        corpus_size: int,
        embedding_dim: int,
        use_l2_norm: bool = False,
    ) -> None:
        super().__init__()
        self.corpus_size = corpus_size
        self.embedding_dim = embedding_dim
        self.use_l2_norm = use_l2_norm
        # Register as buffer so .to(device) moves the corpus properly.
        self.register_buffer("corpus", torch.randn(corpus_size, embedding_dim))

    @torch.no_grad()
    def update_corpus(self, embeddings: torch.Tensor) -> None:
        """Replace corpus buffer with learned item embeddings [corpus_size, embedding_dim]."""
        if embeddings.shape != (self.corpus_size, self.embedding_dim):
            raise ValueError(
                f"Expected embeddings shape {(self.corpus_size, self.embedding_dim)}, "
                f"got {tuple(embeddings.shape)}"
            )
        emb = embeddings.detach().to(device=self.corpus.device, dtype=self.corpus.dtype)
        if self.use_l2_norm:
            emb = F.normalize(emb, p=2, dim=-1)
        self.corpus.copy_(emb)

    def forward(
        self,
        query_embedding: torch.Tensor,  # [B, DI]
        num_items: int,                 # (NI)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (top_indices [B, NI], top_scores [B, NI], top_embeddings [B, NI, DI])."""
        if num_items <= 0 or num_items > self.corpus_size:
            raise ValueError(f"num_items must be in [1, {self.corpus_size}], got {num_items}")

        q = F.normalize(query_embedding, p=2, dim=-1) if self.use_l2_norm else query_embedding
        dots = torch.matmul(q, self.corpus.t())  # [B, C]
        mips_scores, indices = torch.topk(dots, k=num_items, dim=1)
        embeddings = self.corpus[indices]        # [B, NI, DI]
        return indices, mips_scores, embeddings
