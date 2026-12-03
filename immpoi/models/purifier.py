"""Interest-Oriented Purifier (Section IV-A, Eq. 1-2).

Projects pre-extracted CLIP visual/textual features into the unified latent space and
filters out modality-specific noise unrelated to user preferences using POI ID embeddings.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class InterestOrientedPurifier(nn.Module):
    """Denoises raw modality-specific POI features guided by POI ID interaction embeddings."""

    def __init__(
        self,
        image_feat_dim: int,
        text_feat_dim: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        # Eq. (1): E_hat_{v, m} = W_{1, m} E_{v, m} + b_{1, m}
        self.proj_image = nn.Linear(image_feat_dim, embedding_dim)
        self.proj_text = nn.Linear(text_feat_dim, embedding_dim)

        # Eq. (2): E_bar_{v, m} = E_{v, id} * sigmoid(W_{2, m} E_hat_{v, m} + b_{2, m})
        self.gate_image = nn.Linear(embedding_dim, embedding_dim)
        self.gate_text = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self,
        poi_id_emb: torch.Tensor,
        raw_image_feats: torch.Tensor,
        raw_text_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            poi_id_emb: POI ID embeddings E_{v, id}, shape (|V|, d).
            raw_image_feats: Pre-extracted CLIP image features E_{v, I}, shape (|V|, d_I).
            raw_text_feats: Pre-extracted CLIP text features E_{v, T}, shape (|V|, d_T).

        Returns:
            Tuple (purified_image, purified_text), each of shape (|V|, d).
        """
        h_img = self.proj_image(raw_image_feats)
        h_txt = self.proj_text(raw_text_feats)

        purified_img = poi_id_emb * torch.sigmoid(self.gate_image(h_img))
        purified_txt = poi_id_emb * torch.sigmoid(self.gate_text(h_txt))
        return purified_img, purified_txt
