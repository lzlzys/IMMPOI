"""Interest-Aware Multimodal Fuser (Section IV-C, Eq. 37-45).

Adaptively integrates multimodal content features (Image, Text) with contextual features
(Sequential, Geographical) by separating modality-shared features E_s from modality-specific
features E_bar_n, weighting each modality according to user preference gates f_n, and
aligning fused multimodal features with behavior features via self-supervised loss L_BC.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from immpoi.models.graph_encoder import info_nce_loss


class InterestAwareMultimodalFuser(nn.Module):
    """Adaptive multimodal content + context fuser with self-supervised alignment L_BC."""

    def __init__(
        self,
        embedding_dim: int = 64,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.temperature = temperature

        # Eq. (37): modality preference gates f_n = sigmoid(W_{7, n} E_bar_id + b_{4, n})
        self.pref_gate_image = nn.Linear(embedding_dim, embedding_dim)
        self.pref_gate_text = nn.Linear(embedding_dim, embedding_dim)

        # Eq. (38): e_{u, n} = MLP(CONCAT(e_bar_{u, m}, e_{u, s}))
        self.user_mlp_image = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.user_mlp_text = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim),
        )

        # Eq. (39): e_{v, n} = MLP(CONCAT(e_bar_{v, m}, e_{v, g}))
        self.poi_mlp_image = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.poi_mlp_text = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(embedding_dim, embedding_dim),
        )

        # Eq. (40): alpha_n = softmax(q_1^T tanh(W_8 E_n + b_5))
        self.shared_proj = nn.Linear(embedding_dim, embedding_dim)
        self.q_shared = nn.Parameter(torch.empty(embedding_dim))
        nn.init.xavier_uniform_(self.q_shared.unsqueeze(0))

    def _adaptive_fuse(
        self,
        e_img: torch.Tensor,
        e_txt: torch.Tensor,
        e_id: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Eq. (37) & Eq. (40)-(43) to compute final multimodal features E_mul."""
        # Eq. (37): preference gates conditioned on behavior representation E_bar_id
        f_img = torch.sigmoid(self.pref_gate_image(e_id))
        f_txt = torch.sigmoid(self.pref_gate_text(e_id))

        # Eq. (40)-(41): attention-weighted modality-shared representation E_s
        stacked = torch.stack([e_img, e_txt], dim=1)  # (N, 2, d)
        attn_logits = torch.matmul(torch.tanh(self.shared_proj(stacked)), self.q_shared)  # (N, 2)
        attn_weights = F.softmax(attn_logits, dim=1)  # (N, 2)
        e_shared = (attn_weights.unsqueeze(-1) * stacked).sum(dim=1)  # (N, d)

        # Eq. (42): modality-specific residuals E_bar_n = E_n - E_s
        spec_img = e_img - e_shared
        spec_txt = e_txt - e_shared

        # Eq. (43): E_mul = E_s + (1 / |M|) * sum_n (E_bar_n * f_n)
        e_mul = e_shared + 0.5 * (spec_img * f_img + spec_txt * f_txt)
        return e_mul

    def fuse_users(
        self,
        u_img: torch.Tensor,
        u_txt: torch.Tensor,
        u_seq: torch.Tensor,
        u_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse user multimodal & sequential features (Eq. 38, 40-43, 45).

        Returns:
            (e_u_final, e_u_mul), each of shape (B, d).
        """
        e_u_img = self.user_mlp_image(torch.cat([u_img, u_seq], dim=-1))
        e_u_txt = self.user_mlp_text(torch.cat([u_txt, u_seq], dim=-1))
        e_u_mul = self._adaptive_fuse(e_u_img, e_u_txt, u_id)
        # Eq. (45): e_u = e_bar_{u, id} + e_{u, mul}
        return u_id + e_u_mul, e_u_mul

    def fuse_pois(
        self,
        v_img: torch.Tensor,
        v_txt: torch.Tensor,
        v_geo: torch.Tensor,
        v_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse POI multimodal & geographical features (Eq. 39, 40-43, 45).

        Returns:
            (e_v_final, e_v_mul), each of shape (N, d).
        """
        e_v_img = self.poi_mlp_image(torch.cat([v_img, v_geo], dim=-1))
        e_v_txt = self.poi_mlp_text(torch.cat([v_txt, v_geo], dim=-1))
        e_v_mul = self._adaptive_fuse(e_v_img, e_v_txt, v_id)
        # Eq. (45): e_v = e_bar_{v, id} + e_{v, mul}
        return v_id + e_v_mul, e_v_mul

    def compute_behavior_cl_loss(
        self,
        u_mul: torch.Tensor,
        u_id: torch.Tensor,
        v_mul: torch.Tensor,
        v_id: torch.Tensor,
    ) -> torch.Tensor:
        """Multimodal Behavior Contrastive Loss L_BC (Eq. 44)."""
        loss_u = info_nce_loss(u_mul, u_id, self.temperature)
        loss_v = info_nce_loss(v_mul, v_id, self.temperature)
        return loss_u + loss_v
