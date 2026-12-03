"""Full IMMPOI Model integrating Purifier, 4-Graph Disentangled Encoder, and Adaptive Fuser.

Follows Algorithm 1 and the joint optimization objective Eq. (47):
    L = L_BPR + lambda * L_BC + gamma * L_MC + (1 - gamma) * (L_GC + L_SC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from immpoi.config import IMMPOIConfig
from immpoi.models.fuser import InterestAwareMultimodalFuser
from immpoi.models.graph_encoder import (
    GeoGraphEncoder,
    POIPOIGraphEncoder,
    SeqGraphEncoder,
    UserPOIGraphEncoder,
)
from immpoi.models.graphs import GeoGraphData, POIPOIGraphData, UserPOIGraphData
from immpoi.models.purifier import InterestOrientedPurifier


@dataclass
class GraphState:
    """Cached full-graph embeddings computed once per forward pass / evaluation epoch."""

    u_id: torch.Tensor       # (|U|, d) preference-aware user behavior features E_bar_{u, id}
    v_id: torch.Tensor       # (|V|, d) preference-aware POI behavior features E_bar_{v, id}
    u_img: torch.Tensor      # (|U|, d) enhanced user image features E_bar_{u, I}
    v_img: torch.Tensor      # (|V|, d) enhanced POI image features E_bar_{v, I}
    u_txt: torch.Tensor      # (|U|, d) enhanced user text features E_bar_{u, T}
    v_txt: torch.Tensor      # (|V|, d) enhanced POI text features E_bar_{v, T}
    h_geo: torch.Tensor      # (|V|, d) geographical POI encodings H_g
    v_final: torch.Tensor    # (|V|, d) final fused POI embeddings e_v
    v_mul: torch.Tensor      # (|V|, d) multimodal fused POI embeddings e_{v, mul}


class IMMPOIModel(nn.Module):
    """Interest-Aware Multimodal Adaptive Fusion Framework for Next POI Recommendation."""

    def __init__(
        self,
        config: IMMPOIConfig,
        raw_image_feats: np.ndarray,
        raw_text_feats: np.ndarray,
        user_poi_graph: UserPOIGraphData,
        img_poi_graph: POIPOIGraphData,
        txt_poi_graph: POIPOIGraphData,
        geo_graph: GeoGraphData,
    ) -> None:
        super().__init__()
        self.config = config
        self.user_poi_graph = user_poi_graph
        self.img_poi_graph = img_poi_graph
        self.txt_poi_graph = txt_poi_graph
        self.geo_graph = geo_graph

        # Register pre-extracted multimodal CLIP features as non-trainable buffers
        self.register_buffer("raw_image_feats", torch.from_numpy(raw_image_feats.astype(np.float32)))
        self.register_buffer("raw_text_feats", torch.from_numpy(raw_text_feats.astype(np.float32)))

        # Learnable ID embeddings E_{u, id} and E_{v, id}
        self.user_embedding = nn.Embedding(config.num_users, config.embedding_dim)
        self.poi_embedding = nn.Embedding(config.num_items, config.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.poi_embedding.weight)

        # Module 1: Interest-Oriented Purifier (Section IV-A)
        self.purifier = InterestOrientedPurifier(
            image_feat_dim=config.image_feat_dim,
            text_feat_dim=config.text_feat_dim,
            embedding_dim=config.embedding_dim,
        )

        # Module 2: Disentangled Multimodal Graph Encoder (Section IV-B)
        self.user_poi_encoder = UserPOIGraphEncoder(
            num_users=config.num_users,
            num_items=config.num_items,
            review_feat_dim=config.review_feat_dim,
            num_layers=config.user_poi_layers,
        )
        self.poi_poi_encoder = POIPOIGraphEncoder(
            num_users=config.num_users,
            embedding_dim=config.embedding_dim,
            num_layers=config.poi_poi_layers,
            temperature=config.temperature,
        )
        self.geo_encoder = GeoGraphEncoder(
            embedding_dim=config.embedding_dim,
            num_layers=config.geo_layers,
            temperature=config.temperature,
        )
        self.seq_encoder = SeqGraphEncoder(
            embedding_dim=config.embedding_dim,
            ggnn_steps=config.ggnn_steps,
            temperature=config.temperature,
        )

        # Module 3: Interest-Aware Multimodal Fuser (Section IV-C)
        self.fuser = InterestAwareMultimodalFuser(
            embedding_dim=config.embedding_dim,
            temperature=config.temperature,
        )

    def forward_graphs(self) -> GraphState:
        """Execute Purifier + User-POI GCN + POI-POI GCN + Geo GNN + POI Adaptive Fusion."""
        u_emb = self.user_embedding.weight
        v_emb = self.poi_embedding.weight

        # Step 1 (Algorithm 1, lines 4-5): Multimodal feature purification
        purified_img, purified_txt = self.purifier(v_emb, self.raw_image_feats, self.raw_text_feats)

        # Step 2 (Algorithm 1, line 6): Graph propagation across User-POI, POI-POI, and Geo graphs
        u_id, v_id = self.user_poi_encoder(u_emb, v_emb, self.user_poi_graph)
        u_img, v_img, u_txt, v_txt = self.poi_poi_encoder.propagate(
            purified_img,
            purified_txt,
            self.img_poi_graph,
            self.txt_poi_graph,
            self.user_poi_graph,
        )
        h_geo = self.geo_encoder.propagate(v_emb, self.geo_graph)

        # Step 3 (Eq. 39-43, 45): Fuse POI multimodal + geographical features
        v_final, v_mul = self.fuser.fuse_pois(v_img, v_txt, h_geo, v_id)

        return GraphState(
            u_id=u_id,
            v_id=v_id,
            u_img=u_img,
            v_img=v_img,
            u_txt=u_txt,
            v_txt=v_txt,
            h_geo=h_geo,
            v_final=v_final,
            v_mul=v_mul,
        )

    @staticmethod
    def _last_valid_poi(seq_ids: torch.Tensor) -> torch.Tensor:
        """Extract the latest valid check-in POI per sequence for leakage-free inference queries."""
        valid = seq_ids >= 0
        lengths = valid.sum(dim=1).clamp_min(1)
        last_idx = lengths - 1
        safe_ids = seq_ids.clamp_min(0)
        return safe_ids.gather(1, last_idx.unsqueeze(1)).squeeze(1)

    def compute_loss(
        self,
        user_ids: torch.Tensor,
        pos_poi_ids: torch.Tensor,
        neg_poi_ids: torch.Tensor,
        seq_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute Algorithm 1 & Eq. (47) joint multi-task loss on a training mini-batch."""
        g = self.forward_graphs()
        v_emb = self.poi_embedding.weight

        # Disentangled representations & contrastive losses (Eq. 14-36)
        _, _, loss_mc = self.poi_poi_encoder.compute_disentangled_loss(
            v_img=g.v_img,
            v_txt=g.v_txt,
            img_graph=self.img_poi_graph,
            txt_graph=self.txt_poi_graph,
            seq_ids=seq_ids,
            query_poi_ids=pos_poi_ids,
        )
        _, loss_gc = self.geo_encoder.compute_disentangled_loss(
            h_geo=g.h_geo,
            poi_id_emb=v_emb,
            geo_graph=self.geo_graph,
            seq_ids=seq_ids,
            query_poi_ids=pos_poi_ids,
        )
        e_u_seq, loss_sc = self.seq_encoder(
            poi_id_emb=v_emb,
            seq_ids=seq_ids,
            query_poi_ids=pos_poi_ids,
            compute_loss=True,
        )

        # User adaptive multimodal fusion (Eq. 38, 40-43, 45)
        e_u_final, e_u_mul = self.fuser.fuse_users(
            u_img=g.u_img[user_ids],
            u_txt=g.u_txt[user_ids],
            u_seq=e_u_seq,
            u_id=g.u_id[user_ids],
        )

        # Multimodal behavior contrastive loss L_BC (Eq. 44)
        loss_bc = self.fuser.compute_behavior_cl_loss(
            u_mul=e_u_mul,
            u_id=g.u_id[user_ids],
            v_mul=g.v_mul[pos_poi_ids],
            v_id=g.v_id[pos_poi_ids],
        )

        # BPR ranking loss L_BPR (Eq. 46-47)
        pos_scores = (e_u_final * g.v_final[pos_poi_ids]).sum(dim=-1)
        neg_scores = (e_u_final * g.v_final[neg_poi_ids]).sum(dim=-1)
        loss_bpr = -F.logsigmoid(pos_scores - neg_scores).mean()

        # Eq. (47): L = L_BPR + lambda * L_BC + gamma * L_MC + (1 - gamma) * (L_GC + L_SC)
        lam = self.config.lambda_weight
        gam = self.config.gamma_weight
        total_loss = loss_bpr + lam * loss_bc + gam * loss_mc + (1.0 - gam) * (loss_gc + loss_sc)

        return {
            "loss": total_loss,
            "loss_bpr": loss_bpr.detach(),
            "loss_bc": loss_bc.detach(),
            "loss_mc": loss_mc.detach(),
            "loss_gc": loss_gc.detach(),
            "loss_sc": loss_sc.detach(),
        }

    @torch.no_grad()
    def predict_all_pois(
        self,
        user_ids: torch.Tensor,
        seq_ids: torch.Tensor,
        graph_state: Optional[GraphState] = None,
    ) -> torch.Tensor:
        """All-ranking next-POI prediction scores (B, |V|) without ground-truth leakage."""
        g = graph_state if graph_state is not None else self.forward_graphs()
        query_ids = self._last_valid_poi(seq_ids)

        e_u_seq, _ = self.seq_encoder(
            poi_id_emb=self.poi_embedding.weight,
            seq_ids=seq_ids,
            query_poi_ids=query_ids,
            compute_loss=False,
        )
        e_u_final, _ = self.fuser.fuse_users(
            u_img=g.u_img[user_ids],
            u_txt=g.u_txt[user_ids],
            u_seq=e_u_seq,
            u_id=g.u_id[user_ids],
        )
        # Eq. (46): f_predict(u, v) = e_u^T e_v for all v in V
        return torch.matmul(e_u_final, g.v_final.T)
