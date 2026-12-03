"""Disentangled Multimodal Graph Encoder (Section IV-B, Eq. 3-36).

Implements all four disentangled graph encoders and their self-supervised contrastive losses:
  1. UserPOIGraphEncoder  (Eq. 3-8):   Review-weighted bipartite GCN -> E_bar_id
  2. POIPOIGraphEncoder   (Eq. 9-18):  Image & Text KNN GCN + Target-Cross Attention + L_MC
  3. GeoGraphEncoder      (Eq. 19-25): Distance-kernel spatial GNN + Target-Cross Attention + L_GC
  4. SeqGraphEncoder      (Eq. 26-36): Check-in sequence GGNN + Target-Cross Attention + L_SC
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from immpoi.models.graphs import GeoGraphData, POIPOIGraphData, UserPOIGraphData


def info_nce_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """In-batch InfoNCE contrastive loss (Eq. 18, 25, 36, 44) with L2 normalization."""
    if anchor.shape[0] <= 1:
        return anchor.new_tensor(0.0)
    a = F.normalize(anchor, dim=-1)
    p = F.normalize(positive, dim=-1)
    logits = torch.matmul(a, p.T) / temperature
    labels = torch.arange(a.shape[0], device=a.device)
    return F.cross_entropy(logits, labels)


class TargetCrossAttention(nn.Module):
    """Target-cross attention mechanism (Eq. 14-15, 22-23, 33-34).

    Computes w_i = alpha^T * sigmoid(Q * q_target + K * k_i) over valid check-in sequence items.
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.w_q = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.w_k = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.alpha = nn.Parameter(torch.empty(embedding_dim))
        nn.init.xavier_uniform_(self.alpha.unsqueeze(0))

    def forward(
        self,
        query: torch.Tensor,
        seq_embeds: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: Target POI query vector, shape (B, d).
            seq_embeds: Sequence POI representations, shape (B, L, d).
            valid_mask: Boolean tensor of shape (B, L), True for real check-ins.

        Returns:
            Aggregated target-aware representation of shape (B, d).
        """
        q_proj = self.w_q(query).unsqueeze(1)  # (B, 1, d)
        k_proj = self.w_k(seq_embeds)          # (B, L, d)
        hidden = torch.sigmoid(q_proj + k_proj)  # (B, L, d)
        scores = torch.matmul(hidden, self.alpha)  # (B, L)

        scores = scores.masked_fill(~valid_mask, -1e9)
        weights = F.softmax(scores, dim=-1)
        weights = weights * valid_mask.float()
        return torch.sum(weights.unsqueeze(-1) * seq_embeds, dim=1)


class UserPOIGraphEncoder(nn.Module):
    """Review-weighted User-POI bipartite GCN encoder (Section IV-B-1, Eq. 3-8)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        review_feat_dim: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_layers = num_layers

        # Eq. (4): p_{u, v} = sigmoid(W_3^T e^r_{u, v} + b_3)
        self.review_scorer = nn.Linear(review_feat_dim, 1)

    def forward(
        self,
        user_id_emb: torch.Tensor,
        poi_id_emb: torch.Tensor,
        graph: UserPOIGraphData,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Propagate behavior features on preference-weighted Laplacian L (Eq. 5-8)."""
        device = user_id_emb.device
        edge_u = graph.edge_u.to(device)
        edge_v = graph.edge_v.to(device)
        edge_rev = graph.edge_review.to(device)

        # Eq. (4): edge preference scores in (0, 1)
        edge_weights = torch.sigmoid(self.review_scorer(edge_rev)).squeeze(-1)  # (E,)

        # Eq. (7): symmetric normalized Laplacian weights w_e / sqrt(d_u * d_v)
        deg_u = torch.zeros(self.num_users, device=device, dtype=edge_weights.dtype)
        deg_v = torch.zeros(self.num_items, device=device, dtype=edge_weights.dtype)
        deg_u.index_add_(0, edge_u, edge_weights)
        deg_v.index_add_(0, edge_v, edge_weights)
        norm_w = edge_weights / torch.sqrt((deg_u[edge_u] * deg_v[edge_v]).clamp_min(1e-12))

        u_layers = [user_id_emb]
        v_layers = [poi_id_emb]
        curr_u, curr_v = user_id_emb, poi_id_emb

        # Eq. (6): E^{(l)}_id = E^{(l-1)}_id L
        for _ in range(self.num_layers):
            next_u = torch.zeros_like(curr_u)
            next_v = torch.zeros_like(curr_v)
            next_u.index_add_(0, edge_u, curr_v[edge_v] * norm_w.unsqueeze(-1))
            next_v.index_add_(0, edge_v, curr_u[edge_u] * norm_w.unsqueeze(-1))
            curr_u, curr_v = next_u, next_v
            u_layers.append(curr_u)
            v_layers.append(curr_v)

        # Eq. (8): E_bar_id = (1 / (n + 1)) * sum_{l=0}^n E^{(l)}_id
        u_bar = torch.stack(u_layers, dim=0).mean(dim=0)
        v_bar = torch.stack(v_layers, dim=0).mean(dim=0)
        return u_bar, v_bar


class POIPOIGraphEncoder(nn.Module):
    """Image & Text POI-POI GCN encoders with disentangled contrastive learning (Eq. 12-18)."""

    def __init__(
        self,
        num_users: int,
        embedding_dim: int = 64,
        num_layers: int = 1,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_layers = num_layers
        self.temperature = temperature

        self.attn_image = TargetCrossAttention(embedding_dim)
        self.attn_text = TargetCrossAttention(embedding_dim)

    def _propagate_modality(
        self,
        purified_v: torch.Tensor,
        poi_graph: POIPOIGraphData,
        user_poi_graph: UserPOIGraphData,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = purified_v.device
        norm_adj = poi_graph.norm_adj.to(device)

        # Eq. (12): E_bar^{(l)}_{v, m} = S_ddot_m E_bar^{(l-1)}_{v, m}
        h_v = purified_v
        for _ in range(self.num_layers):
            h_v = torch.sparse.mm(norm_adj, h_v)

        # Eq. (13): e_bar_{u, m} = sum_{v_i in N_u} (1 / sqrt(|N_u||N_{v_i}|)) * e_bar_{v_i, m}
        edge_u = user_poi_graph.edge_u.to(device)
        edge_v = user_poi_graph.edge_v.to(device)
        sym_norm = user_poi_graph.edge_sym_norm.to(device)

        h_u = torch.zeros((self.num_users, h_v.shape[1]), device=device, dtype=h_v.dtype)
        h_u.index_add_(0, edge_u, h_v[edge_v] * sym_norm.unsqueeze(-1))
        return h_u, h_v

    def propagate(
        self,
        purified_img: torch.Tensor,
        purified_txt: torch.Tensor,
        img_graph: POIPOIGraphData,
        txt_graph: POIPOIGraphData,
        user_poi_graph: UserPOIGraphData,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_img, v_img = self._propagate_modality(purified_img, img_graph, user_poi_graph)
        u_txt, v_txt = self._propagate_modality(purified_txt, txt_graph, user_poi_graph)
        return u_img, v_img, u_txt, v_txt

    @staticmethod
    def _readout_proxy(
        poi_feats: torch.Tensor,
        poi_graph: POIPOIGraphData,
        seq_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mean-pooling neighbor proxy READOUT({e_{v_j, m} | v_j in N_{s_u}}) (Eq. 16-17)."""
        device = poi_feats.device
        unweighted = poi_graph.unweighted_adj.to(device)
        degrees = poi_graph.degrees.to(device)

        # Sum of neighbor features for every POI in one sparse matmul
        nbr_sums = torch.sparse.mm(unweighted, poi_feats)  # (|V|, d)
        safe_ids = seq_ids.clamp_min(0)
        mask_f = valid_mask.float()

        seq_nbr_sum = (nbr_sums[safe_ids] * mask_f.unsqueeze(-1)).sum(dim=1)  # (B, d)
        total_deg = (degrees[safe_ids] * mask_f).sum(dim=1, keepdim=True).clamp_min(1.0)
        return seq_nbr_sum / total_deg

    def compute_disentangled_loss(
        self,
        v_img: torch.Tensor,
        v_txt: torch.Tensor,
        img_graph: POIPOIGraphData,
        txt_graph: POIPOIGraphData,
        seq_ids: torch.Tensor,
        query_poi_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute target-aware modality embeddings (e_{u,I}, e_{u,T}) and L_MC (Eq. 14-18)."""
        valid_mask = seq_ids >= 0
        safe_ids = seq_ids.clamp_min(0)

        # Eq. (14)-(15): target-cross attention for image & text modalities
        e_u_img = self.attn_image(v_img[query_poi_ids], v_img[safe_ids], valid_mask)
        e_u_txt = self.attn_text(v_txt[query_poi_ids], v_txt[safe_ids], valid_mask)

        # Eq. (16)-(17): graph-level proxies p_{u, I}, p_{u, T}
        p_u_img = self._readout_proxy(v_img, img_graph, seq_ids, valid_mask)
        p_u_txt = self._readout_proxy(v_txt, txt_graph, seq_ids, valid_mask)

        # Eq. (18): multimodal contrastive loss L_MC
        loss_mc = info_nce_loss(e_u_img, p_u_img, self.temperature) + info_nce_loss(
            e_u_txt, p_u_txt, self.temperature
        )
        return e_u_img, e_u_txt, loss_mc


class GeoGNNLayer(nn.Module):
    """Single distance-kernel geographical GNN layer (Eq. 19-21)."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.w4 = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.w5 = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.w6 = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, h: torch.Tensor, geo_graph: GeoGraphData) -> torch.Tensor:
        device = h.device
        src = geo_graph.src.to(device)
        dst = geo_graph.dst.to(device)
        sym_norm = geo_graph.sym_norm.to(device).unsqueeze(-1)
        z_d = geo_graph.dist_kernel.to(device).unsqueeze(-1)

        # Eq. (19): m_{j<-i} = (1 / sqrt(|N_i||N_j|)) * (W_4 h_i + z(d_ij) W_5 (h_i * h_j))
        h_i = h[src]
        h_j = h[dst]
        msg = sym_norm * (self.w4(h_i) + z_d * self.w5(h_i * h_j))

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)

        # Eq. (20)-(21): h_j^{(l)} = ReLU(W_6 h_j^{(l-1)} + sum m_{j<-i})
        return F.relu(self.w6(h) + agg)


class GeoGraphEncoder(nn.Module):
    """Geographical GNN encoder with disentangled contrastive learning (Section IV-B-3, Eq. 19-25)."""

    def __init__(
        self,
        embedding_dim: int = 64,
        num_layers: int = 2,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([GeoGNNLayer(embedding_dim) for _ in range(num_layers)])
        self.attn_geo = TargetCrossAttention(embedding_dim)
        self.temperature = temperature

    def propagate(self, poi_id_emb: torch.Tensor, geo_graph: GeoGraphData) -> torch.Tensor:
        """Compute L-layer geographical encodings H_g for all POIs."""
        h = poi_id_emb
        for layer in self.layers:
            h = layer(h, geo_graph)
        return h

    def compute_disentangled_loss(
        self,
        h_geo: torch.Tensor,
        poi_id_emb: torch.Tensor,
        geo_graph: GeoGraphData,
        seq_ids: torch.Tensor,
        query_poi_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute target-aware geo representation e_{u,g}, proxy p_{u,g}, and L_GC (Eq. 22-25)."""
        valid_mask = seq_ids >= 0
        safe_ids = seq_ids.clamp_min(0)

        # Eq. (22)-(23): target-cross attention over geo encodings
        e_u_g = self.attn_geo(h_geo[query_poi_ids], h_geo[safe_ids], valid_mask)

        # Eq. (24): p_{u, g} = READOUT({e_{v_j, id} | v_j in N_{s_u}})
        device = poi_id_emb.device
        unweighted = geo_graph.unweighted_adj.to(device)
        degrees = geo_graph.degrees.to(device)
        nbr_sums = torch.sparse.mm(unweighted, poi_id_emb)

        mask_f = valid_mask.float()
        seq_nbr_sum = (nbr_sums[safe_ids] * mask_f.unsqueeze(-1)).sum(dim=1)
        total_deg = (degrees[safe_ids] * mask_f).sum(dim=1, keepdim=True).clamp_min(1.0)
        p_u_g = seq_nbr_sum / total_deg

        # Eq. (25): geographical contrastive loss L_GC
        loss_gc = info_nce_loss(e_u_g, p_u_g, self.temperature)
        return e_u_g, loss_gc


class SeqGraphEncoder(nn.Module):
    """Batched Gated Graph Neural Network (GGNN) over user check-in sequences (Section IV-B-4, Eq. 26-36)."""

    def __init__(
        self,
        embedding_dim: int = 64,
        ggnn_steps: int = 2,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.ggnn_steps = ggnn_steps
        self.temperature = temperature

        # Eq. (27): a^{(t)} combines incoming & outgoing neighbors -> 2 * d
        self.w_in = nn.Linear(embedding_dim, embedding_dim)
        self.w_out = nn.Linear(embedding_dim, embedding_dim)

        # Eq. (28)-(31): GRU-style gating parameters W_z, U_z, W_r, U_r, W_h, U_h
        self.w_z = nn.Linear(2 * embedding_dim, embedding_dim)
        self.u_z = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.w_r = nn.Linear(2 * embedding_dim, embedding_dim)
        self.u_r = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.w_h = nn.Linear(2 * embedding_dim, embedding_dim)
        self.u_h = nn.Linear(embedding_dim, embedding_dim, bias=False)

        self.attn_seq = TargetCrossAttention(embedding_dim)

    @staticmethod
    def _build_sequence_adjacency(
        seq_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build batched normalized incoming & outgoing directed transition matrices (B, L, L)."""
        batch_size, seq_len = seq_ids.shape
        device = seq_ids.device

        adj_out = torch.zeros((batch_size, seq_len, seq_len), dtype=torch.float32, device=device)
        if seq_len > 1:
            edge_valid = (valid_mask[:, :-1] & valid_mask[:, 1:]).float()  # (B, L - 1)
            idx = torch.arange(seq_len - 1, device=device)
            adj_out[:, idx, idx + 1] = edge_valid

            # Connect repeated occurrences of the same POI within the user's check-in sequence
            same_poi = (seq_ids.unsqueeze(2) == seq_ids.unsqueeze(1)) & (
                valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
            )
            # Propagate transition connectivity across shared POI instances
            adj_out = torch.bmm(same_poi.float(), adj_out)

        adj_in = adj_out.transpose(1, 2)

        out_deg = adj_out.sum(dim=-1, keepdim=True).clamp_min(1.0)
        in_deg = adj_in.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adj_in / in_deg, adj_out / out_deg

    def encode_sequences(
        self,
        poi_id_emb: torch.Tensor,
        seq_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run T-step GGNN propagation over each user's directed check-in graph G_{s_u} (Eq. 26-32)."""
        valid_mask = seq_ids >= 0
        safe_ids = seq_ids.clamp_min(0)
        h = poi_id_emb[safe_ids] * valid_mask.unsqueeze(-1).float()  # (B, L, d)

        adj_in, adj_out = self._build_sequence_adjacency(seq_ids, valid_mask)

        for _ in range(self.ggnn_steps):
            a_in = torch.bmm(adj_in, self.w_in(h))
            a_out = torch.bmm(adj_out, self.w_out(h))
            a_t = torch.cat([a_in, a_out], dim=-1)  # (B, L, 2d)

            z_t = torch.sigmoid(self.w_z(a_t) + self.u_z(h))
            r_t = torch.sigmoid(self.w_r(a_t) + self.u_r(h))
            h_hat = torch.tanh(self.w_h(a_t) + self.u_h(r_t * h))
            h = ((1.0 - z_t) * h + z_t * h_hat) * valid_mask.unsqueeze(-1).float()

        return h, valid_mask

    def forward(
        self,
        poi_id_emb: torch.Tensor,
        seq_ids: torch.Tensor,
        query_poi_ids: torch.Tensor,
        compute_loss: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute target-aware sequential representation e_{u, s} and L_SC (Eq. 33-36)."""
        h_seq, valid_mask = self.encode_sequences(poi_id_emb, seq_ids)
        safe_ids = seq_ids.clamp_min(0)

        # Eq. (33)-(34): target-cross attention with query e_{v_t, id}
        e_u_s = self.attn_seq(poi_id_emb[query_poi_ids], h_seq, valid_mask)

        if not compute_loss:
            return e_u_s, e_u_s.new_tensor(0.0)

        # Eq. (35): p_{u, s} = (1 / |s_u|) * sum_{v_t in s_u} e_{v_t, id}
        mask_f = valid_mask.float()
        seq_id_emb = poi_id_emb[safe_ids]
        p_u_s = (seq_id_emb * mask_f.unsqueeze(-1)).sum(dim=1) / mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        # Eq. (36): sequential contrastive loss L_SC
        loss_sc = info_nce_loss(e_u_s, p_u_s, self.temperature)
        return e_u_s, loss_sc
