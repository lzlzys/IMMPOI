"""Graph construction utilities for IMMPOI's four graphs (Section IV-B):

  1. User-POI Graph G_u: preference-weighted undirected bipartite graph (Eq. 3-7)
  2. POI-POI Graphs S_I, S_T: cosine-similarity top-K KNN sparse graphs (Eq. 9-11)
  3. Geo Graph G_g: undirected distance-thresholded (<= 1 km) spatial graph with kernel z(d_ij) = exp(-d_ij^2)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


@dataclass
class UserPOIGraphData:
    """Edge lists and normalization coefficients for the User-POI bipartite graph."""

    edge_u: torch.Tensor          # (E,) user indices
    edge_v: torch.Tensor          # (E,) POI indices
    edge_review: torch.Tensor     # (E, d_r) averaged BERT review embeddings per (u, v) edge
    edge_sym_norm: torch.Tensor   # (E,) 1 / sqrt(|N_u| * |N_v|) for Eq. (13)


@dataclass
class POIPOIGraphData:
    """Sparse KNN similarity graph and unweighted adjacency for proxy readout (Eq. 10-11, 16-17)."""

    norm_adj: torch.Tensor        # Sparse COO (|V|, |V|) normalized S_ddot_m = D^{-1/2} S_dot D^{-1/2}
    unweighted_adj: torch.Tensor  # Sparse COO (|V|, |V|) binary neighbor adjacency for READOUT
    degrees: torch.Tensor         # (|V|,) neighbor counts |N_{v_i}|


@dataclass
class GeoGraphData:
    """Sparse geographical graph edges within Delta_d = 1 km (Eq. 19-24)."""

    src: torch.Tensor             # (E_g,) source POI indices
    dst: torch.Tensor             # (E_g,) target POI indices
    sym_norm: torch.Tensor        # (E_g,) 1 / sqrt(|N_{v_i}| * |N_{v_j}|)
    dist_kernel: torch.Tensor     # (E_g,) z(d_ij) = exp(-d_ij^2)
    unweighted_adj: torch.Tensor  # Sparse COO (|V|, |V|) for geo proxy READOUT (Eq. 24)
    degrees: torch.Tensor         # (|V|,) geo neighbor counts |N_{v_t}|


def build_user_poi_graph(
    num_users: int,
    num_items: int,
    interactions: Sequence[Tuple[int, int]],
    edge_reviews: np.ndarray,
) -> UserPOIGraphData:
    """Deduplicate (u, v) interactions, average multiple review features (Eq. 3), and compute degrees."""
    edge_map: Dict[Tuple[int, int], List[int]] = {}
    for idx, (u, v) in enumerate(interactions):
        edge_map.setdefault((int(u), int(v)), []).append(idx)

    edges = sorted(edge_map.keys())
    num_edges = len(edges)
    review_dim = edge_reviews.shape[1]

    edge_u = np.array([e[0] for e in edges], dtype=np.int64)
    edge_v = np.array([e[1] for e in edges], dtype=np.int64)
    avg_reviews = np.zeros((num_edges, review_dim), dtype=np.float32)

    for i, e in enumerate(edges):
        avg_reviews[i] = edge_reviews[edge_map[e]].mean(axis=0)

    deg_u = np.bincount(edge_u, minlength=num_users).astype(np.float32)
    deg_v = np.bincount(edge_v, minlength=num_items).astype(np.float32)
    sym_norm = 1.0 / np.sqrt(np.maximum(deg_u[edge_u] * deg_v[edge_v], 1.0))

    return UserPOIGraphData(
        edge_u=torch.from_numpy(edge_u),
        edge_v=torch.from_numpy(edge_v),
        edge_review=torch.from_numpy(avg_reviews),
        edge_sym_norm=torch.from_numpy(sym_norm.astype(np.float32)),
    )


def build_poi_knn_graph(
    raw_feats: np.ndarray,
    top_k: int = 10,
) -> POIPOIGraphData:
    """Construct top-K cosine similarity POI-POI graph (Eq. 9-11)."""
    num_items = raw_feats.shape[0]
    k = min(max(top_k, 1), max(num_items - 1, 1))

    feats = torch.from_numpy(raw_feats.astype(np.float32))
    normed = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    # Eq. (9): cosine similarity matrix S_m
    sim = torch.matmul(normed, normed.T)
    sim.fill_diagonal_(-1.0)  # Exclude self-loops from top-K selection

    # Eq. (10): top-K neighbor sparsification (retain positive similarities)
    top_vals, top_idx = torch.topk(sim, k=k, dim=-1)
    top_vals = top_vals.clamp_min(1e-6)

    row_idx = torch.arange(num_items, dtype=torch.long).unsqueeze(1).expand_as(top_idx).reshape(-1)
    col_idx = top_idx.reshape(-1)
    vals = top_vals.reshape(-1)

    # Symmetrize sparse adjacency for undirected message passing
    indices = torch.stack([row_idx, col_idx], dim=0)
    adj = torch.sparse_coo_tensor(indices, vals, size=(num_items, num_items)).coalesce()
    adj_t = torch.sparse_coo_tensor(
        torch.stack([col_idx, row_idx], dim=0), vals, size=(num_items, num_items)
    ).coalesce()
    sym_adj = (0.5 * (adj + adj_t)).coalesce()

    s_row, s_col = sym_adj.indices()
    s_val = sym_adj.values()

    # Eq. (11): D_m^{-1/2} S_dot_m D_m^{-1/2}
    deg = torch.zeros(num_items, dtype=torch.float32)
    deg.index_add_(0, s_row, s_val)
    deg_inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)
    norm_vals = s_val * deg_inv_sqrt[s_row] * deg_inv_sqrt[s_col]
    norm_adj = torch.sparse_coo_tensor(
        sym_adj.indices(), norm_vals, size=(num_items, num_items)
    ).coalesce()

    # Binary adjacency & neighbor counts for Eq. (16)-(17) READOUT
    ones = torch.ones_like(s_val)
    unweighted_adj = torch.sparse_coo_tensor(
        sym_adj.indices(), ones, size=(num_items, num_items)
    ).coalesce()
    counts = torch.zeros(num_items, dtype=torch.float32)
    counts.index_add_(0, s_row, ones)

    return POIPOIGraphData(
        norm_adj=norm_adj,
        unweighted_adj=unweighted_adj,
        degrees=counts,
    )


def build_geo_graph(
    poi_coords: np.ndarray,
    threshold_km: float = 1.0,
) -> GeoGraphData:
    """Construct undirected geographical graph for POI pairs within Delta_d = 1 km (Eq. 19)."""
    num_items = poi_coords.shape[0]
    lat_rad = np.radians(poi_coords[:, 0].astype(np.float64))
    lon_rad = np.radians(poi_coords[:, 1].astype(np.float64))

    # Vectorized Haversine distance computation in chunks to keep peak memory small
    earth_radius_km = 6371.0088
    src_chunks: List[np.ndarray] = []
    dst_chunks: List[np.ndarray] = []
    dist_chunks: List[np.ndarray] = []

    chunk_size = 512
    for start in range(0, num_items, chunk_size):
        end = min(start + chunk_size, num_items)
        dlat = lat_rad[start:end, None] - lat_rad[None, :]
        dlon = lon_rad[start:end, None] - lon_rad[None, :]
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lat_rad[start:end, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2.0) ** 2
        )
        dist = 2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

        # Keep pairs within distance threshold excluding self-loops
        r_local, c_idx = np.where((dist <= threshold_km) & (dist >= 0.0))
        r_idx = r_local + start
        keep = r_idx != c_idx
        if np.any(keep):
            src_chunks.append(r_idx[keep].astype(np.int64))
            dst_chunks.append(c_idx[keep].astype(np.int64))
            dist_chunks.append(dist[r_local[keep], c_idx[keep]].astype(np.float32))

    if src_chunks:
        src_np = np.concatenate(src_chunks)
        dst_np = np.concatenate(dst_chunks)
        dist_np = np.concatenate(dist_chunks)
    else:
        # Fallback self-edges if coordinates are completely isolated
        src_np = np.arange(num_items, dtype=np.int64)
        dst_np = np.arange(num_items, dtype=np.int64)
        dist_np = np.zeros(num_items, dtype=np.float32)

    deg_np = np.bincount(src_np, minlength=num_items).astype(np.float32)
    sym_norm_np = 1.0 / np.sqrt(np.maximum(deg_np[src_np] * deg_np[dst_np], 1.0))
    # Eq. (19): z(d_ij) = exp(-d_ij^2)
    kernel_np = np.exp(-(dist_np ** 2)).astype(np.float32)

    src = torch.from_numpy(src_np)
    dst = torch.from_numpy(dst_np)
    ones = torch.ones(src.shape[0], dtype=torch.float32)
    unweighted_adj = torch.sparse_coo_tensor(
        torch.stack([src, dst], dim=0), ones, size=(num_items, num_items)
    ).coalesce()

    return GeoGraphData(
        src=src,
        dst=dst,
        sym_norm=torch.from_numpy(sym_norm_np.astype(np.float32)),
        dist_kernel=torch.from_numpy(kernel_np),
        unweighted_adj=unweighted_adj,
        degrees=torch.from_numpy(deg_np),
    )
