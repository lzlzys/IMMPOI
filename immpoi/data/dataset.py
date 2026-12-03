"""PyTorch Dataset classes and bundle loader for IMMPOI."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Set

import numpy as np
import torch
from torch.utils.data import Dataset


def right_pad_sequence(seq: List[int], max_len: int, pad_id: int = -1) -> List[int]:
    """Keep the most recent `max_len` POIs and right-pad with `pad_id` (-1)."""
    truncated = seq[-max_len:]
    return truncated + [pad_id] * (max_len - len(truncated))


class IMMPOITrainDataset(Dataset):
    """Training dataset yielding (user_id, pos_poi_id, neg_poi_id, seq_ids)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        user_seen_pois: Dict[int, Set[int]],
        num_items: int,
        max_seq_len: int = 50,
    ) -> None:
        self.records = records
        self.user_seen_pois = user_seen_pois
        self.num_items = num_items
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.records)

    def _sample_neg(self, seen: Set[int]) -> int:
        if len(seen) >= self.num_items:
            return random.randrange(self.num_items)
        while True:
            cand = random.randrange(self.num_items)
            if cand not in seen:
                return cand

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        uid = int(rec["user_id"])
        pos_poi = int(rec["poi_id"])
        neg_poi = self._sample_neg(self.user_seen_pois.get(uid, set()))
        seq = right_pad_sequence(list(rec["history"]), self.max_seq_len, pad_id=-1)
        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "pos_poi_id": torch.tensor(pos_poi, dtype=torch.long),
            "neg_poi_id": torch.tensor(neg_poi, dtype=torch.long),
            "seq_ids": torch.tensor(seq, dtype=torch.long),
        }


class IMMPOIEvalDataset(Dataset):
    """Validation / test dataset yielding (user_id, target_poi_id, seq_ids)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        max_seq_len: int = 50,
    ) -> None:
        self.records = records
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        seq = right_pad_sequence(list(rec["history"]), self.max_seq_len, pad_id=-1)
        return {
            "user_id": torch.tensor(int(rec["user_id"]), dtype=torch.long),
            "target_poi_id": torch.tensor(int(rec["poi_id"]), dtype=torch.long),
            "seq_ids": torch.tensor(seq, dtype=torch.long),
        }


@dataclass
class IMMPOIDatasetBundle:
    """Loaded IMMPOI dataset artifacts: splits, coordinates, CLIP & BERT features."""

    num_users: int
    num_items: int
    image_feat_dim: int
    text_feat_dim: int
    review_feat_dim: int
    poi_coords: np.ndarray
    image_feats: np.ndarray
    text_feats: np.ndarray
    train_edges: np.ndarray
    train_review_feats: np.ndarray
    user_seen_pois: Dict[int, Set[int]]
    train_records: List[Dict[str, Any]]
    val_records: List[Dict[str, Any]]
    test_records: List[Dict[str, Any]]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset_bundle(data_dir: str | Path) -> IMMPOIDatasetBundle:
    root = Path(data_dir)
    if not (root / "meta.json").exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at '{root}'. "
            "Run scripts/preprocess_data.py or scripts/generate_demo_data.py first."
        )

    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    poi_coords = np.load(root / "poi_coords.npy")
    image_feats = np.load(root / "image_feats.npy")
    text_feats = np.load(root / "text_feats.npy")
    train_edges = np.load(root / "train_edges.npy")
    train_review_feats = np.load(root / "train_review_feats.npy")

    user_seen_pois: Dict[int, Set[int]] = {}
    for u, v in train_edges.tolist():
        user_seen_pois.setdefault(int(u), set()).add(int(v))

    return IMMPOIDatasetBundle(
        num_users=int(meta["num_users"]),
        num_items=int(meta["num_items"]),
        image_feat_dim=int(meta["image_feat_dim"]),
        text_feat_dim=int(meta["text_feat_dim"]),
        review_feat_dim=int(meta["review_feat_dim"]),
        poi_coords=poi_coords,
        image_feats=image_feats,
        text_feats=text_feats,
        train_edges=train_edges,
        train_review_feats=train_review_feats,
        user_seen_pois=user_seen_pois,
        train_records=_read_jsonl(root / "train.jsonl"),
        val_records=_read_jsonl(root / "val.jsonl"),
        test_records=_read_jsonl(root / "test.jsonl"),
    )
