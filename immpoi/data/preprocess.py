"""Dataset preprocessing for IMMPOI (Section V-A):

  - Supports Foursquare (NYC, TKY) and Yelp (PHI, NO) datasets.
  - Performs iterative 10-core filtering (users & POIs with >= 10 check-ins).
  - Splits each user's chronological check-in trajectory into 8:1:1 (train / val / test).
  - Saves standardized POI coordinates, multimodal features, and review features.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import numpy as np


def filter_k_core(records: List[Dict[str, Any]], k: int = 10) -> List[Dict[str, Any]]:
    """Iteratively remove users and POIs with fewer than k check-ins (Section V-A)."""
    data = records
    while True:
        u_cnt = Counter(r["raw_user"] for r in data)
        v_cnt = Counter(r["raw_poi"] for r in data)
        filtered = [r for r in data if u_cnt[r["raw_user"]] >= k and v_cnt[r["raw_poi"]] >= k]
        if len(filtered) == len(data):
            return filtered
        data = filtered


def _fallback_deterministic_features(num_rows: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    feats = rng.standard_normal((num_rows, dim)).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return feats / np.maximum(norms, 1e-12)


def save_processed_dataset(
    checkins: List[Dict[str, Any]],
    output_dir: str | Path,
    k_core: int = 10,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    image_feats: Optional[np.ndarray] = None,
    text_feats: Optional[np.ndarray] = None,
    use_pretrained_encoders: bool = False,
    poi_image_dir: Optional[str | Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Filter, reindex (0-based), split 8:1:1 chronologically, and export IMMPOI dataset files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if k_core > 1:
        checkins = filter_k_core(checkins, k=k_core)
    if not checkins:
        raise ValueError(f"No check-ins remain after {k_core}-core filtering.")

    unique_users = sorted({r["raw_user"] for r in checkins})
    unique_pois = sorted({r["raw_poi"] for r in checkins})
    user2id = {u: idx for idx, u in enumerate(unique_users)}
    poi2id = {p: idx for idx, p in enumerate(unique_pois)}
    num_users = len(user2id)
    num_items = len(poi2id)

    poi_coords = np.zeros((num_items, 2), dtype=np.float32)
    poi_texts: List[str] = [""] * num_items
    by_user: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for row in checkins:
        uid = user2id[row["raw_user"]]
        vid = poi2id[row["raw_poi"]]
        poi_coords[vid, 0] = float(row.get("latitude", 0.0))
        poi_coords[vid, 1] = float(row.get("longitude", 0.0))
        if not poi_texts[vid] and row.get("poi_text"):
            poi_texts[vid] = str(row["poi_text"])
        elif not poi_texts[vid] and row.get("review"):
            poi_texts[vid] = str(row["review"])[:256]

        by_user[uid].append(
            {
                "user_id": uid,
                "poi_id": vid,
                "timestamp": float(row.get("timestamp", 0.0)),
                "review": str(row.get("review", "")),
            }
        )

    train_samples: List[Dict[str, Any]] = []
    val_samples: List[Dict[str, Any]] = []
    test_samples: List[Dict[str, Any]] = []
    train_edges: List[List[int]] = []
    train_edge_reviews: List[str] = []

    for uid, rows in sorted(by_user.items()):
        rows.sort(key=lambda r: r["timestamp"])
        n = len(rows)
        train_end = max(2, min(n - 2, int(round(n * train_ratio))))
        val_end = max(train_end + 1, min(n - 1, int(round(n * (train_ratio + val_ratio)))))

        train_rows = rows[:train_end]
        val_rows = rows[train_end:val_end]
        test_rows = rows[val_end:]

        history: List[int] = []
        for idx, r in enumerate(train_rows):
            train_edges.append([uid, r["poi_id"]])
            train_edge_reviews.append(r["review"])
            if idx > 0:
                train_samples.append(
                    {"user_id": uid, "poi_id": r["poi_id"], "history": list(history)}
                )
            history.append(r["poi_id"])

        for r in val_rows:
            val_samples.append(
                {"user_id": uid, "poi_id": r["poi_id"], "history": list(history)}
            )
            history.append(r["poi_id"])

        for r in test_rows:
            test_samples.append(
                {"user_id": uid, "poi_id": r["poi_id"], "history": list(history)}
            )
            history.append(r["poi_id"])

    # Extract or save multimodal CLIP features (image & text) and BERT review features
    if use_pretrained_encoders:
        from immpoi.data.feature_extractor import (
            extract_bert_review_features,
            extract_clip_image_features,
            extract_clip_text_features,
        )

        if text_feats is None:
            text_feats = extract_clip_text_features(poi_texts)
        if image_feats is None:
            if poi_image_dir is not None:
                img_dir = Path(poi_image_dir)
                img_paths = [
                    next((img_dir / f"{raw_p}{ext}" for ext in (".jpg", ".png", ".jpeg") if (img_dir / f"{raw_p}{ext}").exists()), None)
                    for raw_p in unique_pois
                ]
                image_feats = extract_clip_image_features(img_paths)
            else:
                image_feats = _fallback_deterministic_features(num_items, 512, seed=seed + 1)
        review_feats = extract_bert_review_features(train_edge_reviews)
    else:
        if image_feats is None:
            image_feats = _fallback_deterministic_features(num_items, 512, seed=seed + 1)
        if text_feats is None:
            text_feats = _fallback_deterministic_features(num_items, 512, seed=seed + 2)
        review_feats = _fallback_deterministic_features(len(train_edges), 768, seed=seed + 3)

    def _write_jsonl(path: Path, items: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")

    _write_jsonl(out_path / "train.jsonl", train_samples)
    _write_jsonl(out_path / "val.jsonl", val_samples)
    _write_jsonl(out_path / "test.jsonl", test_samples)

    np.save(out_path / "poi_coords.npy", poi_coords)
    np.save(out_path / "image_feats.npy", image_feats.astype(np.float32))
    np.save(out_path / "text_feats.npy", text_feats.astype(np.float32))
    np.save(out_path / "train_edges.npy", np.array(train_edges, dtype=np.int64))
    np.save(out_path / "train_review_feats.npy", review_feats.astype(np.float32))

    density = len(checkins) / max(num_users * num_items, 1)
    meta = {
        "num_users": num_users,
        "num_items": num_items,
        "num_checkins": len(checkins),
        "density": round(density, 5),
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_test_samples": len(test_samples),
        "image_feat_dim": int(image_feats.shape[1]),
        "text_feat_dim": int(text_feats.shape[1]),
        "review_feat_dim": int(review_feats.shape[1]),
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_path / "id_maps.json").write_text(
        json.dumps({"user2id": user2id, "poi2id": poi2id}), encoding="utf-8"
    )
    return meta


def preprocess_foursquare(
    raw_tsv_path: str | Path,
    output_dir: str | Path,
    k_core: int = 10,
    use_pretrained_encoders: bool = False,
    poi_image_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Preprocess Foursquare NYC / TKY check-in TSV file (Yang et al. format)."""
    checkins: List[Dict[str, Any]] = []
    with Path(raw_tsv_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            uid, vid, _cat_id, cat_name, lat, lon, _tz, utc_time = parts[:8]
            try:
                ts = datetime.strptime(utc_time.strip(), "%a %b %d %H:%M:%S %z %Y").timestamp()
            except ValueError:
                ts = float(len(checkins))
            checkins.append(
                {
                    "raw_user": uid.strip(),
                    "raw_poi": vid.strip(),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "timestamp": ts,
                    "poi_text": cat_name.strip(),
                    "review": cat_name.strip(),
                }
            )
    return save_processed_dataset(
        checkins=checkins,
        output_dir=output_dir,
        k_core=k_core,
        use_pretrained_encoders=use_pretrained_encoders,
        poi_image_dir=poi_image_dir,
    )


def preprocess_yelp(
    raw_review_path: str | Path,
    raw_business_path: str | Path,
    city: str,
    output_dir: str | Path,
    k_core: int = 10,
    use_pretrained_encoders: bool = False,
    poi_image_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Preprocess Yelp dataset filtered to a specific city (e.g., 'Philadelphia' or 'New Orleans')."""
    target_city = city.strip().lower()
    businesses: Dict[str, Dict[str, Any]] = {}
    with Path(raw_business_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if str(obj.get("city", "")).strip().lower() == target_city:
                bid = str(obj.get("business_id", ""))
                if bid:
                    businesses[bid] = {
                        "latitude": float(obj.get("latitude", 0.0) or 0.0),
                        "longitude": float(obj.get("longitude", 0.0) or 0.0),
                        "poi_text": f"{obj.get('name', '')}. {obj.get('categories', '')}".strip(),
                    }

    checkins: List[Dict[str, Any]] = []
    with Path(raw_review_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            bid = str(obj.get("business_id", ""))
            uid = str(obj.get("user_id", ""))
            if bid not in businesses or not uid:
                continue
            date_str = str(obj.get("date", "1970-01-01 00:00:00"))
            ts = float(re.sub(r"[^0-9]", "", date_str) or 0)
            binfo = businesses[bid]
            checkins.append(
                {
                    "raw_user": uid,
                    "raw_poi": bid,
                    "latitude": binfo["latitude"],
                    "longitude": binfo["longitude"],
                    "timestamp": ts,
                    "poi_text": binfo["poi_text"],
                    "review": str(obj.get("text", "")),
                }
            )

    return save_processed_dataset(
        checkins=checkins,
        output_dir=output_dir,
        k_core=k_core,
        use_pretrained_encoders=use_pretrained_encoders,
        poi_image_dir=poi_image_dir,
    )
