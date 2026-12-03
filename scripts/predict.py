"""Next-POI Top-K inference script for a trained IMMPOI checkpoint.

Example:
  python scripts/predict.py \
      --checkpoint checkpoints/demo/immpoi_best.pt \
      --data_dir data/demo \
      --num_examples 5 \
      --top_k 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immpoi.config import IMMPOIConfig
from immpoi.data.dataset import load_dataset_bundle, right_pad_sequence
from immpoi.models.graphs import build_geo_graph, build_poi_knn_graph, build_user_poi_graph
from immpoi.models.immpoi_model import IMMPOIModel
from immpoi.utils.seed import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Top-K next POIs using a trained IMMPOI model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--num_examples", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = IMMPOIConfig(**ckpt["config"])

    bundle = load_dataset_bundle(args.data_dir)
    user_poi_graph = build_user_poi_graph(
        num_users=bundle.num_users,
        num_items=bundle.num_items,
        interactions=[tuple(e) for e in bundle.train_edges.tolist()],
        edge_reviews=bundle.train_review_feats,
    )
    img_poi_graph = build_poi_knn_graph(bundle.image_feats, top_k=config.knn_k)
    txt_poi_graph = build_poi_knn_graph(bundle.text_feats, top_k=config.knn_k)
    geo_graph = build_geo_graph(bundle.poi_coords, threshold_km=config.geo_threshold_km)

    model = IMMPOIModel(
        config=config,
        raw_image_feats=bundle.image_feats,
        raw_text_feats=bundle.text_feats,
        user_poi_graph=user_poi_graph,
        img_poi_graph=img_poi_graph,
        txt_poi_graph=txt_poi_graph,
        geo_graph=geo_graph,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    samples = bundle.test_records[: args.num_examples]
    user_ids = torch.tensor([int(r["user_id"]) for r in samples], dtype=torch.long, device=device)
    seq_ids = torch.tensor(
        [right_pad_sequence(list(r["history"]), config.max_seq_len, pad_id=-1) for r in samples],
        dtype=torch.long,
        device=device,
    )

    scores = model.predict_all_pois(user_ids, seq_ids)
    topk_pois = torch.topk(scores, k=min(args.top_k, scores.shape[-1]), dim=-1).indices.cpu().tolist()

    for idx, (rec, preds) in enumerate(zip(samples, topk_pois), start=1):
        print(f"--- Example {idx} ---")
        print(f"User ID:             {rec['user_id']}")
        print(f"Recent Check-ins:    {rec['history'][-10:]}")
        print(f"Ground-Truth POI:    {rec['poi_id']}")
        print(f"Top-{args.top_k} Predicted POIs: {preds}\n")


if __name__ == "__main__":
    main()
