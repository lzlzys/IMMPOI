"""Training and evaluation entry point for IMMPOI.

Examples:
  python scripts/train.py --config configs/demo.yaml
  python scripts/train.py --config configs/nyc.yaml
  python scripts/train.py --config configs/phi.yaml --eval_only --checkpoint checkpoints/phi/immpoi_best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immpoi.config import add_cli_args, load_config
from immpoi.data.dataset import IMMPOIEvalDataset, IMMPOITrainDataset, load_dataset_bundle
from immpoi.models.graphs import build_geo_graph, build_poi_knn_graph, build_user_poi_graph
from immpoi.models.immpoi_model import IMMPOIModel
from immpoi.trainer import IMMPOITrainer
from immpoi.utils.logger import get_logger
from immpoi.utils.seed import resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate IMMPOI.")
    add_cli_args(parser)
    parser.add_argument("--eval_only", action="store_true", help="Skip training and evaluate an existing checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for --eval_only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        k: v for k, v in vars(args).items() if k not in ("config", "eval_only", "checkpoint")
    }
    config = load_config(args.config, overrides=overrides)

    set_seed(config.seed)
    device = resolve_device(config.device)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("immpoi", log_file=out_dir / "train.log")

    bundle = load_dataset_bundle(config.data_dir)
    config.num_users = bundle.num_users
    config.num_items = bundle.num_items
    config.image_feat_dim = bundle.image_feat_dim
    config.text_feat_dim = bundle.text_feat_dim
    config.review_feat_dim = bundle.review_feat_dim
    config.save(out_dir / "config_resolved.json")

    logger.info(
        "Loaded dataset '%s': #Users=%d, #POIs=%d, Train=%d, Val=%d, Test=%d | "
        "ImgDim=%d, TxtDim=%d, RevDim=%d | Device=%s",
        config.dataset_name,
        bundle.num_users,
        bundle.num_items,
        len(bundle.train_records),
        len(bundle.val_records),
        len(bundle.test_records),
        bundle.image_feat_dim,
        bundle.text_feat_dim,
        bundle.review_feat_dim,
        device,
    )

    logger.info("Constructing User-POI, Image/Text POI-POI (K=%d), and Geo (Delta_d=%.2f km) graphs...",
                config.knn_k, config.geo_threshold_km)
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
    )
    trainer = IMMPOITrainer(model=model, config=config, device=device, logger=logger)

    best_ckpt = Path(args.checkpoint) if args.checkpoint else out_dir / "immpoi_best.pt"

    if not args.eval_only:
        train_ds = IMMPOITrainDataset(
            records=bundle.train_records,
            user_seen_pois=bundle.user_seen_pois,
            num_items=bundle.num_items,
            max_seq_len=config.max_seq_len,
        )
        val_ds = IMMPOIEvalDataset(bundle.val_records, max_seq_len=config.max_seq_len)

        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=config.eval_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )
        best_ckpt = trainer.fit(train_loader, val_loader)

    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        logger.info("Loaded best checkpoint from %s for test evaluation.", best_ckpt)

    test_ds = IMMPOIEvalDataset(bundle.test_records, max_seq_len=config.max_seq_len)
    test_loader = DataLoader(
        test_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    test_metrics = trainer.evaluate(test_loader, save_path=out_dir / "test_metrics.json")
    logger.info("=== Test Results (All-Ranking Protocol) ===")
    logger.info(
        "HR@5=%.4f | HR@10=%.4f | HR@20=%.4f | NDCG@5=%.4f | NDCG@10=%.4f | NDCG@20=%.4f",
        test_metrics["HR@5"],
        test_metrics["HR@10"],
        test_metrics["HR@20"],
        test_metrics["NDCG@5"],
        test_metrics["NDCG@10"],
        test_metrics["NDCG@20"],
    )


if __name__ == "__main__":
    main()
