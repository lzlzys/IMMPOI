"""Generate a lightweight synthetic multimodal POI dataset for immediate end-to-end execution."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immpoi.data.preprocess import save_processed_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multimodal POI demo dataset.")
    parser.add_argument("--output_dir", type=str, default="data/demo")
    parser.add_argument("--num_users", type=int, default=120)
    parser.add_argument("--num_items", type=int, default=150)
    parser.add_argument("--min_seq_len", type=int, default=12)
    parser.add_argument("--max_seq_len", type=int, default=22)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    # Create 6 spatial & semantic neighborhoods around NYC coordinates (~3 km span)
    num_clusters = 6
    cluster_centers = [
        (40.720 + 0.012 * (c // 3), -73.995 + 0.015 * (c % 3)) for c in range(num_clusters)
    ]
    cluster_img_proto = np_rng.standard_normal((num_clusters, 512)).astype(np.float32)
    cluster_txt_proto = np_rng.standard_normal((num_clusters, 512)).astype(np.float32)

    poi_cluster = [i % num_clusters for i in range(args.num_items)]
    poi_coords = np.zeros((args.num_items, 2), dtype=np.float32)
    image_feats = np.zeros((args.num_items, 512), dtype=np.float32)
    text_feats = np.zeros((args.num_items, 512), dtype=np.float32)

    for i in range(args.num_items):
        c = poi_cluster[i]
        lat0, lon0 = cluster_centers[c]
        poi_coords[i, 0] = lat0 + float(np_rng.normal(0.0, 0.003))
        poi_coords[i, 1] = lon0 + float(np_rng.normal(0.0, 0.003))
        # Signal + modality noise to reflect real-world multimodal noise
        image_feats[i] = cluster_img_proto[c] + 0.35 * np_rng.standard_normal(512).astype(np.float32)
        text_feats[i] = cluster_txt_proto[c] + 0.35 * np_rng.standard_normal(512).astype(np.float32)

    checkins = []
    for u in range(args.num_users):
        pref_c = u % num_clusters
        seq_len = rng.randint(args.min_seq_len, args.max_seq_len)
        ts = 1_700_000_000 + u * 50_000
        cluster_pois = [i for i in range(args.num_items) if poi_cluster[i] == pref_c]

        for step in range(seq_len):
            vid = rng.choice(cluster_pois) if rng.random() < 0.75 else rng.randrange(args.num_items)
            checkins.append(
                {
                    "raw_user": f"u_{u:04d}",
                    "raw_poi": f"p_{vid:04d}",
                    "latitude": float(poi_coords[vid, 0]),
                    "longitude": float(poi_coords[vid, 1]),
                    "timestamp": float(ts + step * 3600),
                    "poi_text": f"neighborhood_{poi_cluster[vid]} venue",
                    "review": f"enjoyed visiting neighborhood_{poi_cluster[vid]} venue",
                }
            )

    meta = save_processed_dataset(
        checkins=checkins,
        output_dir=args.output_dir,
        k_core=1,
        image_feats=image_feats,
        text_feats=text_feats,
        use_pretrained_encoders=False,
        seed=args.seed,
    )
    print(
        f"Generated IMMPOI demo dataset at '{args.output_dir}': "
        f"#Users={meta['num_users']}, #POIs={meta['num_items']}, "
        f"#Check-ins={meta['num_checkins']}, Density={meta['density']}."
    )


if __name__ == "__main__":
    main()
