"""Preprocess Foursquare (NYC / TKY) or Yelp (PHI / NO) raw datasets for IMMPOI.

Examples:
  python scripts/preprocess_data.py \
      --platform foursquare \
      --checkin_path raw_data/dataset_TSMC2014_NYC.txt \
      --output_dir data/nyc \
      --k_core 10 \
      --use_pretrained_encoders

  python scripts/preprocess_data.py \
      --platform yelp \
      --review_path raw_data/yelp_academic_dataset_review.json \
      --business_path raw_data/yelp_academic_dataset_business.json \
      --city "Philadelphia" \
      --output_dir data/phi \
      --k_core 10 \
      --use_pretrained_encoders
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from immpoi.data.preprocess import preprocess_foursquare, preprocess_yelp


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Foursquare or Yelp check-in datasets for IMMPOI.")
    parser.add_argument("--platform", type=str, required=True, choices=("foursquare", "yelp"))
    parser.add_argument("--checkin_path", type=str, default=None, help="Foursquare TSV check-in file.")
    parser.add_argument("--review_path", type=str, default=None, help="Yelp review JSON file.")
    parser.add_argument("--business_path", type=str, default=None, help="Yelp business JSON file.")
    parser.add_argument("--city", type=str, default=None, help="Target Yelp city (e.g., 'Philadelphia' or 'New Orleans').")
    parser.add_argument("--poi_image_dir", type=str, default=None, help="Optional folder of POI images named <raw_poi>.jpg/.png.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--k_core", type=int, default=10, help="Minimum check-ins per user and POI (paper uses 10).")
    parser.add_argument(
        "--use_pretrained_encoders",
        action="store_true",
        help="Extract CLIP ViT-B/32 visual/textual features and BERT review features via Hugging Face.",
    )
    args = parser.parse_args()

    if args.platform == "foursquare":
        if not args.checkin_path:
            raise ValueError("--checkin_path is required for --platform foursquare.")
        meta = preprocess_foursquare(
            raw_tsv_path=args.checkin_path,
            output_dir=args.output_dir,
            k_core=args.k_core,
            use_pretrained_encoders=args.use_pretrained_encoders,
            poi_image_dir=args.poi_image_dir,
        )
    else:
        if not args.review_path or not args.business_path or not args.city:
            raise ValueError("--review_path, --business_path, and --city are required for --platform yelp.")
        meta = preprocess_yelp(
            raw_review_path=args.review_path,
            raw_business_path=args.business_path,
            city=args.city,
            output_dir=args.output_dir,
            k_core=args.k_core,
            use_pretrained_encoders=args.use_pretrained_encoders,
            poi_image_dir=args.poi_image_dir,
        )

    print(
        f"Processed {args.platform} dataset -> {args.output_dir}\n"
        f"  #Users={meta['num_users']}, #POIs={meta['num_items']}, "
        f"#Check-ins={meta['num_checkins']}, Density={meta['density']}\n"
        f"  Train={meta['num_train_samples']}, Val={meta['num_val_samples']}, Test={meta['num_test_samples']}"
    )


if __name__ == "__main__":
    main()
