# IMMPOI: An Interest-Aware Multimodal Adaptive Fusion Framework for POI Recommendations

[![IEEE TMM 2026](https://img.shields.io/badge/IEEE%20TMM-2026-blue.svg)](https://doi.org/10.1109/TMM.2026.3651120)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

English | [简体中文](README_zh.md)

Official PyTorch implementation of the IEEE Transactions on Multimedia 2026 paper:

> **IMMPOI: An Interest-Aware Multimodal Adaptive Fusion Framework for POI Recommendations**  
> Zunlong Liu, Yang Xu\*, Lei Zhu, Jingwei Ma, and Jingjing Li  
> *IEEE Transactions on Multimedia (TMM)*, Vol. 28, pp. 3256–3269, 2026.  
> DOI: [10.1109/TMM.2026.3651120](https://doi.org/10.1109/TMM.2026.3651120)

---

## Overview

**IMMPOI** addresses two fundamental challenges in multimodal Next POI recommendation—**multimodal noise contamination** and **differential modality impact on user decisions**—through three collaborative modules:

1. **Interest-Oriented Purifier (`immpoi/models/purifier.py`)**: Projects pre-extracted CLIP visual and textual features into a unified latent space and filters out modality-specific noise unrelated to user preferences under the guidance of POI interaction ID embeddings.
2. **Disentangled Multimodal Graph Encoder (`immpoi/models/graph_encoder.py`)**: Constructs four specialized graphs and learns disentangled fine-grained factors via target-cross attention and self-supervised graph-proxy contrastive learning:
   - **User-POI Graph**: Review-preference-weighted bipartite GCN (using BERT review embeddings) for preference-aware behavior representations $\bar{E}_{id}$.
   - **POI-POI Graphs (Image & Text)**: Top-$K$ cosine-similarity sparse GCNs with multimodal contrastive loss $\mathcal{L}_{MC}$.
   - **Geographical Graph ($\Delta d = 1\text{ km}$)**: Distance-kernel ($z(d_{ij}) = e^{-d_{ij}^2}$) spatial GNN with geographical contrastive loss $\mathcal{L}_{GC}$.
   - **Sequential Graph**: Check-in trajectory Gated Graph Neural Network (GGNN) with sequential contrastive loss $\mathcal{L}_{SC}$.
3. **Interest-Aware Multimodal Fuser (`immpoi/models/fuser.py`)**: Separates modality-shared features $E_s$ from modality-specific residuals $\bar{E}_n$, adaptively fuses content (image/text) and context (sequential/geographical) features using interest preference gates $f_n$, and aligns multimodal representations with behavior features via self-supervised loss $\mathcal{L}_{BC}$.

```text
CLIP Image/Text Features ──> Interest-Oriented Purifier ──> Purified E_bar_{v, I}, E_bar_{v, T}
                                                                    │
BERT Review Features ──────> User-POI Weighted GCN ──> E_bar_id ────┼──> Interest-Aware Multimodal Fuser
POI Coordinates (≤ 1 km) ──> Distance-Kernel Geo-GNN ─> H_g, L_GC ──┤      ├── Modality-Shared E_s (Attention)
Check-in Trajectories ─────> Directed Seq-GGNN ──────> e_{u,s},L_SC ┤      ├── Modality-Specific E_bar_n ⊙ f_n
POI-POI Top-K KNN Graphs ──> Image/Text GCN ─────────> E_bar_m,L_MC ┘      └── L_BC + BPR Ranking Prediction
```

**Joint Optimization Objective (Eq. 47)**:
$$\mathcal{L} = \mathcal{L}_{BPR} + \lambda \mathcal{L}_{BC} + \gamma \mathcal{L}_{MC} + (1 - \gamma)(\mathcal{L}_{GC} + \mathcal{L}_{SC})$$

---

## Repository Structure

```text
IMMPOI/
├── configs/
│   ├── nyc.yaml                 # Optimal config for Foursquare-NYC (λ=0.3, γ=0.3)
│   ├── tky.yaml                 # Optimal config for Foursquare-TKY (λ=0.3, γ=0.3)
│   ├── phi.yaml                 # Optimal config for Yelp-PHI (λ=0.3, γ=0.4)
│   ├── no.yaml                  # Optimal config for Yelp-NO (λ=0.3, γ=0.4)
│   └── demo.yaml                # Lightweight quick-start config
├── immpoi/
│   ├── config.py                # Dataclass config & YAML/CLI parser
│   ├── data/
│   │   ├── feature_extractor.py # CLIP (ViT-B/32) visual/textual & BERT review extractors
│   │   ├── preprocess.py        # 10-core filtering & 8:1:1 chronological split for Foursquare/Yelp
│   │   └── dataset.py           # PyTorch train/eval datasets & bundle loader
│   ├── models/
│   │   ├── purifier.py          # Interest-Oriented Purifier (Eq. 1-2)
│   │   ├── graphs.py            # User-POI, Top-K POI-POI, and 1 km Haversine Geo graph builders
│   │   ├── graph_encoder.py     # User-POI GCN, POI-POI GCN, Geo-GNN, Seq-GGNN & CL losses
│   │   ├── fuser.py             # Interest-Aware Multimodal Adaptive Fuser & L_BC (Eq. 37-45)
│   │   └── immpoi_model.py      # Full IMMPOI model (Algorithm 1 & Eq. 46-47)
│   ├── trainer.py               # Training loop (early stopping on Val HR@20) & all-ranking eval
│   └── utils/
│       ├── metrics.py           # All-ranking HR@K & NDCG@K (K = 5, 10, 20)
│       ├── seed.py              # Reproducibility & device selection
│       └── logger.py            # Structured logger
├── scripts/
│   ├── generate_demo_data.py    # Synthetic multimodal POI dataset generator
│   ├── preprocess_data.py       # Foursquare & Yelp preprocessing CLI
│   ├── train.py                 # End-to-end training & all-ranking test evaluation CLI
│   └── predict.py               # Top-K next-POI inference CLI
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── README.md
└── README_zh.md
```

---

## Installation

```bash
git clone https://github.com/lzlzys/IMMPOI.git
cd IMMPOI

conda create -n immpoi python=3.10 -y
conda activate immpoi
pip install -r requirements.txt
```

---

## Quick Start (Synthetic Demo)

Verify the complete pipeline end-to-end in minutes without downloading external datasets:

```bash
# 1. Generate synthetic multimodal POI check-in data in data/demo/
python scripts/generate_demo_data.py --output_dir data/demo

# 2. Train IMMPOI and evaluate HR@5/10/20 & NDCG@5/10/20 on test set
python scripts/train.py --config configs/demo.yaml

# 3. Predict Top-5 next POIs from the trained checkpoint
python scripts/predict.py \
    --checkpoint checkpoints/demo/immpoi_best.pt \
    --data_dir data/demo \
    --num_examples 5 \
    --top_k 5
```

---

## Running on Real-World Datasets

### 1. Datasets (Table II)

Download the raw datasets from:
- **Foursquare (NYC, TKY)**: [Foursquare Check-in Dataset](https://sites.google.com/site/yangdingqi/home/foursquare-dataset)
- **Yelp (PHI, NO)**: [Yelp Open Dataset](https://www.yelp.com/dataset)

| Dataset | #Users | #Items | #Check-ins | Density | Optimal $(\lambda, \gamma)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Foursquare-NYC** | 1,080 | 4,637 | 115,134 | 0.01016 | $(0.3, 0.3)$ |
| **Foursquare-TKY** | 2,291 | 7,219 | 387,304 | 0.00286 | $(0.3, 0.3)$ |
| **Yelp-PHI** | 3,315 | 2,816 | 44,821 | 0.01574 | $(0.3, 0.4)$ |
| **Yelp-NO** | 1,011 | 6,563 | 147,152 | 0.00676 | $(0.3, 0.4)$ |

### 2. Preprocess Data (10-Core Filtering, CLIP/BERT Extraction, 8:1:1 Split)

```bash
# Foursquare-NYC
python scripts/preprocess_data.py \
    --platform foursquare \
    --checkin_path raw_data/dataset_TSMC2014_NYC.txt \
    --poi_image_dir raw_data/nyc_images \
    --output_dir data/nyc \
    --k_core 10 \
    --use_pretrained_encoders

# Yelp-PHI (Philadelphia)
python scripts/preprocess_data.py \
    --platform yelp \
    --review_path raw_data/yelp_academic_dataset_review.json \
    --business_path raw_data/yelp_academic_dataset_business.json \
    --city "Philadelphia" \
    --poi_image_dir raw_data/phi_images \
    --output_dir data/phi \
    --k_core 10 \
    --use_pretrained_encoders
```

### 3. Train & Evaluate

```bash
# Foursquare-NYC (d=64, batch=2048, lr=0.001, λ=0.3, γ=0.3, τ=0.2, Δd=1km)
python scripts/train.py --config configs/nyc.yaml

# Foursquare-TKY
python scripts/train.py --config configs/tky.yaml

# Yelp-PHI (λ=0.3, γ=0.4)
python scripts/train.py --config configs/phi.yaml

# Yelp-NO (λ=0.3, γ=0.4)
python scripts/train.py --config configs/no.yaml
```

---

## Paper Results Summary (Table III)

| Dataset | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yelp-PHI** | **0.0410** | **0.0616** | **0.0953** | **0.0269** | **0.0336** | **0.0421** |
| **Yelp-NO** | **0.0369** | **0.0665** | **0.1159** | **0.0282** | **0.0352** | **0.0432** |
| **Foursquare-NYC** | **0.5580** | **0.6721** | **0.7992** | **0.2821** | **0.3904** | **0.4587** |
| **Foursquare-TKY** | **0.3317** | **0.4121** | **0.5091** | **0.1341** | **0.2359** | **0.3009** |

---

## Citation

If you find this repository helpful for your research, please cite our IEEE TMM 2026 paper:

```bibtex
@article{liu2026immpoi,
  author    = {Zunlong Liu and Yang Xu and Lei Zhu and Jingwei Ma and Jingjing Li},
  title     = {IMMPOI: An Interest-Aware Multimodal Adaptive Fusion Framework for POI Recommendations},
  journal   = {IEEE Transactions on Multimedia},
  volume    = {28},
  pages     = {3256--3269},
  year      = {2026},
  publisher = {IEEE},
  doi       = {10.1109/TMM.2026.3651120}
}
```

## License

This project is released under the [MIT License](LICENSE).
