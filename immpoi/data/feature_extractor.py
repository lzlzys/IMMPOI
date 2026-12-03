"""Pre-trained CLIP (ViT-B/32) and BERT feature extractors for IMMPOI (Sections IV-A, IV-B-1 & V-C)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch


@torch.no_grad()
def extract_clip_text_features(
    texts: List[str],
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 64,
    device: str = "auto",
) -> np.ndarray:
    """Encode POI textual descriptions/reviews into 512-d CLIP text embeddings."""
    from transformers import CLIPModel, CLIPProcessor

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(dev)
    model.eval()

    chunks: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch_texts = [t if t else "point of interest" for t in texts[i : i + batch_size]]
        inputs = processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True).to(dev)
        feats = model.get_text_features(**inputs)
        chunks.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def extract_clip_image_features(
    image_paths: List[Optional[str | Path]],
    model_name: str = "openai/clip-vit-base-patch32",
    batch_size: int = 32,
    device: str = "auto",
) -> np.ndarray:
    """Encode POI images into 512-d CLIP visual embeddings (zero-filled if an image is missing)."""
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(dev)
    model.eval()

    feat_dim = model.config.projection_dim
    out = np.zeros((len(image_paths), feat_dim), dtype=np.float32)

    valid_indices: List[int] = []
    valid_imgs: List[Image.Image] = []

    def _flush() -> None:
        if not valid_imgs:
            return
        inputs = processor(images=valid_imgs, return_tensors="pt").to(dev)
        feats = model.get_image_features(**inputs).cpu().numpy().astype(np.float32)
        for idx, vec in zip(valid_indices, feats):
            out[idx] = vec
        valid_indices.clear()
        valid_imgs.clear()

    for idx, p in enumerate(image_paths):
        if p is not None and Path(p).exists():
            try:
                valid_imgs.append(Image.open(p).convert("RGB"))
                valid_indices.append(idx)
            except Exception:
                continue
        if len(valid_imgs) >= batch_size:
            _flush()
    _flush()
    return out


@torch.no_grad()
def extract_bert_review_features(
    reviews: List[str],
    model_name: str = "bert-base-uncased",
    batch_size: int = 64,
    max_length: int = 128,
    device: str = "auto",
) -> np.ndarray:
    """Extract mean-pooled BERT review representations for User-POI graph weighting (Eq. 3)."""
    from transformers import AutoModel, AutoTokenizer

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev)
    model.eval()

    chunks: List[np.ndarray] = []
    for i in range(0, len(reviews), batch_size):
        batch_texts = [r if r else "visited location" for r in reviews[i : i + batch_size]]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(dev)
        hidden = model(**enc).last_hidden_state  # (B, T, 768)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        chunks.append(pooled.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)
