"""Configuration dataclass and YAML/CLI loader for IMMPOI."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass
class IMMPOIConfig:
    """Hyper-parameters and paths for IMMPOI training and evaluation (Section V-C)."""

    # Dataset & I/O
    dataset_name: str = "nyc"
    data_dir: str = "data/nyc"
    output_dir: str = "checkpoints/nyc"

    # Architecture & Graph Construction (Section IV & V-C)
    embedding_dim: int = 64
    user_poi_layers: int = 2
    poi_poi_layers: int = 1
    geo_layers: int = 2
    ggnn_steps: int = 2
    knn_k: int = 10                 # Top-K sparsification for POI-POI graphs (Eq. 10)
    geo_threshold_km: float = 1.0   # Distance threshold Delta_d = 1 km (Section V-C)
    max_seq_len: int = 50           # Max recent check-in sequence window

    # Optimization (Section V-C)
    epochs: int = 1000
    batch_size: int = 2048
    eval_batch_size: int = 256
    lr: float = 0.001
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 5.0
    patience: int = 20              # Early stopping patience monitored on Val HR@20

    # Self-supervised & Multi-task Loss Weights (Eq. 47 & Section V-H)
    lambda_weight: float = 0.3      # Weight for multimodal behavior CL loss L_BC
    gamma_weight: float = 0.3       # 0.3 for NYC/TKY; 0.4 for PHI/NO
    temperature: float = 0.2        # Contrastive temperature tau

    # Runtime & Reproducibility
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"

    # Populated dynamically from dataset metadata
    num_users: int = 0
    num_items: int = 0
    image_feat_dim: int = 512
    text_feat_dim: int = 512
    review_feat_dim: int = 768

    def validate(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if not (0.0 <= self.gamma_weight <= 1.0):
            raise ValueError("gamma_weight must be in [0, 1].")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if self.geo_threshold_km <= 0.0:
            raise ValueError("geo_threshold_km must be positive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml") and yaml is not None:
                yaml.safe_dump(self.to_dict(), f, sort_keys=False)
            else:
                json.dump(self.to_dict(), f, indent=2)


def _load_yaml_or_json(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    if yaml is not None:
        return yaml.safe_load(text) or {}

    result: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        if value.lower() in ("true", "false"):
            result[key] = value.lower() == "true"
        elif value.lower() in ("null", "none"):
            result[key] = None
        else:
            try:
                result[key] = int(value)
            except ValueError:
                try:
                    result[key] = float(value)
                except ValueError:
                    result[key] = value.strip("\"'")
    return result


def load_config(
    config_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> IMMPOIConfig:
    valid_names = {f.name for f in fields(IMMPOIConfig)}
    merged: Dict[str, Any] = {}

    if config_path is not None:
        for k, v in _load_yaml_or_json(Path(config_path)).items():
            if k in valid_names:
                merged[k] = v

    if overrides:
        for k, v in overrides.items():
            if v is not None and k in valid_names:
                merged[k] = v

    cfg = IMMPOIConfig(**merged)
    cfg.validate()
    return cfg


def add_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file.")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--embedding_dim", type=int, default=None)
    parser.add_argument("--user_poi_layers", type=int, default=None)
    parser.add_argument("--poi_poi_layers", type=int, default=None)
    parser.add_argument("--geo_layers", type=int, default=None)
    parser.add_argument("--ggnn_steps", type=int, default=None)
    parser.add_argument("--knn_k", type=int, default=None)
    parser.add_argument("--geo_threshold_km", type=float, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--lambda_weight", type=float, default=None)
    parser.add_argument("--gamma_weight", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser
