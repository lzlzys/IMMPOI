"""Training and all-ranking evaluation engine for IMMPOI (Algorithm 1 & Section V-C)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from immpoi.config import IMMPOIConfig
from immpoi.models.immpoi_model import IMMPOIModel
from immpoi.utils.metrics import compute_ranking_metrics


class IMMPOITrainer:
    """Trains IMMPOI with Adam, early stopping on Val HR@20, and evaluates under all-ranking."""

    def __init__(
        self,
        model: IMMPOIModel,
        config: IMMPOIConfig,
        device: torch.device,
        logger: logging.Logger,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.logger = logger
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Path:
        """Train IMMPOI with early stopping monitored on Validation HR@20 (Section V-C)."""
        best_hr20 = -1.0
        no_improve = 0
        best_ckpt = self.output_dir / "immpoi_best.pt"

        self.logger.info(
            "Starting IMMPOI training for up to %d epochs "
            "(d=%d, batch=%d, lr=%.4f, lambda=%.2f, gamma=%.2f, tau=%.2f, patience=%d).",
            self.config.epochs,
            self.config.embedding_dim,
            self.config.batch_size,
            self.config.lr,
            self.config.lambda_weight,
            self.config.gamma_weight,
            self.config.temperature,
            self.config.patience,
        )

        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            sums = {"loss": 0.0, "bpr": 0.0, "bc": 0.0, "mc": 0.0, "gc": 0.0, "sc": 0.0}
            steps = 0

            pbar = tqdm(train_loader, desc=f"[IMMPOI] Epoch {epoch}", leave=False)
            for batch in pbar:
                user_ids = batch["user_id"].to(self.device)
                pos_ids = batch["pos_poi_id"].to(self.device)
                neg_ids = batch["neg_poi_id"].to(self.device)
                seq_ids = batch["seq_ids"].to(self.device)

                self.optimizer.zero_grad()
                out = self.model.compute_loss(
                    user_ids=user_ids,
                    pos_poi_ids=pos_ids,
                    neg_poi_ids=neg_ids,
                    seq_ids=seq_ids,
                )
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                sums["loss"] += float(out["loss"].item())
                sums["bpr"] += float(out["loss_bpr"].item())
                sums["bc"] += float(out["loss_bc"].item())
                sums["mc"] += float(out["loss_mc"].item())
                sums["gc"] += float(out["loss_gc"].item())
                sums["sc"] += float(out["loss_sc"].item())
                steps += 1
                pbar.set_postfix(loss=f"{sums['loss'] / steps:.4f}")

            val_metrics = self.evaluate(val_loader)
            monitor = val_metrics["HR@20"]  # Section V-C: early stopping based on Val HR@20

            self.logger.info(
                "[Epoch %04d] loss=%.4f (BPR=%.4f BC=%.4f MC=%.4f GC=%.4f SC=%.4f) | "
                "Val HR@5=%.4f HR@10=%.4f HR@20=%.4f NDCG@5=%.4f NDCG@10=%.4f NDCG@20=%.4f",
                epoch,
                sums["loss"] / max(steps, 1),
                sums["bpr"] / max(steps, 1),
                sums["bc"] / max(steps, 1),
                sums["mc"] / max(steps, 1),
                sums["gc"] / max(steps, 1),
                sums["sc"] / max(steps, 1),
                val_metrics["HR@5"],
                val_metrics["HR@10"],
                val_metrics["HR@20"],
                val_metrics["NDCG@5"],
                val_metrics["NDCG@10"],
                val_metrics["NDCG@20"],
            )

            if monitor > best_hr20:
                best_hr20 = monitor
                no_improve = 0
                torch.save(
                    {
                        "config": self.config.to_dict(),
                        "model_state_dict": self.model.state_dict(),
                    },
                    best_ckpt,
                )
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    self.logger.info(
                        "Early stopping triggered at epoch %d (best Val HR@20=%.4f).",
                        epoch,
                        best_hr20,
                    )
                    break

        if not best_ckpt.exists():
            torch.save(
                {
                    "config": self.config.to_dict(),
                    "model_state_dict": self.model.state_dict(),
                },
                best_ckpt,
            )
        self.logger.info("Saved best IMMPOI checkpoint to %s", best_ckpt)
        return best_ckpt

    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        ks: Tuple[int, ...] = (5, 10, 20),
        save_path: Path | None = None,
    ) -> Dict[str, float]:
        """Evaluate all-ranking HR@K and NDCG@K across all POIs."""
        self.model.eval()
        graph_state = self.model.forward_graphs()
        max_k = max(ks)

        ranked_lists: List[List[int]] = []
        targets: List[int] = []

        for batch in data_loader:
            user_ids = batch["user_id"].to(self.device)
            seq_ids = batch["seq_ids"].to(self.device)
            target_ids = batch["target_poi_id"].tolist()

            scores = self.model.predict_all_pois(user_ids, seq_ids, graph_state=graph_state)
            topk_ids = torch.topk(scores, k=min(max_k, scores.shape[-1]), dim=-1).indices.cpu().tolist()
            ranked_lists.extend(topk_ids)
            targets.extend(target_ids)

        metrics = compute_ranking_metrics(ranked_lists, targets, ks=ks)
        if save_path is not None:
            save_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics
