"""Training loop for prostate segmentation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from monai.losses import DiceCELoss

from agenticprostate.config import Config
from agenticprostate.dataset import create_dataloaders
from agenticprostate.metrics import dice_score
from agenticprostate.model import build_unet


def _prepare_labels(labels: torch.Tensor) -> torch.Tensor:
    """Return labels as [B, 1, H, W, D] for MONAI DiceCELoss."""
    if labels.ndim == 4:
        return labels.unsqueeze(1)
    if labels.ndim == 6:
        return labels.squeeze(1)
    return labels


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(config: Config, num_epochs: int | None = None) -> dict:
    config.ensure_dirs()
    device = get_device()
    epochs = num_epochs or config.num_epochs

    train_loader, val_loader, train_cases, val_cases = create_dataloaders(config)
    model = build_unet(config.in_channels, config.num_classes, config.spatial_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

    history: list[dict] = []
    best_dice = -1.0
    best_path = config.checkpoint_dir / "best_prostate_unet.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = _prepare_labels(batch["label"].to(device))
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_dice_scores = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = _prepare_labels(batch["label"].to(device))
                logits = model(images)
                preds = torch.argmax(logits, dim=1)
                scores = dice_score(preds.cpu(), labels.squeeze(1).cpu(), config.num_classes)
                val_dice_scores.append(scores["mean"])

        mean_train_loss = train_loss / max(len(train_loader), 1)
        mean_val_dice = sum(val_dice_scores) / max(len(val_dice_scores), 1)
        epoch_log = {
            "epoch": epoch,
            "train_loss": round(mean_train_loss, 4),
            "val_dice": round(mean_val_dice, 4),
        }
        history.append(epoch_log)
        print(f"Epoch {epoch}/{epochs} | loss={mean_train_loss:.4f} | val_dice={mean_val_dice:.4f}")

        if mean_val_dice > best_dice:
            best_dice = mean_val_dice
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "spatial_size": config.spatial_size,
                        "in_channels": config.in_channels,
                        "num_classes": config.num_classes,
                    },
                    "best_val_dice": best_dice,
                },
                best_path,
            )

    summary = {
        "device": str(device),
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "epochs": epochs,
        "best_val_dice": round(best_dice, 4),
        "checkpoint": str(best_path),
        "history": history,
    }
    history_path = config.output_dir / "training_history.json"
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
