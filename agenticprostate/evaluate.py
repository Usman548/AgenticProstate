"""Evaluation and inference for prostate segmentation."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import Compose, EnsureChannelFirstd, NormalizeIntensityd, ResizeD, ToTensord

from agenticprostate.config import Config
from agenticprostate.dataset import create_dataloaders, list_training_cases, load_volume_pair
from agenticprostate.metrics import dice_score
from agenticprostate.model import build_unet
from agenticprostate.train import _prepare_labels


def _build_inference_transform(spatial_size):
    return Compose(
        [
            EnsureChannelFirstd(keys=["image"], channel_dim=-1),
            ResizeD(keys=["image"], spatial_size=spatial_size, mode="trilinear"),
            NormalizeIntensityd(keys=["image"], channel_wise=True),
            ToTensord(keys=["image"]),
        ]
    )


def load_trained_model(config: Config, checkpoint_path: Path | None = None) -> tuple[torch.nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoint_path or (config.checkpoint_dir / "best_prostate_unet.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    model = build_unet(
        checkpoint["config"]["in_channels"],
        checkpoint["config"]["num_classes"],
        tuple(checkpoint["config"]["spatial_size"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, device


def evaluate_validation(config: Config) -> dict:
    _, val_loader, _, val_cases = create_dataloaders(config)
    model, device = load_trained_model(config)

    per_class_scores = {f"class_{i}": [] for i in range(config.num_classes)}
    per_case = []

    with torch.no_grad():
        for batch, case in zip(val_loader, val_cases):
            images = batch["image"].to(device)
            labels = _prepare_labels(batch["label"].to(device))
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            scores = dice_score(preds.cpu(), labels.squeeze(1).cpu(), config.num_classes, include_background=True)
            per_case.append({"case_id": case["id"], **scores})
            for key, value in scores.items():
                if key.startswith("class_"):
                    per_class_scores[key].append(value)

    summary = {
        "num_cases": len(val_cases),
        "mean_dice": round(sum(item["mean"] for item in per_case) / max(len(per_case), 1), 4),
        "per_class_mean_dice": {
            key: round(sum(values) / max(len(values), 1), 4) for key, values in per_class_scores.items()
        },
        "cases": per_case,
        "label_names": dict(enumerate(config.label_names)),
    }

    report_path = config.output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def predict_test_cases(config: Config) -> dict:
    model, device = load_trained_model(config)
    transform = _build_inference_transform(config.spatial_size)
    test_dir = config.dataset_root / config.test_images_dir
    pred_dir = config.output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    for image_path in sorted(test_dir.glob("prostate_*.nii*")):
        sample = load_volume_pair(image_path)
        sample = transform(sample)
        image = sample["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(image)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        out_path = pred_dir / f"{image_path.stem}_pred.nii.gz"
        nib.save(nib.Nifti1Image(pred, np.eye(4)), str(out_path))
        predictions.append({"case_id": image_path.stem, "prediction_path": str(out_path)})

    summary = {"num_predictions": len(predictions), "predictions": predictions}
    summary_path = config.output_dir / "test_predictions.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
