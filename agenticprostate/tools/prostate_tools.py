"""Agent-callable tools for the prostate imaging workflow."""

from __future__ import annotations

import json
from pathlib import Path

from agenticprostate.config import Config
from agenticprostate.dataset import list_training_cases, load_volume_pair
from agenticprostate.evaluate import evaluate_validation, predict_test_cases
from agenticprostate.train import train_model


class ProstateTools:
    def __init__(self, config: Config | None = None):
        self.config = config or Config()

    def inspect_dataset(self) -> dict:
        train_cases = list_training_cases(
            self.config.dataset_root,
            self.config.train_images_dir,
            self.config.train_masks_dir,
        )
        test_images = sorted((self.config.dataset_root / self.config.test_images_dir).glob("prostate_*.nii*"))

        sample_stats = None
        if train_cases:
            sample = load_volume_pair(train_cases[0]["image"], train_cases[0]["label"])
            sample_stats = {
                "image_shape": list(sample["image"].shape),
                "label_shape": list(sample["label"].shape),
                "unique_labels": sorted(set(sample["label"].astype(int).flat)),
            }

        return {
            "dataset": "Task05_Prostate",
            "task": "Prostate transitional zone (TZ) and peripheral zone (PZ) segmentation",
            "modalities": ["T2", "ADC"],
            "num_training_cases": len(train_cases),
            "num_test_cases": len(test_images),
            "label_map": dict(enumerate(self.config.label_names)),
            "sample_stats": sample_stats,
        }

    def run_training(self, num_epochs: int | None = None) -> dict:
        return train_model(self.config, num_epochs=num_epochs)

    def run_evaluation(self) -> dict:
        return evaluate_validation(self.config)

    def run_test_inference(self) -> dict:
        return predict_test_cases(self.config)

    def generate_report(self) -> dict:
        history_path = self.config.output_dir / "training_history.json"
        eval_path = self.config.output_dir / "evaluation_report.json"
        pred_path = self.config.output_dir / "test_predictions.json"

        report = {
            "dataset": "Task05_Prostate",
            "workflow": "AgenticProstate LLM-guided scientific imaging",
            "training": json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None,
            "validation": json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None,
            "test_predictions": json.loads(pred_path.read_text(encoding="utf-8")) if pred_path.exists() else None,
        }

        lines = [
            "# AgenticProstate Prostate Segmentation Report",
            "",
            f"- Training cases: {report['training']['train_cases'] if report['training'] else 'N/A'}",
            f"- Validation cases: {report['training']['val_cases'] if report['training'] else 'N/A'}",
            f"- Best validation Dice: {report['training']['best_val_dice'] if report['training'] else 'N/A'}",
        ]
        if report["validation"]:
            lines.append(f"- Mean Dice (foreground): {report['validation']['mean_dice']}")
        if report["test_predictions"]:
            lines.append(f"- Test predictions saved: {report['test_predictions']['num_predictions']} cases")

        report_text = "\n".join(lines)
        report_file = self.config.output_dir / "workflow_report.md"
        report_file.write_text(report_text, encoding="utf-8")
        report["report_path"] = str(report_file)
        return report


TOOL_SCHEMAS = [
    {
        "name": "inspect_dataset",
        "description": "Inspect Task05_Prostate dataset structure, modalities, and labels.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "run_training",
        "description": "Train the 3D U-Net prostate segmentation model.",
        "parameters": {
            "type": "object",
            "properties": {
                "num_epochs": {"type": "integer", "description": "Number of training epochs."},
            },
            "required": [],
        },
    },
    {
        "name": "run_evaluation",
        "description": "Evaluate the trained model on the validation split using Dice score.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "run_test_inference",
        "description": "Run inference on test prostate MRI cases and save segmentation masks.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "generate_report",
        "description": "Generate a markdown summary report of the full workflow.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]
