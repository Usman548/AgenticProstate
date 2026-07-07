"""Configuration for AgenticProstate segmentation workflow."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    dataset_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "Task05_Prostate")

    train_images_dir: str = "Train_images"
    train_masks_dir: str = "Train_masks"
    test_images_dir: str = "Test_images"

    spatial_size: tuple[int, int, int] = (128, 128, 16)
    in_channels: int = 2
    num_classes: int = 3
    label_names: tuple[str, ...] = ("background", "PZ", "TZ")

    batch_size: int = 2
    num_epochs: int = 50
    learning_rate: float = 1e-4
    val_ratio: float = 0.2
    num_workers: int = 0

    checkpoint_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "checkpoints")
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1] / "outputs")

    seed: int = 42

    def ensure_dirs(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
