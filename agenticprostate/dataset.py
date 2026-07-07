"""Prostate MRI dataset loader for Task05 (MSD)."""

from __future__ import annotations

import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    RandFlipd,
    RandRotate90d,
    ResizeD,
    ToTensord,
)
from torch.utils.data import DataLoader, Dataset


def list_training_cases(dataset_root: Path, images_dir: str, masks_dir: str) -> list[dict[str, Path]]:
    image_root = dataset_root / images_dir
    mask_root = dataset_root / masks_dir
    cases = []
    for image_path in sorted(image_root.glob("prostate_*.nii*")):
        mask_path = mask_root / image_path.name
        if mask_path.exists():
            cases.append({"image": image_path, "label": mask_path, "id": image_path.stem})
    return cases


def load_volume_pair(image_path: Path, label_path: Path | None = None) -> dict[str, np.ndarray]:
    image = nib.load(str(image_path)).get_fdata().astype(np.float32)
    sample: dict[str, np.ndarray] = {"image": image}
    if label_path is not None:
        sample["label"] = nib.load(str(label_path)).get_fdata().astype(np.int64)
    return sample


class ProstateDataset(Dataset):
    def __init__(self, cases: list[dict[str, Path]], transforms=None):
        self.cases = cases
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> dict:
        case = self.cases[index]
        sample = load_volume_pair(case["image"], case["label"])
        sample["id"] = case["id"]
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample


def build_transforms(spatial_size: tuple[int, int, int], training: bool) -> Compose:
    transforms = [
        EnsureChannelFirstd(keys=["image"], channel_dim=-1),
        EnsureChannelFirstd(keys=["label"], channel_dim="no_channel"),
        ResizeD(keys=["image", "label"], spatial_size=spatial_size, mode=("trilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], channel_wise=True),
    ]
    if training:
        transforms.extend(
            [
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                RandRotate90d(keys=["image", "label"], prob=0.5, spatial_axes=(0, 1)),
            ]
        )
    transforms.append(ToTensord(keys=["image", "label"]))
    return Compose(transforms)


def split_cases(cases: list[dict[str, Path]], val_ratio: float, seed: int) -> tuple[list, list]:
    rng = random.Random(seed)
    shuffled = cases.copy()
    rng.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio))
    return shuffled[val_count:], shuffled[:val_count]


def create_dataloaders(config) -> tuple[DataLoader, DataLoader, list[dict], list[dict]]:
    cases = list_training_cases(config.dataset_root, config.train_images_dir, config.train_masks_dir)
    if not cases:
        raise FileNotFoundError(f"No training cases found under {config.dataset_root}")

    train_cases, val_cases = split_cases(cases, config.val_ratio, config.seed)
    train_ds = ProstateDataset(train_cases, build_transforms(config.spatial_size, training=True))
    val_ds = ProstateDataset(val_cases, build_transforms(config.spatial_size, training=False))

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, train_cases, val_cases
