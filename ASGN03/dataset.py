from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


def parse_split_file(split_path: Path) -> list[str]:
    stems: list[str] = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        stems.append(line.split()[0])
    return stems


class OxfordPetSegmentationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "annotations" / "trimaps"
        split_file = self.root / "annotations" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        self.stems = parse_split_file(split_file)
        self.image_size = image_size
        self.augment = augment
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.stems[index]
        image = Image.open(self.image_dir / f"{stem}.jpg").convert("RGB")
        mask = Image.open(self.mask_dir / f"{stem}.png")

        image = TF.resize(image, [self.image_size, self.image_size], antialias=True)
        mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=Image.NEAREST)

        if self.augment and torch.rand(1).item() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if self.augment and torch.rand(1).item() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)

        mask_array = np.array(mask, dtype=np.int64)
        if mask_array.min() < 1 or mask_array.max() > 3:
            raise ValueError(f"Unexpected trimap labels for {stem}: {np.unique(mask_array).tolist()}")
        mask_tensor = torch.from_numpy(mask_array - 1).long()

        return image_tensor, mask_tensor