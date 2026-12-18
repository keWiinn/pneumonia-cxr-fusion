"""Dataset preparation, patient-level splitting and loaders.

The Kaggle chest X-ray dataset (Kermany et al.) contains several radiographs per
patient. Splitting validation data at image level (as the v1 pipeline did) puts
images of the same patient on both sides of the split and inflates validation
scores. Here the split is done over patient IDs parsed from the file names.

Images are decoded once, resized and stored as memory-mapped uint8 arrays,
together with a CLAHE-enhanced copy, so training does not repeatedly decode
full-resolution JPEGs.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

CLASSES = ("NORMAL", "PNEUMONIA")
SUBTYPES = ("normal", "bacteria", "virus")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_PERSON_RE = re.compile(r"^(person\d+)_(bacteria|virus)_\d+", re.IGNORECASE)
_NORMAL_RE = re.compile(r"^((?:NORMAL2-)?IM-\d+)-\d+", re.IGNORECASE)


def parse_filename(name: str) -> tuple[str, int]:
    """Return (patient_id, subtype) for a dataset file name.

    subtype: 0 = normal, 1 = bacterial pneumonia, 2 = viral pneumonia.
    """
    m = _PERSON_RE.match(name)
    if m:
        return m.group(1).lower(), 1 if m.group(2).lower() == "bacteria" else 2
    m = _NORMAL_RE.match(name)
    if m:
        return m.group(1).upper(), 0
    raise ValueError(f"Unrecognised file name pattern: {name}")


@dataclass
class Record:
    path: str
    label: int
    subtype: int
    patient: str


def scan_folder(root: Path) -> list[Record]:
    records = []
    for label, cls in enumerate(CLASSES):
        for p in sorted((root / cls).glob("*.jp*g")):
            patient, subtype = parse_filename(p.name)
            if (subtype > 0) != bool(label):
                raise ValueError(f"Label/filename mismatch: {p}")
            records.append(Record(str(p), label, subtype, patient))
    return records


def patient_split(records: list[Record], val_frac: float, seed: int) -> tuple[list[Record], list[Record]]:
    """Split records so that no patient appears in both partitions.

    Patients are shuffled per class and assigned to validation until the class
    reaches ``val_frac`` of its images, which keeps the class ratio close to the
    full training pool.
    """
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASSES)):
        by_patient: dict[str, list[Record]] = defaultdict(list)
        for r in records:
            if r.label == label:
                by_patient[r.patient].append(r)
        patients = sorted(by_patient)
        rng.shuffle(patients)
        target = val_frac * sum(len(v) for v in by_patient.values())
        taken = 0
        for pid in patients:
            if taken < target:
                val.extend(by_patient[pid])
                taken += len(by_patient[pid])
            else:
                train.extend(by_patient[pid])
    return train, val


def image_split(records: list[Record], val_frac: float, seed: int) -> tuple[list[Record], list[Record]]:
    """The v1 split: random over images, stratified by class. Kept for the leakage study."""
    rng = random.Random(seed)
    train, val = [], []
    for label in range(len(CLASSES)):
        items = [r for r in records if r.label == label]
        rng.shuffle(items)
        n_val = int(len(items) * val_frac)
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return train, val


def load_resized(path: str, size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Could not read {path}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def apply_clahe(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(img)


def build_cache(records: list[Record], out_file: Path, size: int) -> None:
    """Write labels/metadata to ``out_file`` (.npz) and each image variant to a
    sibling ``<stem>_<variant>.npy`` that loaders memory-map."""
    out_file = Path(out_file)
    raw = np.stack([load_resized(r.path, size) for r in records])
    np.save(out_file.with_name(f"{out_file.stem}_raw.npy"), raw)
    np.save(out_file.with_name(f"{out_file.stem}_clahe.npy"), np.stack([apply_clahe(x) for x in raw]))
    np.savez(
        out_file,
        label=np.array([r.label for r in records], dtype=np.int64),
        subtype=np.array([r.subtype for r in records], dtype=np.int64),
        patient=np.array([r.patient for r in records]),
        path=np.array([Path(r.path).name for r in records]),
    )


def split_summary(train: list[Record], val: list[Record]) -> dict:
    tp = {r.patient for r in train}
    vp = {r.patient for r in val}
    shared = tp & vp
    return {
        "train_images": len(train),
        "val_images": len(val),
        "train_patients": len(tp),
        "val_patients": len(vp),
        "shared_patients": len(shared),
        "val_images_with_shared_patient": sum(r.patient in shared for r in val),
    }


# --------------------------------------------------------------------------- #
# Torch datasets
# --------------------------------------------------------------------------- #

def build_transforms(img_size: int, train: bool) -> T.Compose:
    if train:
        ops = [
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    else:
        ops = [T.Resize(img_size, antialias=True)]
    return T.Compose([*ops, T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CXRArrayDataset(Dataset):
    """Serves cached images; grayscale is replicated to 3 channels.

    The image array is memory-mapped and opened lazily, so DataLoader workers
    share the OS page cache instead of each holding a private copy.
    """

    def __init__(self, cache_file: Path, img_size: int, train: bool, use_clahe: bool):
        cache_file = Path(cache_file)
        meta = np.load(cache_file)
        self.labels = meta["label"]
        self.subtypes = meta["subtype"]
        self.names = meta["path"]
        self.image_file = cache_file.with_name(f"{cache_file.stem}_{'clahe' if use_clahe else 'raw'}.npy")
        self._images = None
        self.tf = build_transforms(img_size, train)

    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self.image_file, mmap_mode="r")
        return self._images

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None  # reopen in each worker instead of pickling the array
        return state

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = torch.from_numpy(np.array(self.images[i])).unsqueeze(0).expand(3, -1, -1)
        return self.tf(x), int(self.labels[i]), int(self.subtypes[i])


def make_loaders(cache_dir: Path, img_size: int, batch_size: int, use_clahe: bool,
                 num_workers: int = 4, split: str = "patient"):
    cache_dir = Path(cache_dir)
    train_ds = CXRArrayDataset(cache_dir / f"train_{split}.npz", img_size, True, use_clahe)
    val_ds = CXRArrayDataset(cache_dir / f"val_{split}.npz", img_size, False, use_clahe)
    test_ds = CXRArrayDataset(cache_dir / "test.npz", img_size, False, use_clahe)

    counts = np.bincount(train_ds.labels)
    weights = (1.0 / counts)[train_ds.labels]
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)

    # Evaluation sets are small; worker processes would only add host RAM.
    return (
        DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=True, num_workers=num_workers,
                   pin_memory=True, persistent_workers=num_workers > 0),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True),
    )


def load_split_info(cache_dir: Path) -> dict:
    return json.loads((Path(cache_dir) / "split_info.json").read_text())
