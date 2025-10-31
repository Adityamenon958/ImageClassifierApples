# count_classes.py
from pathlib import Path

paths = {
    "train_good": Path("dataset_small/train/good"),
    "train_bad":  Path("dataset_small/train/bad"),
    "full_train_good": Path("dataset/train/good"),
    "full_train_bad":  Path("dataset/train/bad"),
    "unlabeled": Path("dataset/unlabeled")
}

for name, p in paths.items():
    if p.exists():
        jpgs = sum(1 for _ in p.rglob("*.jpg"))
        pngs = sum(1 for _ in p.rglob("*.png"))
        total = jpgs + pngs
        print(f"{name}: {total} images (jpg={jpgs}, png={pngs}) -> {p}")
    else:
        print(f"{name}: NOT FOUND -> {p}")
