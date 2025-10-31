# create_subset.py
import os, random, shutil
from pathlib import Path

SRC = Path("dataset/train")        # your full training dataset
DST = Path("dataset_small/train")  # new small subset dataset
N = 200                            # number of images per class (change to 50 if you want super quick)

DST.mkdir(parents=True, exist_ok=True)

for cls in ("good", "bad"):
    src_dir = SRC / cls
    dst_dir = DST / cls
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    if not src_dir.exists():
        print(f"Warning: {src_dir} does not exist")
        continue

    files = [p for p in src_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    random.shuffle(files)
    selected = files[:min(len(files), N)]
    
    for f in selected:
        shutil.copy(f, dst_dir / f.name)
    print(f"Copied {len(selected)} files for class '{cls}' → {dst_dir}")
