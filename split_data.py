"""Split downloaded dataset into data/train and data/val (80/20).

Put the extracted dataset folder next to this file, named: dataset
Inside it, one folder per class, e.g. dataset/Tomato___healthy/*.jpg
Then run: python split_data.py
"""
import random
import shutil
from pathlib import Path

random.seed(42)
src = Path("dataset")
for cls in src.iterdir():
    if not cls.is_dir():
        continue
    imgs = list(cls.glob("*.jpg")) + list(cls.glob("*.JPG")) + list(cls.glob("*.png"))
    random.shuffle(imgs)
    cut = int(len(imgs) * 0.8)
    for split, files in [("train", imgs[:cut]), ("val", imgs[cut:])]:
        dst = Path("data") / split / cls.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, dst / f.name)
    print(cls.name, len(imgs), "images")
print("Done. Now run: python train.py")
