"""Make labelled synthetic-fog training data from clear road images.

usage: python make_fog.py <clear_images_dir> <out_dir> [variants_per_image]

Output: <out_dir>/train/{0,1,2,3}/*.jpg and <out_dir>/test/{0,1,2,3}/*.jpg
Classes: 0 clear, 1 light fog, 2 dense fog, 3 very dense fog.
Every source image goes entirely to train or entirely to test (about 1 in 5 to test).
"""
import cv2, numpy as np, random, sys
from pathlib import Path

if len(sys.argv) < 3:
    sys.exit("usage: python make_fog.py <clear_images_dir> <out_dir> [variants_per_image]")

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
VARIANTS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIS = {1: (70, 150), 2: (30, 60), 3: (10, 25)}  # visibility range in metres per fog class
FAR, NEAR = 400.0, 4.0                           # distance at the horizon, and at the bottom of the image

random.seed(42)
np.random.seed(42)


def depth_map(h, w, horizon):
    """Simple ground-plane depth: far at the horizon row, near at the bottom row."""
    y = np.arange(h, dtype=np.float32)[:, None]
    t = np.clip((y - horizon) / max(h - horizon, 1), 0, 1)
    d = np.where(t > 0, np.minimum(FAR, NEAR / np.maximum(t, 1e-3)), FAR)
    return np.repeat(d, w, axis=1)


def add_fog(img, V):
    """Atmospheric scattering model: I = J*t + A*(1-t), t = exp(-beta*d), V = 3.9/beta."""
    h, w = img.shape[:2]
    d = depth_map(h, w, h * random.uniform(0.35, 0.5))
    t = np.exp(-(3.9 / V) * d)[..., None]
    A = random.uniform(0.78, 0.95) * 255
    out = img.astype(np.float32) * t + A * (1 - t)
    out += np.random.normal(0, 1.5, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def jitter(img):
    """Class 0 (clear): small brightness and contrast variation."""
    a, b = random.uniform(0.85, 1.15), random.uniform(-15, 15)
    return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)


files = [p for p in sorted(SRC.iterdir()) if p.suffix.lower() in EXT]
if not files:
    sys.exit(f"No images found in {SRC}")
random.shuffle(files)

for split in ("train", "test"):
    for c in range(4):
        (OUT / split / str(c)).mkdir(parents=True, exist_ok=True)

counts = {"train": 0, "test": 0}
for i, p in enumerate(files):
    img = cv2.imread(str(p))
    if img is None:
        continue
    split = "test" if i % 5 == 4 else "train"
    s = 640 / img.shape[1]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for k in range(VARIANTS):
        name = f"{p.stem}_{k}.jpg"
        cv2.imwrite(str(OUT / split / "0" / name), jitter(img))
        for c, (lo, hi) in VIS.items():
            cv2.imwrite(str(OUT / split / str(c) / name), add_fog(img, random.uniform(lo, hi)))
    counts[split] += 1

print(f"done: {counts['train']} source images in train, {counts['test']} in test, {VARIANTS} variants each")
