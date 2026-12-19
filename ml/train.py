"""Train a fog classifier on simple image features and export model.json for the browser.

usage: python train.py [data_dir] [real_dir]
  data_dir  default fog_data   (needs train/ and test/ with folders 0..3, made by make_fog.py)
  real_dir  default real_fog   (optional, folders 0..3 with real fog images)
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "fog_data")
REAL = Path(sys.argv[2] if len(sys.argv) > 2 else "real_fog")
W, H = 64, 48
NAMES = ["Clear", "Light fog", "Dense fog", "Very dense fog"]
FEATURES = ["gray_mean", "gray_std", "saturation", "dark_channel",
            "edge_top", "edge_mid", "edge_bottom", "edge_mid_over_bottom"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def features(bgr):
    """Must stay identical to the JavaScript version in the page."""
    img = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    sat = float(((mx - mn) / (mx + 1e-6)).mean())
    dark = float(mn.mean())
    e = np.abs(gray[:-1, 1:] - gray[:-1, :-1]) + np.abs(gray[1:, :-1] - gray[:-1, :-1])
    h = e.shape[0]
    a, c = h // 3, (2 * h) // 3
    top, mid, bot = float(e[:a].mean()), float(e[a:c].mean()), float(e[c:].mean())
    ratio = float(np.clip(mid / (bot + 1e-4), 0, 10))
    return [float(gray.mean()), float(gray.std()), sat, dark, top, mid, bot, ratio]


def load(folder):
    X, y = [], []
    for cls in range(4):
        d = folder / str(cls)
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in EXT:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            X.append(features(img))
            y.append(cls)
    return np.array(X, dtype=np.float64), np.array(y)


def report(title, X, y, scaler, clf):
    if len(y) == 0:
        print(f"\n{title}: no images found, skipped")
        return
    pred = clf.predict(scaler.transform(X))
    acc = float((pred == y).mean())
    within1 = float((np.abs(pred - y) <= 1).mean())
    print(f"\n{title}: {len(y)} images")
    print(f"  exact accuracy      {acc:.1%}")
    print(f"  within one class    {within1:.1%}")
    print("  confusion matrix (rows = true class 0..3, columns = predicted):")
    print(confusion_matrix(y, pred, labels=[0, 1, 2, 3]))


Xtr, ytr = load(DATA / "train")
Xte, yte = load(DATA / "test")
Xre, yre = load(REAL)
if len(ytr) == 0:
    sys.exit(f"No training images found in {DATA / 'train'}")
print(f"train {len(ytr)}  synthetic test {len(yte)}  real fog {len(yre)}")

scaler = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=3000, C=1.0).fit(scaler.transform(Xtr), ytr)

report("Synthetic test (frames from the same videos, optimistic)", Xte, yte, scaler, clf)
report("REAL fog images (the honest number to report)", Xre, yre, scaler, clf)

model = {
    "size": [W, H],
    "names": NAMES,
    "features": FEATURES,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": clf.coef_.tolist(),
    "intercept": clf.intercept_.tolist(),
}
Path("model.json").write_text(json.dumps(model))
print("\nsaved model.json")
