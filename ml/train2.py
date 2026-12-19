"""Honest evaluation on real fog (leave-one-video-out), then train the final model on synthetic + real.

usage: python train2.py [data_dir] [real_dir]
  data_dir  default fog_data   (train/ with folders 0..3, from make_fog.py)
  real_dir  default real_fog   (folders 0..3; file names like fog1_00012.jpg, the part before the last
                                underscore is treated as the source video)

Each real frame is scored by a model that never saw ANY frame from the same video,
so the numbers are honest. The exported model.json is trained on everything, so do not
evaluate it on the same real frames again; report the cross-validated numbers printed here.
"""
import json, sys, warnings
from pathlib import Path
import cv2, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "fog_data")
REAL = Path(sys.argv[2] if len(sys.argv) > 2 else "real_fog")
W, H = 64, 48
NAMES = ["Clear", "Light fog", "Dense fog", "Very dense fog"]
FEATURES = ["gray_mean", "gray_std", "saturation", "dark_channel",
            "edge_top", "edge_mid", "edge_bottom", "edge_mid_over_bottom"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def features(bgr):
    """Must stay identical to features() in train.py and the JavaScript in the page."""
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


def load(folder, with_groups=False):
    X, y, g = [], [], []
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
            g.append(p.stem.rsplit("_", 1)[0])
    return np.array(X, dtype=np.float64), np.array(y), np.array(g)


def fit(Xs, ys, Xr, yr, w):
    X = np.vstack([Xs, Xr]) if len(yr) else Xs
    y = np.concatenate([ys, yr]) if len(yr) else ys
    sw = np.concatenate([np.ones(len(ys)), np.full(len(yr), float(w))]) if len(yr) else np.ones(len(ys))
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000))
    m.fit(X, y, logisticregression__sample_weight=sw)
    return m


def score(y, pred):
    return float((pred == y).mean()), float((np.abs(pred - y) <= 1).mean())


Xs, ys, _ = load(DATA / "train")
Xr, yr, gr = load(REAL)
if len(ys) == 0 or len(yr) == 0:
    sys.exit("Need images in both fog_data/train and real_fog/0..3")

groups = np.unique(gr)
print(f"synthetic train {len(ys)}   real frames {len(yr)} from {len(groups)} videos")
for grp in groups:
    print(f"  {grp}: frames per class {np.bincount(yr[gr == grp], minlength=4).tolist()}")
if len(groups) < 3:
    print("WARNING: fewer than 3 source videos, so the cross-validated numbers are weak evidence.")

# Baseline: synthetic only, scored on all real frames
base = fit(Xs, ys, Xr[:0], yr[:0], 1)
bp = base.predict(Xr)
be, bw = score(yr, bp)
print(f"\nBASELINE (synthetic data only): exact {be:.1%}, within one class {bw:.1%}")

# Leave-one-video-out with real data mixed in at different weights
best = None
for w in (1, 3, 10, 30):
    pred = np.zeros_like(yr)
    for grp in groups:
        te = gr == grp
        m = fit(Xs, ys, Xr[~te], yr[~te], w)
        pred[te] = m.predict(Xr[te])
    ex, wi = score(yr, pred)
    print(f"real weight {w:>2}: exact {ex:.1%}, within one class {wi:.1%}")
    if best is None or (ex, wi) > best[0]:
        best = ((ex, wi), w, pred)

(ex, wi), w, pred = best
print(f"\nBEST: real weight {w}  (leave-one-video-out, honest numbers)")
print(f"  exact accuracy      {ex:.1%}")
print(f"  within one class    {wi:.1%}")
print("  confusion matrix (rows = your label 0..3, columns = predicted):")
print(confusion_matrix(yr, pred, labels=[0, 1, 2, 3]))

# Final model: everything
final = fit(Xs, ys, Xr, yr, w)
if Path("model.json").exists() and not Path("model_synthetic_only.json").exists():
    Path("model_synthetic_only.json").write_text(Path("model.json").read_text())
scaler, clf = final[0], final[-1]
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
print("\nsaved model.json (trained on synthetic + all real frames); old one kept as model_synthetic_only.json")
