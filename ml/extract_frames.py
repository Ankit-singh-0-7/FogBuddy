"""Save one frame every N seconds from a video.

usage: python extract_frames.py <video_file> <out_dir> [seconds_between_frames]
"""
import cv2, sys
from pathlib import Path

if len(sys.argv) < 3:
    sys.exit("usage: python extract_frames.py <video_file> <out_dir> [seconds_between_frames]")

video, out = sys.argv[1], Path(sys.argv[2])
step = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
out.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video)
if not cap.isOpened():
    sys.exit(f"Cannot open {video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
every = max(int(fps * step), 1)
stem = Path(video).stem

i = saved = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % every == 0:
        cv2.imwrite(str(out / f"{stem}_{saved:05d}.jpg"), frame)
        saved += 1
    i += 1
cap.release()
print(f"saved {saved} frames to {out}")
