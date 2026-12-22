"""Share of each object box that receives events, for several contrast thresholds."""
import cv2
import numpy as np

from . import events as EV
from .roles import role_of

THRESHOLDS = (0.30, 0.22, 0.15, 0.10)


def image_coverage(img_bgr, objs, roles, seed, thresholds=THRESHOLDS, role_filter=("flexible", "large")):
    """For each object whose role is in role_filter: the share of its box pixels with at least
    one event, at each threshold. Also the share of the whole frame with events."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    frames = EV.shake_frames(gray, seed=seed)
    maps = {}
    for c in thresholds:
        on, off = EV.pixel_model(frames, c, seed=seed)
        maps[c] = (on + off) > 0
    h, w = gray.shape
    rows = []
    for o in objs:
        if role_of(o["class"], roles) not in role_filter:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in o["box"]]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        if x2 <= x1 or y2 <= y1:
            continue
        rows.append({"class": o["class"], **{f"c{c:.2f}": float(m[y1:y2, x1:x2].mean()) for c, m in maps.items()}})
    frame = {f"c{c:.2f}": float(m.mean()) for c, m in maps.items()}
    return rows, frame


def share_with_events(rows, min_cov=0.001):
    """Share of objects whose box has events in more than min_cov of its pixels, overall and
    per class, at each threshold."""
    keys = [k for k in rows[0] if k != "class"] if rows else []
    overall = {k: float(np.mean([r[k] > min_cov for r in rows])) for k in keys}
    per_class = {}
    for cl in sorted({r["class"] for r in rows}):
        sub = [r for r in rows if r["class"] == cl]
        per_class[cl] = {"n": len(sub), **{k: float(np.mean([r[k] > min_cov for r in sub])) for k in keys}}
    return overall, per_class
