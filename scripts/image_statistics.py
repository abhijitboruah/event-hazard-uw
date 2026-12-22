"""Contrast of the real images and the turbidity levels derived from it.

    python scripts/image_statistics.py --images /data/seaclear_yolo/images/val \
        --out results/turbidity_levels.json

Prints the median and 90th percentile of the root-mean-square contrast, and saves the
transmission t of each turbidity level: the ratio of the 25th, 10th, 5th and 1st percentile
of the contrast to its median.
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from _common import list_images
from event_hazard import degrade as D


def _contrast(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return None if img is None else D.rms_contrast(img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--percentiles", nargs="+", type=int, default=[25, 10, 5, 1])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    with Pool(a.workers) as pool:
        values = [v for v in pool.map(_contrast, list_images(a.images), chunksize=16) if v is not None]
    v = np.asarray(values)
    levels = D.levels_from_percentiles(v, a.percentiles)
    res = {"n_images": len(v), "contrast_median": float(np.median(v)), "contrast_p90": float(np.percentile(v, 90)),
           "turbidity_t": {str(p): t for p, t in levels.items()}}
    print(f"{len(v)} images | median RMS contrast {res['contrast_median']:.3f} | 90th percentile {res['contrast_p90']:.3f}")
    print("turbidity t:", {p: round(t, 3) for p, t in levels.items()})
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
