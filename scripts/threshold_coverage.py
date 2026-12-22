"""Share of hazard-relevant objects that receive events at each contrast threshold.

    python scripts/threshold_coverage.py --labels /data/seaclear_yolo/labels/val \
        --images /data/seaclear_yolo/images/val --out results/threshold_coverage.json

Objects with the flexible or large role are taken from up to --n randomly selected images
(fixed seed). An object counts as receiving events when more than 0.1% of its box pixels
carry at least one event. This is the analysis used to choose the threshold c = 0.10.
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

import cv2
import numpy as np

from _common import list_images, stem_of
from event_hazard import coverage as CV, events as EV, labels as L, roles as RO

_STATE = {}


def _init(gt, roles, thresholds):
    _STATE.update(gt=gt, roles=roles, thresholds=thresholds)


def _work(item):
    stem, path = item
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return CV.image_coverage(img, _STATE["gt"][stem], _STATE["roles"], seed=EV.seed_from_name(stem),
                             thresholds=_STATE["thresholds"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="folder of YOLO .txt labels, or a label .cache file")
    ap.add_argument("--images", required=True)
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--thresholds", nargs="+", type=float, default=list(CV.THRESHOLDS))
    ap.add_argument("--n", type=int, default=600, help="number of images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    roles = RO.ROLES[a.dataset]
    gt = L.load_gt(a.labels, a.dataset, a.images)
    paths = {stem_of(p): p for p in list_images(a.images)}
    stems = sorted(s for s, v in gt.items() if s in paths and any(RO.role_of(o["class"], roles) for o in v))
    random.Random(0).shuffle(stems)
    stems = sorted(stems[:a.n])
    with Pool(a.workers, initializer=_init, initargs=(gt, roles, a.thresholds)) as pool:
        res = pool.map(_work, [(s, paths[s]) for s in stems], chunksize=4)
    rows = [r for rr, _ in res for r in rr]
    frames = [f for _, f in res]
    overall, per_class = CV.share_with_events(rows)
    frame_share = {k: float(np.median([f[k] for f in frames])) for k in frames[0]}
    print(f"{len(stems)} images, {len(rows)} hazard-relevant objects")
    print("share of objects with events:", {k: f"{v * 100:.0f}%" for k, v in overall.items()})
    print("median share of frame pixels with events:", {k: f"{v * 100:.1f}%" for k, v in frame_share.items()})
    for cl, v in per_class.items():
        print(f"  {cl:30s} n={v['n']:4d}  " + "  ".join(f"{k} {v[k] * 100:4.0f}%" for k in overall))
    with open(a.out, "w") as f:
        json.dump({"n_images": len(stems), "n_objects": len(rows), "overall": overall,
                   "per_class": per_class, "frame_share_median": frame_share}, f, indent=1)


if __name__ == "__main__":
    main()
