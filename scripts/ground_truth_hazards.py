"""Hazards in the ground truth of each split, found by applying the rules to the labelled boxes.

    python scripts/ground_truth_hazards.py --dataset seaclear \
        --split train /data/seaclear_yolo/labels/train /data/seaclear_yolo/images/train \
        --split val /data/seaclear_yolo/labels/val /data/seaclear_yolo/images/val

Each --split takes a name, a label folder (or a label .cache file) and, for .txt labels, the
image folder. No images are needed with a .cache file:  --split val labels/val.cache
"""
import argparse

import _common  # noqa: F401  (adds the package to the path)
from event_hazard import labels as L, metrics as M, roles as RO


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--split", nargs="+", action="append", required=True,
                    metavar=("NAME", "LABELS"), help="name, labels and (for .txt labels) images")
    ap.add_argument("--deltas", nargs="+", type=float, default=[1.0], help="NEAR distances to report")
    a = ap.parse_args()

    roles = RO.ROLES[a.dataset]
    print(f"{'split':8s}{'delta':>6s}{'images':>8s}{'role objects':>14s}{'with ROV':>10s}{'R1 images':>11s}{'R2 images':>11s}")
    for spec in a.split:
        name, labels, images = spec[0], spec[1], (spec[2] if len(spec) > 2 else None)
        gt = L.load_gt(labels, a.dataset, images)
        n_role = sum(1 for v in gt.values() for g in v if RO.role_of(g["class"], roles))
        n_rov = sum(any(RO.role_of(g["class"], roles) == "rov" for g in v) for v in gt.values())
        for d in a.deltas:
            r1 = len(M.hazard_images(gt, roles, "R1", delta=d))
            r2 = len(M.hazard_images(gt, roles, "R2", delta=d))
            print(f"{name:8s}{d:6.1f}{len(gt):8d}{n_role:14d}{n_rov:10d}{r1:11d}{r2:11d}")


if __name__ == "__main__":
    main()
