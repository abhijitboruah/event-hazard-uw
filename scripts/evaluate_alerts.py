"""Image-level hazard alerts, as in the alert and sensitivity tables of the paper.

    python scripts/evaluate_alerts.py --labels /data/seaclear_yolo/labels/val \
        --images /data/seaclear_yolo/images/val --dataset seaclear \
        --detections results/detections/event_c0.10_a2.json --details

--labels may also be an Ultralytics label .cache file, in which case --images is not needed.
Several detection files can be given; each is reported at every presence threshold.
"""
import argparse
import csv
import os

import _common  # noqa: F401  (adds the package to the path)
from event_hazard import labels as L, metrics as M, roles as RO, rules as R


def details(gt, pred, roles, pi):
    stems = sorted(gt)
    haz = set(M.hazard_images(gt, roles, stems=stems))
    fired = {s for s in stems if R.image_hazards(R.fire(pred.get(s, []), roles, pi))}
    print(f"    missed hazard images: {sorted(haz - fired)}")
    for s in sorted(fired - haz):
        f = [(rule, o["class"], round(o["conf"], 3), p["class"], round(p["conf"], 3))
             for rule, o, p in R.fire(pred[s], roles, pi)]
        print(f"    false alert {s}: {f[:3]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="folder of YOLO .txt labels, or a label .cache file")
    ap.add_argument("--images", default=None, help="image folder that matches --labels (for .txt labels)")
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--detections", nargs="+", required=True)
    ap.add_argument("--pi", nargs="+", type=float, default=[0.25, 0.02], help="presence thresholds")
    ap.add_argument("--details", action="store_true", help="list missed hazards and false alerts")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    roles = RO.ROLES[a.dataset]
    gt = L.load_gt(a.labels, a.dataset, a.images)
    stems = sorted(gt)
    r2_haz = M.hazard_images(gt, roles, "R2", stems)
    r1_haz = M.hazard_images(gt, roles, "R1", stems)
    print(f"{len(stems)} images | R2 hazard images {len(r2_haz)} | R1 hazard images {len(r1_haz)}")
    rows = []
    for path in a.detections:
        pred = L.load_detections(path)
        name = os.path.basename(path)
        for pi in a.pi:
            t = M.hazard_table(gt, pred, roles, stems, conf_min=pi)
            r2, r1 = t["R2"], t["R1"]
            n_haz = r2["tp"] + r2["fn"]
            lo, hi = r2["recall_ci"]
            print(f"{name}  pi={pi:<5}  R2 alerts {r2['tp']} of {n_haz}  recall {r2['recall']:.2f} ({lo:.2f}-{hi:.2f})"
                  f"  false R2 {r2['fp']}  false R1 {r1['fp']}  (hazard-free images {r2['fp'] + r2['tn']},"
                  f" upper bound of false-alert rate {r2['false_alert_ci'][1]:.4f})")
            if a.details:
                details(gt, pred, roles, pi)
            rows.append({"detections": name, "pi": pi, "r2_alerts": r2["tp"], "r2_hazards": n_haz,
                         "recall": round(r2["recall"], 3), "recall_lo": round(lo, 3), "recall_hi": round(hi, 3),
                         "false_r2": r2["fp"], "false_r1": r1["fp"], "hazard_free": r2["fp"] + r2["tn"]})
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
