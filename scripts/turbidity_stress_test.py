"""Stress test under simulated turbidity.

Each validation image is degraded at every turbidity level, converted to an event frame
with the training settings, and passed to the event model. The hazard layer then sorts
every frame into alert, warning or none.

    python scripts/turbidity_stress_test.py --images /data/seaclear_yolo/images/val \
        --labels /data/seaclear_yolo/labels/val --weights runs/yolov12s_events/weights/best.pt \
        --levels results/turbidity_levels.json --out-dir results/turbidity

For each level, the compact detections and the tiers are saved as soon as the level is
finished, so an interrupted run can be restarted. The summary of all levels is written to
<out-dir>/turbidity_summary.json.
"""
import argparse
import json
import os
import shutil
import tempfile
from multiprocessing import Pool

import cv2
from ultralytics import YOLO

from _common import compact, list_images, stem_of
from event_hazard import degrade as D, events as EV, labels as L, metrics as M, roles as RO, tiers as T
from predict import predict


def _degrade_convert(job):
    src, dst, t = job
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        return 0
    cv2.imwrite(dst, EV.event_frame(D.turbidity(img, t), seed=EV.seed_from_name(stem_of(src))))
    return 1


def summarise(gt, dets, roles):
    res = {f"pi{pi}": T.alert_tiers(gt, dets, roles, pi=pi) for pi in (0.25, 0.02)}
    res["bands"] = M.confidence_bands(M.best_confidence(gt, dets, roles))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="RGB validation images")
    ap.add_argument("--labels", required=True, help="folder of YOLO .txt labels, or a label .cache file")
    ap.add_argument("--weights", required=True, help="event model")
    ap.add_argument("--levels", required=True, help="JSON written by image_statistics.py")
    ap.add_argument("--clear-detections", default=None,
                    help="full detections on undegraded event frames, used as the reference")
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    roles = RO.ROLES[a.dataset]
    gt = L.load_gt(a.labels, a.dataset, a.images)
    levels = {int(p): t for p, t in json.load(open(a.levels))["turbidity_t"].items()}
    summary_path = os.path.join(a.out_dir, "turbidity_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    model = YOLO(a.weights)

    if a.clear_detections and "clear" not in summary:
        summary["clear"] = summarise(gt, L.load_detections(a.clear_detections), roles)
        L.save_json(summary, summary_path)

    srcs = list_images(a.images)
    for pct in sorted(levels, reverse=True):
        tag = f"turbidity_p{pct}"
        if tag in summary:
            print(tag, "already done")
            continue
        t = levels[pct]
        tmp = tempfile.mkdtemp(prefix=tag + "_")
        try:
            jobs = [(s, os.path.join(tmp, stem_of(s) + ".png"), t) for s in srcs]
            with Pool(a.workers) as pool:
                n = sum(pool.imap_unordered(_degrade_convert, jobs, chunksize=8))
            dets = predict(model, tmp, 0.001, 16)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        L.save_json(compact(dets, roles), os.path.join(a.out_dir, f"event_{tag}.json"))
        summary[tag] = {**summarise(gt, dets, roles), "t": t}
        L.save_json(summary, summary_path)
        r = summary[tag]["pi0.25"]
        print(f"{tag} (t = {t:.3f}, {n} frames): hazard frames alert {len(r['hazard']['alert'])}, "
              f"warning {len(r['hazard']['warning'])}, none {len(r['hazard']['none'])} | "
              f"hazard-free frames alert {r['clear']['alert']}, warning {r['clear']['warning']}")


if __name__ == "__main__":
    main()
