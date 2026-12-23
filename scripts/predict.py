"""Run a trained detector on a folder of images and save the detections as JSON.

    python scripts/predict.py --weights runs/yolov12s_events/weights/best.pt \
        --images /data/seaclear_events/images/val --out results/detections/event_c0.10_a2_full.json

All boxes down to a score of 0.001 are kept, so that weak detections are available to the
warning tier. Two files are written: the full detections, and a compact copy (suffix
_compact) that keeps only the role classes of frames with a vehicle box, which is all the
hazard layer needs. With --all-frames the compact copy keeps every frame, as the
detection-only baseline requires.

Add --val-data with a data.yaml to also save the mean average precision, overall and per class.
"""
import argparse
import json
import os

from ultralytics import YOLO

from _common import compact, roles_for
from event_hazard import roles as RO
from event_hazard.labels import save_json


def predict(model, img_dir, conf, batch):
    names, dets = model.names, {}
    for r in model.predict(source=img_dir, conf=conf, stream=True, verbose=False, batch=batch):
        stem = os.path.splitext(os.path.basename(r.path))[0]
        dets[stem] = [{"class": names[int(c)], "box": [round(float(v), 1) for v in b], "conf": round(float(s), 4)}
                      for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return dets


def validate(model, data, out_json, batch):
    m = model.val(data=data, split="val", batch=batch, conf=0.001, verbose=False)
    res = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr), "per_class": {}}
    for i, c in enumerate(m.box.ap_class_index):
        res["per_class"][model.names[int(c)]] = {"mAP50": float(m.box.ap50[i]), "mAP50-95": float(m.box.ap[i])}
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(f"mAP50 {res['mAP50']:.3f} | mAP50-95 {res['mAP50-95']:.3f} -> {out_json}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="folder of images or event frames")
    ap.add_argument("--out", required=True, help="output JSON of the full detections")
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-data", default=None, help="data.yaml for the mean average precision")
    ap.add_argument("--all-frames", action="store_true", help="keep every frame in the compact copy")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    model = YOLO(a.weights)
    dets = predict(model, a.images, a.conf, a.batch)
    save_json(dets, a.out)
    root, ext = os.path.splitext(a.out)
    save_json(compact(dets, roles_for(a.dataset), all_frames=a.all_frames), root + "_compact" + ext)
    n_boxes = sum(len(v) for v in dets.values())
    print(f"{len(dets)} images, {n_boxes / max(len(dets), 1):.1f} boxes per image -> {a.out}")
    if a.val_data:
        validate(model, a.val_data, root + "_metrics.json", a.batch)


if __name__ == "__main__":
    main()
