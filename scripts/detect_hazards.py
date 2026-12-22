"""Run the whole method on one RGB image: event frame, detector, scene graph and output tier.

    python scripts/detect_hazards.py --weights runs/yolov12s_events/weights/best.pt \
        --image /data/seaclear_yolo/images/val/3897.jpg --save-frame 3897_events.png

Prints the nodes of the scene graph, the NEAR and ABOVE relations between hazard nodes and
partner nodes, and the output of the hazard layer (alert, warning or none).
"""
import argparse

import cv2
from ultralytics import YOLO

from _common import roles_for, stem_of
from event_hazard import events as EV, relations as REL, roles as RO, rules as R, tiers as T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="event model")
    ap.add_argument("--image", required=True, help="RGB image")
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--pi", type=float, default=T.PI, help="presence threshold")
    ap.add_argument("--save-frame", default=None, help="where to save the event frame")
    a = ap.parse_args()

    roles = roles_for(a.dataset)
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    frame = EV.event_frame(img, seed=EV.seed_from_name(stem_of(a.image)))
    if a.save_frame:
        cv2.imwrite(a.save_frame, frame)
    model = YOLO(a.weights)
    r = model.predict(source=frame, conf=T.S_LOW, verbose=False)[0]
    dets = [{"class": model.names[int(c)], "box": b, "conf": float(s)}
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]

    nodes = [n for n in R.nodes(dets, roles) if n["conf"] >= 0.01]
    print("Scene graph nodes (score >= 0.01):")
    for n in sorted(nodes, key=lambda n: -n["conf"]):
        print(f"  {n['class']:24s} role {n['role']:10s} s = {n['conf']:.3f}")
    print("Relations between hazard nodes and partner nodes:")
    for o in nodes:
        for p in nodes:
            if o["role"] in R.HAZARD_ROLES and p["role"] in ("rov", "diver_gear"):
                gap = REL.edge_gap(o["box"], p["box"]) / REL.diagonal(p["box"])
                rel = [x for x, ok in (("NEAR", REL.near(o["box"], p["box"])),
                                       ("ABOVE", REL.above(o["box"], p["box"]))) if ok]
                if rel:
                    print(f"  {o['class']} ({o['conf']:.2f}) {' and '.join(rel)} {p['class']} ({p['conf']:.2f}),"
                          f" gap {gap:.2f} vehicle diagonals")
    tier, sup = T.frame_tier(dets, roles, pi=a.pi)
    print(f"Output at pi = {a.pi}: {tier}")
    for rule, o, p in R.fire(dets, roles, a.pi):
        print(f"  alert {rule}: {o['class']} ({o['conf']:.2f}) with {p['class']} ({p['conf']:.2f})")
    for c in sorted(sup, key=lambda c: -c["conf"])[:3]:
        print(f"  warning: {c['class']} ({c['conf']:.2f}) supported by a partner at {c['support']:.2f}")


if __name__ == "__main__":
    main()
