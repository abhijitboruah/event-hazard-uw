"""Comparison with RGB detection and with a detection-only baseline (Section 4.5, Tables 7 and 8).

    python scripts/compare_rgb_and_baselines.py --labels /data/seaclear_yolo/labels/val \
        --images /data/seaclear_yolo/images/val

Table 7: entanglement alerts from RGB detections, for a detection-only baseline (any flexible
object), the same baseline with a vehicle in the frame, and the hazard layer.
Table 8: alerts and false alerts of the RGB detector and the event detector in clear water
and at the four turbidity levels, both passed through the same hazard layer.

By default the saved detections in results/detections are used. The RGB files keep the role
classes of every frame (written by predict.py with --all-frames), because the baseline also
needs frames without a vehicle.
"""
import argparse
import os

import _common  # noqa: F401  (adds the package to the path)
from event_hazard import labels as L, metrics as M, roles as RO, tiers as T

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "detections")
LEVELS = ("p25", "p10", "p5", "p1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="folder of YOLO .txt labels, or a label .cache file")
    ap.add_argument("--images", default=None, help="image folder that matches --labels (for .txt labels)")
    ap.add_argument("--detections", default=HERE, help="folder with the saved detection files")
    ap.add_argument("--pi", nargs="+", type=float, default=[0.25, 0.02])
    a = ap.parse_args()

    roles = RO.SEACLEAR_ROLES
    gt = L.load_gt(a.labels, "seaclear", a.images)
    stems = sorted(gt)
    n_free = len(stems) - len(M.hazard_images(gt, roles, stems=stems))
    f = lambda name: L.load_detections(os.path.join(a.detections, name))
    rgb = {"clear": f("rgb_model_on_rgb.json"), **{lv: f(f"rgb_model_turbidity_{lv}.json") for lv in LEVELS}}
    ev = {"clear": f("event_c0.10_a2.json"), **{lv: f(f"event_turbidity_{lv}.json") for lv in LEVELS}}

    print(f"Table 7. Entanglement alerts from RGB detections ({len(M.hazard_images(gt, roles, 'R2', stems))} hazard images, "
          f"{n_free} hazard-free images)")
    print(f"{'approach':26s}" + "".join(f"  pi={pi}: hazards  false" for pi in a.pi))
    rows = {"detection only": [], "detection with vehicle": [], "hazard layer": []}
    for pi in a.pi:
        rows["detection only"].append(M.detection_only(gt, rgb["clear"], roles, stems, pi))
        rows["detection with vehicle"].append(M.detection_only(gt, rgb["clear"], roles, stems, pi, need_vehicle=True))
        t = T.alert_tiers(gt, rgb["clear"], roles, stems, pi=pi)
        rows["hazard layer"].append((len(t["hazard"]["alert"]), t["clear"]["alert"]))
    for name, vals in rows.items():
        print(f"{name:26s}" + "".join(f"  {h:13d} {fp:6d}" for h, fp in vals))

    for pi in a.pi:
        print(f"\nTable 8. Alerts at pi = {pi} (alerts on hazard images / alerts on hazard-free images)")
        print(f"{'water':8s}  {'RGB detector':>14s}  {'event detector':>14s}")
        tot = {"rgb": [0, 0], "ev": [0, 0]}
        for lv in ("clear",) + LEVELS:
            r = T.alert_tiers(gt, rgb[lv], roles, stems, pi=pi)
            e = T.alert_tiers(gt, ev[lv], roles, stems, pi=pi)
            ra, rf, ea, ef = len(r["hazard"]["alert"]), r["clear"]["alert"], len(e["hazard"]["alert"]), e["clear"]["alert"]
            if lv != "clear":
                tot["rgb"][0] += ra; tot["rgb"][1] += rf; tot["ev"][0] += ea; tot["ev"][1] += ef
            print(f"{lv:8s}  {ra:6d} / {rf:<5d}  {ea:6d} / {ef:<5d}")
        print(f"{'turbid':8s}  {tot['rgb'][0]:6d} / {tot['rgb'][1]:<5d}  {tot['ev'][0]:6d} / {tot['ev'][1]:<5d}")
    # The event files keep only frames with a vehicle, so the event shares are taken from
    # results/turbidity_summary.json, which was computed from the full detections.
    share = {lv: M.confidence_bands(M.best_confidence(gt, rgb[lv], roles, stems))["confident"][1] for lv in rgb}
    print("\nShare of role objects detected with s >= 0.25 (RGB detector): "
          + ", ".join(f"{lv} {v * 100:.0f}%" for lv, v in share.items()))


if __name__ == "__main__":
    main()
