"""Information carried by each output tier, as in the warning-tier table of the paper.

    python scripts/warning_tier_summary.py --labels /data/seaclear_yolo/labels/val \
        --images /data/seaclear_yolo/images/val \
        --clear results/detections/event_c0.10_a2.json \
        --turbid results/detections/event_turbidity_p25.json results/detections/event_turbidity_p10.json \
                 results/detections/event_turbidity_p5.json results/detections/event_turbidity_p1.json

For the clear frames and for the turbid frames pooled over all levels, it reports the share
of hazard frames among frames with an alert, a warning and no output, with 95% Wilson
intervals. It also counts the hazards that lost their alert under turbidity and how many of
them were warned instead.
"""
import argparse
import os

import _common  # noqa: F401  (adds the package to the path)
from event_hazard import labels as L, metrics as M, roles as RO, tiers as T


def pooled(results):
    n = {k: [0, 0] for k in ("alert", "warning", "none")}   # [hazard frames, hazard-free frames]
    for r in results:
        for k in n:
            n[k][0] += len(r["hazard"][k])
            n[k][1] += r["clear"][k]
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="folder of YOLO .txt labels, or a label .cache file")
    ap.add_argument("--images", default=None)
    ap.add_argument("--dataset", choices=sorted(RO.ROLES), default="seaclear")
    ap.add_argument("--clear", required=True, help="detections on undegraded event frames")
    ap.add_argument("--turbid", nargs="+", required=True, help="detections at each turbidity level")
    ap.add_argument("--pi", nargs="+", type=float, default=[0.25, 0.02])
    a = ap.parse_args()

    roles = RO.ROLES[a.dataset]
    gt = L.load_gt(a.labels, a.dataset, a.images)
    clear = L.load_detections(a.clear)
    turbid = {os.path.basename(p): L.load_detections(p) for p in a.turbid}
    for pi in a.pi:
        rc = T.alert_tiers(gt, clear, roles, pi=pi)
        rt = {k: T.alert_tiers(gt, d, roles, pi=pi) for k, d in turbid.items()}
        n_haz = len(rc["hazard"]["alert"]) + len(rc["hazard"]["warning"]) + len(rc["hazard"]["none"])
        print(f"\npi = {pi}")
        for name, res in (("clear", [rc]), (f"turbid ({len(rt)} levels)", list(rt.values()))):
            parts = []
            for k, (h, c) in pooled(res).items():
                lo, hi = M.wilson(h, h + c)
                parts.append(f"{k}: {h} of {h + c} frames hold a hazard ({h / max(h + c, 1) * 100:.2f}%, CI {lo * 100:.2f}-{hi * 100:.2f}%)")
            print(f"  {name}: " + " | ".join(parts))
        alerts = sum(len(r["hazard"]["alert"]) for r in rt.values())
        warns = sum(len(r["hazard"]["warning"]) for r in rt.values())
        on_obj = sum(sum(r["on_object"].values()) for r in rt.values())
        clear_alert = set(rc["hazard"]["alert"])
        lost = sum(s not in r["hazard"]["alert"] for r in rt.values() for s in clear_alert)
        lost_warned = sum(s in r["hazard"]["warning"] for r in rt.values() for s in clear_alert
                          if s not in r["hazard"]["alert"])
        cases = n_haz * len(rt)
        print(f"  turbid hazard cases flagged: alerts {alerts} of {cases}, alerts or warnings {alerts + warns} of {cases}")
        print(f"  alerts of the clear frames lost under turbidity: {lost}, of which warned {lost_warned}")
        print(f"  warnings on hazard frames: {warns}, on the true object {on_obj}")
        for k, r in rt.items():
            n_clear = sum(r["clear"].values())
            print(f"  {k}: false alerts {r['clear']['alert']}, warnings on hazard-free frames "
                  f"{r['clear']['warning']} of {n_clear} ({r['clear']['warning'] / n_clear * 100:.1f}%)")


if __name__ == "__main__":
    main()
