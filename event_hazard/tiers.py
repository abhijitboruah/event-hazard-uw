"""Alert, warning or no output for each frame.

With a presence threshold pi and a lower bound s_low:

alert    a rule fires on nodes that all have a score s >= pi;
warning  no alert, but a weak hazard node (s_low <= s < pi) satisfies a rule with a
         partner node that has s >= pi;
none     neither.

A weak node that duplicates a confident detection of the same class (IoU >= 0.5) is not
counted, because that object has already been found. Only confident partners give support,
so two weak detections cannot support each other.
"""
from . import relations as rel
from . import rules as R
from .metrics import iou

PI = 0.25        # presence threshold
S_LOW = 0.001    # lowest score saved by the detector
DUP_IOU = 0.5    # overlap at which a weak box duplicates a confident box of its class


def supported_weak_nodes(dets, roles, pi=PI, s_low=S_LOW, delta=rel.DELTA, omega=rel.OMEGA):
    """Weak hazard nodes of one frame, each with its support: the highest score of a confident
    partner that satisfies a rule with it, or 0 if there is none."""
    nodes = R.nodes(dets, roles)
    strong = [d for d in nodes if d["conf"] >= pi]
    out = []
    for o in nodes:
        if o["role"] not in R.HAZARD_ROLES or not (s_low <= o["conf"] < pi):
            continue
        if any(s["class"] == o["class"] and iou(s["box"], o["box"]) >= DUP_IOU for s in strong):
            continue
        hits = R.rule_partners(o, strong, delta, omega)
        out.append({**o, "support": max((p["conf"] for _, p in hits), default=0.0)})
    return out


def frame_tier(dets, roles, pi=PI, s_low=S_LOW, **kw):
    """Tier of one frame ('alert', 'warning' or 'none') and the supported weak nodes."""
    if R.image_hazards(R.fire(dets, roles, pi, **kw)):
        return "alert", []
    sup = [c for c in supported_weak_nodes(dets, roles, pi, s_low, **kw) if c["support"] > 0]
    return ("warning" if sup else "none"), sup


def alert_tiers(gt, pred, roles, stems=None, pi=PI, s_low=S_LOW, thr=0.5, **kw):
    """Tier of every frame, split into hazard frames (a rule fires on the ground truth) and
    hazard-free frames. For each warned hazard frame, on_object says whether a supported weak
    box matches a ground-truth object of the same class with IoU >= thr."""
    stems = stems if stems is not None else sorted(gt)
    out = {"pi": pi, "hazard": {"alert": [], "warning": [], "none": []},
           "clear": {"alert": 0, "warning": 0, "none": 0}, "on_object": {}}
    for s in stems:
        is_hazard = bool(R.image_hazards(R.fire(gt.get(s, []), roles, 0.0, **kw)))
        tier, sup = frame_tier(pred.get(s, []), roles, pi, s_low, **kw)
        if is_hazard:
            out["hazard"][tier].append(s)
            if tier == "warning":
                out["on_object"][s] = any(c["class"] == g["class"] and iou(c["box"], g["box"]) >= thr
                                          for c in sup for g in gt.get(s, []))
        else:
            out["clear"][tier] += 1
    return out
