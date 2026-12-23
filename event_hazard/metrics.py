"""Box overlap, Wilson intervals and image-level hazard counts."""
import math

from . import rules as R
from .roles import role_of


def iou(a, b):
    """Intersection over union of two [x1, y1, x2, y2] boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def wilson(k, n, z=1.96):
    """95% Wilson score interval for the proportion k / n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def hazard_images(gt, roles, rule=None, stems=None, **kw):
    """Images in which a rule fires on the ground-truth boxes (any rule if rule is None)."""
    stems = stems if stems is not None else sorted(gt)
    out = []
    for s in stems:
        fired = R.image_hazards(R.fire(gt.get(s, []), roles, 0.0, **kw))
        if (rule in fired) if rule else fired:
            out.append(s)
    return out


def hazard_table(gt, pred, roles, stems=None, conf_min=0.25, **kw):
    """Image-level comparison of predicted and ground-truth hazards for each rule.
    An image is a hazard image when the rule fires on its ground truth, and the prediction
    raises an alert when the rule fires on detections with conf >= conf_min."""
    stems = stems if stems is not None else sorted(gt)
    res = {}
    for rule in ("R1", "R2"):
        tp = fp = fn = tn = 0
        for s in stems:
            g = rule in R.image_hazards(R.fire(gt.get(s, []), roles, 0.0, **kw))
            p = rule in R.image_hazards(R.fire(pred.get(s, []), roles, conf_min, **kw))
            tp += g and p
            fp += (not g) and p
            fn += g and (not p)
            tn += (not g) and (not p)
        res[rule] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "recall": tp / (tp + fn) if tp + fn else float("nan"),
                     "recall_ci": wilson(tp, tp + fn),
                     "false_alert_rate": fp / (fp + tn) if fp + tn else float("nan"),
                     "false_alert_ci": wilson(fp, fp + tn)}
    return res


def best_confidence(gt, pred, roles, stems=None, thr=0.5):
    """For every ground-truth object with a role, the highest score of a detection of the same
    class that overlaps it with IoU >= thr, or 0 if there is none."""
    stems = stems if stems is not None else sorted(gt)
    rows = []
    for s in stems:
        for g in gt.get(s, []):
            r = role_of(g["class"], roles)
            if r is None:
                continue
            best = max((d["conf"] for d in pred.get(s, [])
                        if d["class"] == g["class"] and iou(d["box"], g["box"]) >= thr), default=0.0)
            rows.append({"image": s, "class": g["class"], "role": r, "conf": best})
    return rows


def confidence_bands(rows, low=0.02, high=0.25):
    """Number and share of objects found confidently (>= high), weakly (low to high), only
    below low (> 0), or not at all."""
    n = len(rows)
    b = {"confident": 0, "weak": 0, "below_low": 0, "missed": 0}
    for r in rows:
        c = r["conf"]
        b["confident" if c >= high else "weak" if c >= low else "below_low" if c > 0 else "missed"] += 1
    return {k: (v, v / n if n else float("nan")) for k, v in b.items()}


def detection_only(gt, pred, roles, stems=None, conf_min=0.25, need_vehicle=False):
    """Baseline without spatial relations: a frame raises an entanglement alert whenever a
    flexible object is detected with conf >= conf_min (and, with need_vehicle, a vehicle too).
    Returns the number of R2 hazard images flagged and the number of hazard-free images flagged."""
    stems = stems if stems is not None else sorted(gt)
    r2 = set(hazard_images(gt, roles, "R2", stems))
    any_hazard = set(hazard_images(gt, roles, stems=stems))
    flagged = set()
    for s in stems:
        dets = [d for d in pred.get(s, []) if d["conf"] >= conf_min]
        if any(d["class"] in roles["flexible"] for d in dets) and \
                (not need_vehicle or any(d["class"] in roles["rov"] for d in dets)):
            flagged.add(s)
    return len(flagged & r2), len(flagged - any_hazard)
