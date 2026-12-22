"""Rules of the domain knowledge graph, written as Horn clauses over roles and relations.

R1 obstruction:   hazard(X, obstruction)  <- large(X), rov(V), above(X, V)
R2 entanglement:  hazard(X, entanglement) <- flexible(X), partner(V), near(X, V)
                  partner(V) <- rov(V)
                  partner(V) <- diver_gear(V)

A detection is a dict with 'class', 'box' ([x1, y1, x2, y2] in pixels) and 'conf'.
The nodes of a scene graph are the detections that have a role; its edges are the NEAR
and ABOVE relations between them. A rule only flags a hazard and never removes an object.
"""
from . import relations as rel
from .roles import role_of

HAZARD_ROLES = ("large", "flexible")


def nodes(dets, roles):
    """Detections that have a role, each with its role and its index in the input list."""
    out = []
    for i, d in enumerate(dets):
        r = role_of(d["class"], roles)
        if r is not None:
            out.append({**d, "role": r, "idx": i})
    return out


def rule_partners(obj, others, delta=rel.DELTA, omega=rel.OMEGA):
    """(rule, partner) pairs for which the hazard node obj satisfies a rule."""
    hits = []
    for p in others:
        if p is obj:
            continue
        if obj["role"] == "large" and p["role"] == "rov" and rel.above(obj["box"], p["box"], omega):
            hits.append(("R1", p))
        if obj["role"] == "flexible" and p["role"] in ("rov", "diver_gear") and \
                rel.near(obj["box"], p["box"], delta):
            hits.append(("R2", p))
    return hits


def fire(dets, roles, conf_min=0.0, delta=rel.DELTA, omega=rel.OMEGA):
    """Apply the rules to all detections with conf >= conf_min.
    Returns a list of (rule, hazard node, partner node)."""
    use = [d for d in nodes(dets, roles) if d.get("conf", 1.0) >= conf_min]
    firings = []
    for o in use:
        if o["role"] not in HAZARD_ROLES:
            continue
        for rule, p in rule_partners(o, use, delta, omega):
            firings.append((rule, o, p))
    return firings


def image_hazards(firings):
    """Set of rules that fired in one image."""
    return {f[0] for f in firings}
