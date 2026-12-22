"""Spatial relations between two boxes. Boxes are [x1, y1, x2, y2] in pixels."""
import math

DELTA = 1.0   # NEAR: edge gap of at most DELTA diagonals of the vehicle box
OMEGA = 0.0   # ABOVE: horizontal overlap must exceed OMEGA times the narrower box width


def centre(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def diagonal(b):
    return math.hypot(b[2] - b[0], b[3] - b[1])


def edge_gap(a, b):
    """Shortest distance between the edges of two boxes; zero if they touch or overlap."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def horizontal_overlap(a, b):
    """Horizontal overlap as a fraction of the narrower box width."""
    ov = min(a[2], b[2]) - max(a[0], b[0])
    w = min(a[2] - a[0], b[2] - b[0])
    return max(0.0, ov) / w if w > 0 else 0.0


def near(obj, veh, delta=DELTA):
    """obj is NEAR veh when the edge gap is at most delta diagonals of the vehicle box.
    The distance is measured in vehicle lengths, so it does not depend on the distance
    between the vehicle and the camera. Touching boxes count as near."""
    return edge_gap(obj, veh) <= delta * diagonal(veh)


def above(obj, veh, omega=OMEGA):
    """obj is ABOVE veh when its centre is higher in the image and the boxes overlap
    horizontally by more than omega of the narrower width."""
    return centre(obj)[1] < centre(veh)[1] and horizontal_overlap(obj, veh) > omega
