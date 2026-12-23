"""Helpers shared by the scripts."""
import os
import sys

# Allow the scripts to run from a clone without installing the package.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from event_hazard import roles as RO  # noqa: E402


def list_images(folder):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts))


def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def compact(dets, roles, rov_min=0.02, all_frames=False):
    """Keep only the role classes. By default only frames that contain a vehicle box with
    conf >= rov_min are kept: a frame without such a box can raise neither an alert nor a
    warning at any presence threshold of at least rov_min, so this is all the hazard layer
    needs. With all_frames=True every frame is kept, which the detection-only baseline needs."""
    rov = roles["rov"] | roles["diver_gear"]
    role_classes = set().union(*roles.values())
    out = {"_n_images": len(dets)}
    for s, v in dets.items():
        if all_frames or any(d["class"] in rov and d["conf"] >= rov_min for d in v):
            out[s] = [d for d in v if d["class"] in role_classes]
    return out


def roles_for(dataset):
    return RO.ROLES[dataset]
