"""Ground truth and detections.

Both are stored as {image stem: [{'class', 'box', 'conf'}]}, with boxes as [x1, y1, x2, y2]
in pixels. Ground-truth boxes have conf = 1.0.

Ground truth can be read from YOLO label files (one .txt per image) or from the label
.cache file that Ultralytics writes next to the labels.
"""
import glob
import io
import json
import os
import pickle

import numpy as np

from .roles import CLASSES

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _xywhn_to_xyxy(cx, cy, w, h, width, height):
    return [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]


def gt_from_yolo(labels_dir, images_dir, dataset):
    """Read YOLO .txt labels. The image sizes are read from the image headers."""
    from PIL import Image
    names = CLASSES[dataset]
    images = {}
    for p in glob.glob(os.path.join(images_dir, "*")):
        stem, ext = os.path.splitext(os.path.basename(p))
        if ext.lower() in IMAGE_EXTS:
            images[stem] = p
    out = {}
    for stem, path in sorted(images.items()):
        with Image.open(path) as im:
            width, height = im.size
        dets = []
        txt = os.path.join(labels_dir, stem + ".txt")
        if os.path.exists(txt):
            for line in open(txt):
                v = line.split()
                if len(v) < 5:
                    continue
                c, cx, cy, w, h = int(v[0]), *map(float, v[1:5])
                dets.append({"class": names[c], "box": _xywhn_to_xyxy(cx, cy, w, h, width, height),
                             "conf": 1.0})
        out[stem] = dets
    return out


# Only the numpy types that an Ultralytics label cache needs may be loaded.
_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict")}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def _load_cache(path):
    raw = open(path, "rb").read()
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{path} is not an Ultralytics label cache")
    major = raw[6]
    header_len = int.from_bytes(raw[8:10] if major == 1 else raw[8:12], "little")
    offset = (10 if major == 1 else 12) + header_len
    obj = _RestrictedUnpickler(io.BytesIO(raw[offset:])).load()
    return obj.item() if isinstance(obj, np.ndarray) else obj


def gt_from_cache(path, dataset):
    """Read an Ultralytics label .cache file without running arbitrary pickled code."""
    names = CLASSES[dataset]
    out = {}
    for lab in _load_cache(path)["labels"]:
        height, width = lab["shape"]
        stem = os.path.splitext(os.path.basename(lab["im_file"]))[0]
        out[stem] = [{"class": names[c], "box": _xywhn_to_xyxy(*b, width, height), "conf": 1.0}
                     for c, b in zip(lab["cls"].ravel().astype(int), lab["bboxes"])]
    return out


def load_gt(labels, dataset, images=None):
    """Ground truth from a .cache file, or from a folder of .txt labels plus its image folder."""
    if os.path.isfile(labels):
        return gt_from_cache(labels, dataset)
    if images is None:
        raise ValueError("a folder of .txt labels needs the matching image folder")
    return gt_from_yolo(labels, images, dataset)


def load_detections(path):
    """Detections saved by scripts/predict.py. Keys that start with '_' hold metadata."""
    d = json.load(open(path))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def save_json(obj, path):
    """Write JSON through a temporary file, so an interrupted run never leaves a broken file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
