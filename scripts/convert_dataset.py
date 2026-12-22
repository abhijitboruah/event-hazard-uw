"""Convert a labelled YOLO dataset of RGB images into event frames.

The labels are copied unchanged, because the zero-mean shake keeps every box aligned.

    python scripts/convert_dataset.py --src /data/seaclear_yolo --dst /data/seaclear_events \
        --dataset seaclear --splits train val

Expected layout of --src:  images/<split>/*.jpg  and  labels/<split>/*.txt
Output:                    images/<split>/*.png, labels/<split>/*.txt and data.yaml

Use --c and --amp for the sensitivity study, and --turbidity for the stress test.
Frames that already exist are skipped, so an interrupted run can be restarted.
"""
import argparse
import os
import shutil
from multiprocessing import Pool

import cv2
import yaml

from _common import list_images, stem_of
from event_hazard import degrade as D, events as EV, roles as RO


def _convert_one(job):
    src, dst, a = job
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        return 0
    if a["turbidity"] is not None:
        img = D.turbidity(img, a["turbidity"])
    frame = EV.event_frame(img, c=a["c"], k=a["k"], amp_px=a["amp"], rot_deg=a["rot"],
                           sigma=a["sigma"], cap=a["cap"], seed=EV.seed_from_name(stem_of(src)))
    cv2.imwrite(dst, frame)
    return 1


def convert_split(src_root, dst_root, split, settings, workers):
    out_dir = os.path.join(dst_root, "images", split)
    os.makedirs(out_dir, exist_ok=True)
    srcs = list_images(os.path.join(src_root, "images", split))
    jobs = [(s, os.path.join(out_dir, stem_of(s) + ".png"), settings) for s in srcs]
    jobs = [j for j in jobs if not os.path.exists(j[1])]
    with Pool(workers) as pool:
        n = sum(pool.imap_unordered(_convert_one, jobs, chunksize=8))
    lab_src = os.path.join(src_root, "labels", split)
    if os.path.isdir(lab_src):
        lab_dst = os.path.join(dst_root, "labels", split)
        os.makedirs(lab_dst, exist_ok=True)
        for f in os.listdir(lab_src):
            if f.endswith(".txt"):
                shutil.copy2(os.path.join(lab_src, f), os.path.join(lab_dst, f))
    print(f"{split}: converted {n}, frames in folder {len(os.listdir(out_dir))} of {len(srcs)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="YOLO dataset of RGB images")
    ap.add_argument("--dst", required=True, help="output folder for the event-frame dataset")
    ap.add_argument("--dataset", choices=sorted(RO.CLASSES), default="seaclear", help="class names for data.yaml")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--c", type=float, default=EV.C, help="contrast threshold (log units)")
    ap.add_argument("--amp", type=float, default=EV.AMP_PX, help="shake amplitude in pixels")
    ap.add_argument("--rot", type=float, default=EV.ROT_DEG, help="shake rotation in degrees")
    ap.add_argument("--k", type=int, default=EV.K, help="number of sub-frames")
    ap.add_argument("--sigma", type=float, default=EV.SIGMA, help="spread of the pixel thresholds")
    ap.add_argument("--cap", type=int, default=EV.CAP, help="events that give full brightness")
    ap.add_argument("--turbidity", type=float, default=None, help="transmission t applied before conversion")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    settings = {"c": a.c, "k": a.k, "amp": a.amp, "rot": a.rot, "sigma": a.sigma, "cap": a.cap,
                "turbidity": a.turbidity}
    for split in a.splits:
        convert_split(a.src, a.dst, split, settings, a.workers)
    data = {"path": os.path.abspath(a.dst), "names": dict(enumerate(RO.CLASSES[a.dataset]))}
    for split in a.splits:
        data[split] = f"images/{split}"
    with open(os.path.join(a.dst, "data.yaml"), "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print("wrote", os.path.join(a.dst, "data.yaml"))


if __name__ == "__main__":
    main()
