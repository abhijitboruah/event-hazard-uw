"""Train YOLOv12s on RGB images, or fine-tune it on event frames.

RGB model (100 epochs from the pretrained YOLOv12s weights):

    python scripts/train_detector.py --data /data/seaclear_yolo/seaclear.yaml \
        --weights yolo12s.pt --epochs 100 --name yolov12s_rgb --colour-aug

Event model (60 epochs from the RGB model, colour augmentation off):

    python scripts/train_detector.py --data /data/seaclear_events/data.yaml \
        --weights runs/yolov12s_rgb/weights/best.pt --epochs 60 --patience 15 --name yolov12s_events

Colour augmentation is switched off for event frames by default, because their channels
encode event polarity and not colour. Add --resume to continue an interrupted run.
"""
import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Ultralytics data.yaml")
    ap.add_argument("--weights", required=True, help="initial weights")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="yolov12s_events")
    ap.add_argument("--colour-aug", action="store_true", help="keep the default colour augmentation (RGB training)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    last = os.path.join(a.project, a.name, "weights", "last.pt")
    if a.resume and os.path.exists(last):
        YOLO(last).train(resume=True)
        return
    extra = {} if a.colour_aug else {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0}
    YOLO(a.weights).train(data=a.data, epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
                          project=a.project, name=a.name, exist_ok=True, seed=0, deterministic=True, **extra)


if __name__ == "__main__":
    main()
