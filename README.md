# event-hazard-uw

Detection of entanglement and obstruction hazards from event frames for underwater vehicles.

Tethered underwater vehicles can become entangled in nets, ropes and cables, and their cameras lose contrast in turbid water. Event cameras respond to changes in brightness with a high dynamic range, but no labelled underwater event data exist for the objects that cause these hazards. This repository contains the code and the saved results of a method that:

1. converts labelled RGB images into event frames with a per-pixel sensor model, so that every existing bounding box remains valid;
2. fine-tunes a YOLOv12s detector on these event frames;
3. builds a scene graph of the detected objects and matches it against a small domain knowledge graph, whose rules define obstruction and entanglement through object roles and spatial relations;
4. gives each frame one of three outputs: an **alert**, a lower-priority **warning**, or **no output**.

## Repository layout

```
event_hazard/            Python package
  events.py              conversion of still images into event frames
  degrade.py             turbidity model and image statistics
  roles.py               role tables (domain knowledge graph) for SeaCLEAR and COU
  relations.py           NEAR and ABOVE
  rules.py               rules R1 (obstruction) and R2 (entanglement)
  tiers.py               alert, warning or no output for each frame
  labels.py              ground truth (YOLO .txt labels or label .cache) and detections
  metrics.py             IoU, Wilson intervals and image-level hazard counts
  coverage.py            share of each object box that receives events
scripts/
  convert_dataset.py     RGB dataset -> event-frame dataset (optionally with turbidity)
  train_detector.py      train YOLOv12s on RGB images or fine-tune it on event frames
  predict.py             detections to JSON, and mean average precision
  evaluate_alerts.py     image-level alerts, recall and false alerts
  compare_rgb_and_baselines.py  RGB versus event detector, and a detection-only baseline
  warning_tier_summary.py  share of hazard frames in each output tier
  turbidity_stress_test.py degrade, convert, detect and sort frames at each turbidity level
  image_statistics.py    image contrast and the turbidity levels derived from it
  threshold_coverage.py  share of hazard objects that receive events at each threshold
  ground_truth_hazards.py  hazards in the ground truth of each split
  detect_hazards.py      the whole method on one image
data/                    Ultralytics data files for the RGB datasets
results/
  detections/            saved detections of every experiment (compact JSON)
  training/              training logs of the RGB model and the event model
  turbidity_summary.json output tiers at every turbidity level
tests/                   unit tests
```

## Installation

```bash
git clone https://github.com/abhijitboruah/event-hazard-uw.git
cd event-hazard-uw
pip install -r requirements.txt
python -m pytest tests          # optional
```

The hazard layer and the evaluation scripts need only NumPy, OpenCV, Pillow and PyYAML. Training and prediction also need [Ultralytics](https://github.com/ultralytics/ultralytics) and a GPU.

## Data

The experiments use two public datasets in YOLO format:

- **SeaCLEAR** (Đuraš et al., 2024, *Scientific Data* 11, 921, doi:10.1038/s41597-024-03759-2): 40 classes of marine litter, animals, plants and parts of the remotely operated vehicles (ROVs). The validation split has 1,722 images, of which 11 contain an entanglement hazard under the rules.
- **COU** (Mukherjee et al., 2025, arXiv:2502.20651): 24 classes of man-made objects, divers' equipment and vehicles. None of its images contains a hazard under the rules, so it serves as a control for false alerts.

Each dataset should be arranged as `images/<split>/*.jpg` and `labels/<split>/*.txt`. Set `path` in `data/seaclear.yaml` and `data/cou.yaml` to your copies.

## Method in brief

**Event conversion.** Each pixel keeps a reference log intensity and emits an event whenever the log intensity moves by its threshold from that reference. The thresholds are drawn per pixel as c + N(0, 0.03²). Motion comes from a small zero-mean camera shake over 12 sub-frames, so the accumulated frame stays aligned with the original boxes. ON counts are stored in the red channel, OFF counts in the blue channel and their sum in the green channel, each reaching full brightness at four events.

**Domain knowledge graph.** Each detector class is linked to one of four roles: ROV, flexible, large or diver gear. Two rules are defined over these roles:

- R1 obstruction: a large object ABOVE an ROV;
- R2 entanglement: a flexible object NEAR an ROV or diver gear.

NEAR holds when the gap between the box edges is at most one diagonal of the ROV box. ABOVE holds when the object centre is higher in the image and the boxes overlap horizontally.

**Output tiers.** With a presence threshold π:

- **alert**: a rule is matched and every node has a score s ≥ π;
- **warning**: no alert, but a weak hazard node (0.001 ≤ s < π) matches a rule with a partner that has s ≥ π. A weak box that duplicates a confident box of the same class (IoU ≥ 0.5) is not counted;
- **no output**: neither.

## Settings used in the paper

| Setting | Value |
|---|---|
| Contrast threshold c | 0.10 (an 11% change in brightness) |
| Pixel threshold spread | N(0, 0.03²) |
| Sub-frames, shake amplitude, rotation | 12, 2 pixels, 0.6° |
| Encoding scale | 4 events |
| Detector | YOLOv12s, fine-tuned from the RGB model for 60 epochs (patience 15), image size 640, batch 16, colour augmentation off |
| Lowest saved score | 0.001 |
| NEAR distance δ, ABOVE overlap ω | 1 ROV diagonal, 0 |
| Presence thresholds π | 0.25 and 0.02 |

## Reproducing the results

### Without a GPU, from the saved detections

The files in `results/detections/` hold the detections of every experiment. Only the SeaCLEAR validation labels are needed.

```bash
LAB=/path/to/seaclear_yolo/labels/val
IMG=/path/to/seaclear_yolo/images/val
D=results/detections

# Hazard alerts of the event model (7 of 11 at pi = 0.25 with no false alert)
python scripts/evaluate_alerts.py --labels $LAB --images $IMG --detections $D/event_c0.10_a2.json --details

# Sensitivity to the conversion settings, and the RGB model applied to event frames
python scripts/evaluate_alerts.py --labels $LAB --images $IMG \
    --detections $D/event_c0.10_a1.json $D/event_c0.10_a4.json $D/event_c0.15_a2.json \
                 $D/event_c0.22_a2.json $D/rgb_model_on_event_c0.10_a2.json

# Warning tier under turbidity (alerts on 24 of 44 hazard cases, alerts or warnings on 33 of 44)
python scripts/warning_tier_summary.py --labels $LAB --images $IMG --clear $D/event_c0.10_a2.json \
    --turbid $D/event_turbidity_p25.json $D/event_turbidity_p10.json \
             $D/event_turbidity_p5.json $D/event_turbidity_p1.json
```

```bash
# RGB detector versus event detector under turbidity, and the detection-only baseline
# (RGB detections: 10 of 11 hazards with 0 false alerts for the hazard layer, against 624 false alerts for detection only)
python scripts/compare_rgb_and_baselines.py --labels $LAB --images $IMG
```

The file names give the settings: `c0.10_a2` means a contrast threshold of 0.10 and a shake amplitude of 2 pixels, and `turbidity_p10` means the turbidity level matched to the 10th percentile of image contrast. Files that start with `rgb_model_` hold the detections of the RGB model on RGB images; they keep the role classes of every frame, because the detection-only baseline also needs frames without a vehicle.

### From the images

```bash
SC=/path/to/seaclear_yolo

# 1. Event frames of the training and validation splits
python scripts/convert_dataset.py --src $SC --dst data/seaclear_events --dataset seaclear

# 2. Fine-tune YOLOv12s on the event frames, starting from a YOLOv12s model trained on the RGB images
python scripts/train_detector.py --data data/seaclear_events/data.yaml \
    --weights runs/yolov12s_rgb/weights/best.pt --epochs 60 --patience 15 --name yolov12s_events

# 3. Detections on the validation event frames, with mean average precision
python scripts/predict.py --weights runs/yolov12s_events/weights/best.pt \
    --images data/seaclear_events/images/val --out results/new/event_c0.10_a2.json \
    --val-data data/seaclear_events/data.yaml

# 4. Hazard alerts
python scripts/evaluate_alerts.py --labels $SC/labels/val --images $SC/images/val \
    --detections results/new/event_c0.10_a2_compact.json --details

# 5. Sensitivity: convert the validation split with other settings and predict again
python scripts/convert_dataset.py --src $SC --dst data/val_c0.15 --splits val --c 0.15

# 6. Turbidity stress test
python scripts/image_statistics.py --images $SC/images/val --out results/new/turbidity_levels.json
python scripts/turbidity_stress_test.py --images $SC/images/val --labels $SC/labels/val \
    --weights runs/yolov12s_events/weights/best.pt --levels results/new/turbidity_levels.json \
    --clear-detections results/new/event_c0.10_a2.json --out-dir results/new/turbidity

# 7. Choice of the contrast threshold: share of hazard objects that receive events
python scripts/threshold_coverage.py --labels $SC/labels/val --images $SC/images/val \
    --out results/new/threshold_coverage.json
```

The RGB model used as the starting point can be trained with `scripts/train_detector.py` and `data/seaclear.yaml` (see the help text of the script).

To see the method on a single image:

```bash
python scripts/detect_hazards.py --weights runs/yolov12s_events/weights/best.pt \
    --image $SC/images/val/3897.jpg --save-frame 3897_events.png
```

## Notes

- The shake and the pixel thresholds are seeded by the image number, so the same image always gives the same event frame. For file names that are not numbers, the seed is a CRC32 checksum of the name.
- The event frames are computed from RGB images, so they cannot contain more information than those images, and in the simulated turbidity test the RGB detector kept more alerts than the event detector. The physical advantages of an event sensor (high dynamic range, low latency, response to motion) require recordings from a real event camera.
- The event model is trained on simulated events without sensor noise. A model trained at one contrast threshold should be applied only to frames converted at the same threshold.
- Ultralytics is distributed under the AGPL-3.0 licence, which applies to its own code.

## Citation

A citation will be added when the paper is published.

## Licence

The code in this repository is released under the MIT licence. See [LICENSE](LICENSE).

## Contact

Abhijit Boruah, Department of Computer Science and Engineering, DUIET, Dibrugarh University, India (abhijit.boruah@dibru.ac.in).
