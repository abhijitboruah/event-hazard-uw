"""Conversion of still RGB images into event frames.

Pixel model
-----------
Each pixel keeps a reference log intensity R. When the current log intensity L differs
from R by at least the threshold c_ij of that pixel, the pixel emits floor(|L - R| / c_ij)
events of the matching polarity, and R moves by the same number of thresholds. Small
changes therefore add up over several sub-frames until they produce an event, as in a
real event sensor and in event-camera simulators such as v2e.

The thresholds are drawn once per image as c_ij = c + N(0, sigma^2), clipped at 0.01,
which reproduces the pixel-to-pixel variation of real sensors. Sensor noise events are
not modelled.

Motion
------
A still image has no motion, so a small camera shake is applied over k sub-frames: a smooth
translation of amplitude amp_px in each direction and a rotation of up to rot_deg degrees.
The shake has zero mean and returns to the start, so the accumulated event frame stays
aligned with the original image and every bounding box remains valid.

Encoding
--------
ON counts go to the red channel, OFF counts to the blue channel and their sum to the
green channel. Each channel reaches full brightness at `cap` events (2 * cap for green),
so the scale is the same for every image and a pixel with a single event is visible.
"""
import zlib

import cv2
import numpy as np

# Settings used in the paper.
C = 0.10          # contrast threshold (log units), an 11% change in brightness
SIGMA = 0.03      # spread of the pixel thresholds
K = 12            # sub-frames
AMP_PX = 2.0      # shake amplitude in pixels
ROT_DEG = 0.6     # shake rotation in degrees
CAP = 4           # events that give full brightness in the encoding
EPS = 0.1         # offset of the log intensity


def seed_from_name(stem):
    """Seed for an image: its number when the file name is a number, else a CRC32 of the name.
    The same image therefore always receives the same shake and thresholds."""
    return int(stem) if stem.isdigit() else zlib.crc32(stem.encode("utf-8"))


def log_intensity(gray01, eps=EPS):
    """L = ln((1 - eps) * I + eps). The offset limits the effect of noise in dark regions."""
    return np.log(np.clip(gray01, 0.0, 1.0) * (1.0 - eps) + eps)


def shake_frames(gray01, k=K, amp_px=AMP_PX, rot_deg=ROT_DEG, seed=0):
    """k sub-frames of a zero-mean shake (translation plus a small rotation)."""
    rng = np.random.default_rng(seed)
    h, w = gray01.shape
    px, py, pr = rng.uniform(0, 2 * np.pi, size=3)
    frames = []
    for i in range(k):
        t = i / max(k - 1, 1)
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rot_deg * np.sin(2 * np.pi * t + pr), 1.0)
        m[0, 2] += amp_px * np.sin(2 * np.pi * t + px)
        m[1, 2] += amp_px * np.sin(2 * np.pi * t + py)
        frames.append(cv2.warpAffine(gray01, m, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT101))
    return frames


def pixel_model(frames, c=C, sigma=SIGMA, seed=0):
    """Reference pixel model. Returns the ON and OFF event counts of every pixel (int32)."""
    rng = np.random.default_rng(seed + 7919)
    cij = np.maximum(c + rng.normal(0.0, sigma, frames[0].shape), 0.01).astype(np.float32)
    ref = log_intensity(frames[0])
    on = np.zeros(frames[0].shape, np.int32)
    off = np.zeros_like(on)
    for f in frames[1:]:
        d = log_intensity(f) - ref
        n_on = np.floor(np.maximum(d, 0) / cij).astype(np.int32)
        n_off = np.floor(np.maximum(-d, 0) / cij).astype(np.int32)
        on += n_on
        off += n_off
        ref = ref + (n_on - n_off) * cij
    return on, off


def encode(on, off, cap=CAP):
    """Three-channel event frame in BGR order: B = OFF, G = ON + OFF, R = ON, on a fixed scale."""
    on = on.astype(np.float32)
    off = off.astype(np.float32)
    r = np.clip(on / cap, 0, 1) * 255
    b = np.clip(off / cap, 0, 1) * 255
    g = np.clip((on + off) / (2 * cap), 0, 1) * 255
    return np.stack([b, g, r], -1).astype(np.uint8)


def convert(img_bgr, c=C, k=K, amp_px=AMP_PX, rot_deg=ROT_DEG, sigma=SIGMA, seed=0):
    """ON and OFF counts for one BGR image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    frames = shake_frames(gray, k, amp_px, rot_deg, seed)
    return pixel_model(frames, c, sigma, seed)


def event_frame(img_bgr, c=C, k=K, amp_px=AMP_PX, rot_deg=ROT_DEG, sigma=SIGMA, cap=CAP, seed=0):
    """Encoded event frame for one BGR image, ready to be saved or passed to the detector."""
    on, off = convert(img_bgr, c, k, amp_px, rot_deg, sigma, seed)
    return encode(on, off, cap)
