"""Turbidity model and image statistics.

Turbidity follows a simplified image formation model,

    I' = t * I + (1 - t) * B,

where I is the original image, t in (0, 1] is the transmission and B is the colour of the
water. B is estimated for each image from the brightest pixels of its dark channel over the
blue and green channels, because red light is absorbed quickly in water and would bias the
estimate.

The levels of t are not chosen freely. Each level is the ratio of a low percentile of the
root-mean-square (RMS) contrast of the real images to their median contrast, so a degraded
image has a contrast that already occurs in the dataset.
"""
import cv2
import numpy as np


def rms_contrast(img_bgr):
    """Standard deviation of the grey-level image, with values in [0, 1]."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return float(g.std())


def water_colour(img_bgr, frac=0.001, patch=15):
    """Mean colour (BGR, in [0, 1]) of the brightest pixels of the blue-green dark channel."""
    f = img_bgr.astype(np.float32) / 255.0
    dark = cv2.erode(f[..., :2].min(axis=2), np.ones((patch, patch), np.uint8))
    n = max(1, int(frac * dark.size))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    return f.reshape(-1, 3)[idx].mean(axis=0)


def turbidity(img_bgr, t):
    """Blend the image with its own water colour at transmission t."""
    b = water_colour(img_bgr)
    f = img_bgr.astype(np.float32) / 255.0
    out = f * t + b[None, None, :] * (1.0 - t)
    return (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def levels_from_percentiles(values, percentiles=(25, 10, 5, 1)):
    """Ratio of each low percentile of `values` to their median, as {percentile: level}."""
    v = np.asarray(values, float)
    med = np.median(v)
    return {int(p): float(np.percentile(v, p) / med) for p in percentiles}


# ---------- uniform change of brightness ----------
def srgb_to_linear(img_bgr):
    x = img_bgr.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (y * 255.0 + 0.5).astype(np.uint8)


def brightness_gain(img_bgr, g):
    """Scale the linear intensity by g. Used to check that a uniform drop in brightness hardly
    changes an event frame, because the logarithmic pixel response cancels a uniform gain."""
    return linear_to_srgb(srgb_to_linear(img_bgr) * g)
