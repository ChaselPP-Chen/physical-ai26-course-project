"""Whole-trajectory behavioral cloning from one 640 x 480 reset wrist view."""
from pathlib import Path

import cv2
import numpy as np
from safetensors.numpy import load_file


def centers(rgb):
    """Find each cup using its largest connected region above the gripper."""
    if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3):
        raise ValueError("Wrist input must be a 480 x 640 RGB byte array")
    r, g, b = rgb[:340].astype(np.int16).transpose(2, 0, 1)
    uv, areas = [], []
    for region in ((b > r + 22) & (b > g + 10),
                   (r > g + 26) & (b > g + 22) & (r > b + 10)):
        n, _, boxes, points = cv2.connectedComponentsWithStats(region.astype(np.uint8))
        if n <= 1:
            raise ValueError("Cup not detected")
        j = 1 + boxes[1:, 4].argmax()
        uv.append(points[j])
        areas.append(int(boxes[j, 4]))
    return np.stack(uv), areas


def demo_features(rgb):
    """Estimate table roll at the first recorded frame after the recorder delay."""
    uv, areas = centers(rgb)
    r, _, b = rgb.astype(np.int16).transpose(2, 0, 1)
    edge = ((r-b)[312:382, 194:444] < 24).argmax(axis=0) + 312
    theta = np.arctan(np.polyfit(np.arange(194, 444) - 319.5, edge, 1)[0])
    c, s = np.cos(theta), np.sin(theta)
    pivot = np.array([319.5, 269.0])
    xy = (uv - pivot) @ np.array([[c, -s], [s, c]]) + pivot
    return uv.ravel(), np.r_[xy.ravel(), theta], areas


def basis(x):
    """Intercept, standardized inputs, squares and distinct products."""
    a, b = np.triu_indices(x.shape[1])
    return np.c_[np.ones(len(x)), x, x[:, a] * x[:, b]]


class RidgePolicy:
    def __init__(self, checkpoint):
        data = load_file(str(Path(checkpoint)))
        schema = {"mean": (5,), "std": (5,), "weight": (21, 595, 8),
                  "pixel_scale": (1,), "reset_origin": (2,), "record_origin": (2,)}
        if set(data) != set(schema) or any(data[k].shape != v or not np.isfinite(data[k]).all()
                                           for k, v in schema.items()):
            raise ValueError("Invalid ridge checkpoint")
        if np.any(data["std"] <= 0):
            raise ValueError("Invalid standard deviation")
        self.params = data
        self.reset()

    def reset(self):
        self.sequence = None
        self.t = 0

    def predict(self, rgb):
        uv, _ = centers(rgb)
        p = self.params
        # Reset precedes the recorder's first frame. Use the fixed-camera
        # correction and zero table roll. No simulator pose enters this model.
        corrected = (uv - p["reset_origin"]) * p["pixel_scale"] + p["record_origin"]
        x = (np.r_[corrected.ravel(), 0.] - p["mean"]) / p["std"]
        seq = np.einsum("i,ijk->jk", basis(x[None, :])[0], p["weight"])
        seq[:, 7] = np.where(seq[:, 7] < 0, -1., 1.)
        return seq.astype(np.float32)

    def act(self, wrist):
        if self.sequence is None:
            self.sequence = self.predict(wrist)
        action = self.sequence[min(self.t, len(self.sequence)-1)]
        self.t += 1
        return action.copy()
