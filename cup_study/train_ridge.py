"""Fit a camera-conditioned imitation policy to the B LeRobot v3 dataset.

Only RGB and demonstrated actions enter the regression. Offline diagnostics
measure commanded hand XY discrepancies, not end effector tracking in physics.
"""
import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from safetensors.numpy import save_file

from ridge_policy import basis, demo_features


CAMERA = "observation.images.wrist"
LINK_OFFSETS = ((0, 0, .333), (0, 0, 0), (0, -.316, 0), (.0825, 0, 0),
                (-.0825, .384, 0), (0, 0, 0), (.088, 0, 0))
LINK_TWISTS = np.array([0, -1, 1, 1, -1, 1, 1]) * np.pi / 2
cv2.setNumThreads(1)


def rotation(angle, z_axis):
    c, s = np.cos(angle), np.sin(angle)
    if z_axis:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def hand_xy(q):
    """Panda hand origin from the arm target, relative to its base, millimetres."""
    t = np.zeros(3)
    rot = rotation(np.pi/2, True)
    for a, twist, shift in zip(q, LINK_TWISTS, LINK_OFFSETS):
        t += rot @ shift
        rot = rot @ rotation(twist, False) @ rotation(a, True)
    return (t + rot @ [0, 0, .107])[:2] * 1000


def load(folder):
    key = f"videos/{CAMERA}/"
    meta = pq.read_table(folder / "meta/episodes", columns=[
        "episode_index", *(key + x for x in ("chunk_index", "file_index", "from_timestamp"))
    ]).sort_by("episode_index")
    rows = pq.read_table(folder / "data", columns=["episode_index", "frame_index", "action"])
    rows = rows.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    actions = np.asarray(rows["action"].to_pylist()).reshape(len(meta), 595, 8)
    assert np.array_equal(rows["episode_index"].to_numpy(), np.arange(len(meta)).repeat(595))
    assert np.array_equal(rows["frame_index"].to_numpy(), np.tile(np.arange(595), len(meta)))
    inputs = []
    for i, row in enumerate(meta.to_pylist()):
        assert row["episode_index"] == i
        path = folder / "videos" / CAMERA / (
            f"chunk-{row[key+'chunk_index']:03d}/file-{row[key+'file_index']:03d}.mp4")
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            stream.thread_count = 1
            start = round(row[key + "from_timestamp"] / stream.time_base)
            video.seek(start, stream=stream)
            frame = next(f for f in video.decode(stream) if f.pts >= start)
            assert frame.pts == start
            inputs.append(demo_features(frame.to_ndarray(format="rgb24")))
    return (*map(np.array, zip(*inputs)), actions)


def errors(feat, actions, quadratic, steps):
    """Refit standardization and regression for each held-out demonstration."""
    train, predictions = actions[:, steps, :7], []
    for i in range(len(feat)):
        idx = np.arange(len(feat)) != i
        f = (feat - feat[idx].mean(0)) / feat[idx].std(0).clip(min=1e-7)
        if quadratic:
            a, b = np.triu_indices(f.shape[1])
            f = np.c_[f, f[:, a]*f[:, b]]
        design = np.c_[np.ones(len(feat)), f]
        regularizer = .1 * np.eye(design.shape[1])
        regularizer[0, 0] = 0
        x = design[idx]
        hat = design[i] @ np.linalg.solve(x.T @ x + regularizer, x.T)
        predictions.append(np.einsum("i,ijk->jk", hat, train[idx]))
    xy = lambda q: np.array([hand_xy(j) for j in np.reshape(q, (-1, 7))])
    return np.linalg.norm(xy(predictions)-xy(train), axis=1).reshape(len(feat), -1)



def fit(folder, checkpoint):
    raw, x, areas, actions = load(folder)
    if not np.isfinite(x).all() or not np.isfinite(actions).all() or len(x) < 22:
        raise ValueError("Need at least 22 complete, finite demonstrations")
    steps = [234, 514]
    metrics = {}
    for f, group in ((raw, "raw"), (x, "corrected")):
        for quadratic in (False, True):
            name = group + ("_quadratic" if quadratic else "_linear")
            mm = errors(f, actions, quadratic, steps)
            metrics[name] = np.median(mm, axis=0).tolist()
    mu, sigma = x.mean(0), x.std(0).clip(min=1e-7)
    design = basis((x - mu) / sigma)
    reg = .1 * np.eye(design.shape[1])
    reg[0, 0] = 0
    y = actions.reshape(len(x), -1)
    w = np.linalg.solve(design.T @ design + reg, design.T @ y)
    diagnosis = dict(episodes=len(x), targets=list(actions.shape[1:]), features=design.shape[1],
                     area_min=areas.min(0).tolist(), area_max=areas.max(0).tolist(),
                     alpha=.1, command_indices=steps, loo_median_horizontal_mm=metrics,
                     train_mae_rad=float(np.mean(abs((design @ w - y).reshape(actions.shape)[:, :, :7]))))
    print(json.dumps(diagnosis, indent=2))
    if checkpoint is None:
        return
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    report = checkpoint.with_suffix(".json")
    if checkpoint.exists() or report.exists():
        raise FileExistsError("Refusing to replace a trained model or its metrics")
    params = dict(mean=mu, std=sigma, weight=w.reshape(21, 595, 8),
                  pixel_scale=np.array([.952]), reset_origin=np.array([319.5, 239.5]),
                  record_origin=np.array([319.5, 242.0]))
    save_file(params, str(checkpoint), metadata={"architecture": "wrist_quadratic_ridge_v1"})
    report.write_text(json.dumps(diagnosis, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="Local LeRobot v3 directory")
    p.add_argument("--checkpoint", type=Path, help="Destination .safetensors file, omit for diagnostics")
    args = p.parse_args()
    fit(args.dataset, args.checkpoint)
