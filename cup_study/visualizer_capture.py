"""Export a headless figure from a genuine LeRobot 0.4.4 visualizer recording.

Run from the course root, in the general environment, after pipeline.py A viz:
    python cup_study/visualizer_capture.py A --episode 0
Reads only the Rerun .rrd that the official lerobot-dataset-viz command saved.
This produces an original data figure, not a screenshot of the viewer window.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from importlib.metadata import version

import numpy as np
from PIL import Image


def data_column(schema, entity, components):
    matches = []
    for column in schema.component_columns():
        path = column.entity_path.lstrip("/").replace(r"\.", ".")
        key = column.component.rsplit(":", 1)[-1].lower()
        if path == entity and key in components:
            matches.append(column)
    if len(matches) != 1:
        raise ValueError(f"Expected one recorded column for {entity}. Check the RRD schema.")
    return matches[0]


def decode(cell):
    """Read a single compressed Rerun EncodedImage blob or raw 640x480 RGB buffer."""
    value = cell.as_py()
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if value is None:
        raise ValueError("Missing camera image.")
    content = bytes(value)
    if len(content) == 640 * 480 * 3:
        return np.frombuffer(content, dtype=np.uint8).reshape(480, 640, 3)
    with Image.open(io.BytesIO(content)) as image:
        if image.size != (640, 480):
            raise ValueError(f"Unexpected camera resolution {image.size}.")
        return np.asarray(image.convert("RGB"))


def extract(rrd, episode):
    from rerun.dataframe import load_recording

    recording = load_recording(str(rrd))
    app = recording.application_id()
    if not app.endswith(f"/episode_{episode}"):
        raise ValueError(f"{app} is not the requested episode.")
    view = recording.view(index="frame_index", contents="/**")
    schema = view.schema()
    frame_col = next(col for col in schema.index_columns() if col.name == "frame_index")
    signals = [data_column(schema, f"{entity}/{i}", {"scalars"})
               for entity, dims in (("state", 9), ("action", 8)) for i in range(dims)]
    readings = view.select(frame_col, *signals).read_all()
    frames = np.asarray(readings.column(0).to_pylist())
    if len(frames) < 3 or not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("Frame indices are incomplete or do not begin at zero.")
    curves = np.column_stack([np.asarray(c.to_pylist(), dtype=float).reshape(-1)
                              for c in readings.columns[1:]])
    if curves.shape != (len(frames), 17) or not np.isfinite(curves).all():
        raise ValueError("Missing or nonfinite measured state or command.")
    chosen = [0, (len(frames) - 1) // 2, len(frames) - 1]
    cameras = [data_column(schema, f"observation.images.{name}", {"blob", "buffer"})
               for name in ("front", "wrist")]
    images = view.filter_index_values(np.asarray(chosen, dtype=np.int64)).select(frame_col, *cameras).read_all()
    if images.column(0).to_pylist() != chosen:
        raise ValueError("Image frame indices do not match the selected timeline.")
    rgb = [[decode(c[i]) for i in range(len(chosen))] for c in images.columns[1:]]
    return app, chosen, rgb, curves[:, :9], curves[:, 9:]


def draw(destination, condition, episode, fps, chosen, rgb, state, action):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, muted, teal, blue = "#132E40", "#486373", "#00695D", "#1D58A5"
    plt.rcParams.update({"font.size": 10.5, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#B7C8CE", "axes.linewidth": .7,
                         "xtick.major.size": 0, "ytick.major.size": 0})
    fig = plt.figure(figsize=(11.4, 8.8), dpi=180, facecolor="white")
    fig.text(.013, .957, f"Condition {condition}   /   Demonstration {episode}",
             size=14, weight="bold")
    fig.text(.988, .957, f"LeRobot visualizer export     {len(state):,} frames at {fps:g} Hz",
             color=muted, ha="right")
    for col, frame in enumerate(chosen):
        left, width = .052 + col * .316, .305
        fig.text(left + width / 2, .904, f"Frame {frame}   /   {frame / fps:.2f} s",
                 ha="center", weight="bold", size=11)
        for row, camera in enumerate(("Front", "Wrist")):
            top = .89 - row * .307
            height = width * (11.4 / 8.8) * (480 / 640)
            ax = fig.add_axes([left, top - height, width, height])
            ax.imshow(rgb[row][col])
            ax.axis("off")
            if col == 0:
                fig.text(.022, top - height / 2, camera, rotation=90,
                         va="center", ha="center", weight="bold", color=muted)
    joint = int(np.ptp(state[:, :7], axis=0).argmax())
    times = np.arange(len(state)) / fps
    arm = fig.add_axes([.060, .073, .417, .140])
    grip = fig.add_axes([.568, .073, .417, .140])
    arm.plot(times, state[:, joint], color=teal, lw=1.9, label="Measured")
    arm.plot(times, action[:, joint], color=blue, ls="--", lw=1.15, label="Target")
    gap = state[:, 7:9].sum(axis=1) * 1000
    grip.plot(times, gap, color=teal, lw=1.8, label="Measured")
    grip.fill_between(times, 0, 1, where=action[:, 7] < 0, step="post",
                      transform=grip.get_xaxis_transform(), color="#DDE6FA",
                      label="Close command", zorder=-2)
    grip.set_ylim(min(0, gap.min()) - 3, max(80, gap.max()) + 3)
    for ax, title in ((arm, f"Joint {joint + 1} (rad)"), (grip, "Finger gap (mm)")):
        ax.set_title(title, loc="left", pad=12, size=10.5, weight="bold")
        ax.set_xlim(0, times[-1])
        ax.set_xlabel("Time (s)", size=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(labelsize=9)
        ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.055), fontsize=9,
                  ncol=2, borderaxespad=0, frameon=False, columnspacing=1)
        ax.grid(axis="y", color="#D7E2E8", linewidth=.5)
        ax.set_axisbelow(True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return joint + 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=("A", "B"))
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--name-prefix", default="cup_study")
    p.add_argument("--rrd", type=Path, help="Specific recording in a pipeline viewer folder")
    p.add_argument("--out", type=Path, help="Destination directory for the PNG and provenance JSON")
    args = p.parse_args()
    if args.episode < 0 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", args.name_prefix):
        p.error("Expected a nonnegative episode and a simple run name.")
    viewer = Path("outputs") / args.name_prefix / args.condition / "viewer"
    if args.rrd:
        rrd = args.rrd
    else:
        found = list(viewer.glob(f"*_episode_{args.episode}.rrd"))
        if len(found) != 1:
            raise ValueError(f"Expected one recording in {viewer}. Run the pipeline viz stage first or set --rrd.")
        rrd = found[0]
    info = json.loads((rrd.parent.parent / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    if fps != 60 or args.episode >= int(info["total_episodes"]):
        raise ValueError("Unexpected recorder rate or episode number in info.json.")
    out = args.out or rrd.parent
    png, metadata = [out / f"episode_{args.episode}.{ext}" for ext in ("png", "json")]
    if png.exists() or metadata.exists():
        raise FileExistsError("Preserving existing figure. Choose a fresh --out directory.")
    app, chosen, rgb, state, action = extract(rrd, args.episode)
    if not app.endswith(f"/{args.name_prefix}_cup_{args.condition.lower()}/episode_{args.episode}"):
        raise ValueError("The recording belongs to another condition or experiment.")
    quality = rrd.parent.parent / "demo_quality.json"
    if quality.exists():
        entries = json.loads(quality.read_text(encoding="utf-8"))["by_episode"]
        expected, = [e["frames"] for e in entries if e["episode"] == args.episode]
        if len(state) != expected:
            raise ValueError("The visualizer recording is incomplete relative to the Parquet audit.")
    out.mkdir(parents=True, exist_ok=True)
    joint = draw(png, args.condition, args.episode, fps, chosen, rgb, state, action)
    with rrd.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    details = dict(source=rrd.name, application_id=app, recording_sha256=digest,
                   exporter="lerobot-dataset-viz", rerun_reader=version("rerun-sdk"),
                   frames=len(state), fps=fps, selected_frames=chosen, joint=joint,
                   joint_rule="Largest measured range over the seven arm joints",
                   gap_mm="1000 * (state[7] + state[8])", close="action[7] < 0")
    metadata.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(png)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Visualizer export failed: {error}")
