"""Summarize passive cup trajectories from one official single-environment rollout.

From the course root, run python ../run/diagnostics.py outputs/cup_study/A --plot
The official episode status comes exclusively from rollout.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


COLUMNS = "blue_x,blue_y,blue_z,pink_x,pink_y,pink_z"
EVENTS = ("lift", "aligned_while_lifted", "returned_low", "blue_below", "pink_shift", "pink_below")
METHOD = {
    "source": "Zero-based pre-action samples. The terminal post-action state is absent.",
    "baseline": "Per-coordinate median over samples 30 through 59. Events use samples 60 onward.",
    "lift": "Blue root rises at least 5 cm above its settled median z.",
    "aligned_while_lifted": "During a lift, blue and pink differ by at most 2 cm on each horizontal axis.",
    "returned_low": "After a lift, blue descends to at most 2 cm above its settled median z.",
    "blue_below": "Blue root falls at least 5 cm below its settled median z.",
    "pink_shift": "Pink XY displacement from its settled median reaches 2 cm in Euclidean distance.",
    "pink_below": "Pink root falls at least 5 cm below its settled median z.",
    "limits": "These overlapping motion events cannot establish grasp, release or contact. "
              "Only rollout.jsonl defines outcomes. Aborted and short trials are excluded from event counts.",
}


def describe(folder, record):
    index = record["episode"]
    status = record["status"]
    result = {"episode": index, "status": status}
    if status == "aborted":
        return dict(result, excluded="aborted")
    path = folder / "frames" / f"ep{index:03d}_positions.csv"
    with path.open(encoding="utf-8-sig") as stream:
        if stream.readline().strip() != COLUMNS:
            raise ValueError(f"{path} has unexpected columns")
        xyz = np.loadtxt(stream, delimiter=",", ndmin=2, comments=None)
    if len(xyz) == 0 or xyz.shape[1] != 6 or not np.isfinite(xyz).all():
        raise ValueError(f"{path} has missing or invalid coordinates")
    # The capture is in world coordinates. The log is relative to the environment
    # origin, so compare the inter-cup vector, which is translation invariant.
    positions = record["factors"]["object_position"]
    start = np.asarray([positions[name] for name in ("blue_cup", "pink_cup")], dtype=float)
    if start.shape != (2, 3) or not np.allclose(
            xyz[0, :3] - xyz[0, 3:], start[0] - start[1], rtol=0, atol=2e-6):
        raise ValueError(f"{path} disagrees with the initial cup positions in rollout.jsonl")
    result["samples"] = len(xyz)
    if len(xyz) <= 60:
        return dict(result, excluded="too_short")

    baseline = np.median(xyz[30:60], axis=0)
    x = xyz[60:]
    # CSV stores metres to seven decimal places. Retain half units for the
    # median while suppressing floating-point error at inclusive boundaries.
    delta = np.round(x - baseline, 8)
    height = delta[:, 2]
    lift = height >= .05
    xy_error = np.round(np.abs(x[:, :2] - x[:, 3:5]).max(axis=1), 8)
    pink_shift = np.linalg.norm(delta[:, 3:5], axis=1)
    events = {
        "lift": lift,
        "aligned_while_lifted": lift & (xy_error <= .02),
        "returned_low": np.maximum.accumulate(lift) & (height <= .02),
        "blue_below": height <= -.05,
        "pink_shift": pink_shift >= .02 - 1e-12,
        "pink_below": delta[:, 5] <= -.05,
    }
    result["first_sample"] = {name: int(mask.argmax()) + 60 if mask.any() else None
                              for name, mask in events.items()}
    result["peak_blue_rise_cm"] = round(float(height.max()) * 100, 3)
    result["min_lifted_xy_max_error_cm"] = round(float(xy_error[lift].min()) * 100, 3) if lift.any() else None
    result["max_pink_shift_cm"] = round(float(pink_shift.max()) * 100, 3)
    return result


def counts(rows):
    eligible = [r["first_sample"] for r in rows if "first_sample" in r]
    total = {name: sum(events[name] is not None for events in eligible) for name in EVENTS}
    return {"analyzed": len(eligible), "too_short": sum(r.get("excluded") == "too_short" for r in rows),
            "no_lift": len(eligible) - total["lift"],
            "lift_without_alignment": total["lift"] - total["aligned_while_lifted"], **total}


def summarize(folder):
    path = folder / "rollout.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if (len(records) < 2 or records[0].get("type") != "header"
            or records[0].get("version") != 1 or records[0].get("num_envs") != 1):
        raise ValueError(f"Expected a v1 single-environment log with episode records at {path}")
    statuses = ("succeeded", "failed", "aborted")
    rows = []
    for i, record in enumerate(records[1:]):
        if (record.get("type") != "episode" or record.get("episode") != i
                or record.get("status") not in statuses):
            raise ValueError(f"Missing, duplicate or invalid episode {i} in {path}")
        rows.append(describe(folder, record))
    return {"official": {status: sum(r["status"] == status for r in rows) for status in statuses},
            "overall": counts(rows), "failed": counts([r for r in rows if r["status"] == "failed"]),
            "method": METHOD, "episodes": rows}


def plot(folder, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    failed = report["failed"]
    n = failed["analyzed"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=.34, bottom=.19, top=.79, right=.93)
    fig.text(.035, .92, f"Blue cup motion in failed trials  ·  {folder.name}",
             weight="bold", size=15, color="#163044")
    fig.text(.035, .85, f"{n} of {report['official']['failed']} failures have samples after the settling window.",
             color="#395366", size=10)
    names = ["no_lift", "lift_without_alignment", "aligned_while_lifted",
             "returned_low", "pink_shift", "blue_below", "pink_below"]
    labels = ["No observed lift", "Lift without alignment", "Lift with alignment",
              "Blue returned low", "Pink shifted", "Blue below baseline", "Pink below baseline"]
    y = [7, 6, 5, 3, 2, 1, 0]
    bars = ax.barh(y, [failed[k] for k in names], height=.64, color=["#235291"] * 3 + ["#067869"] * 4)
    ax.bar_label(bars, padding=5, color="#163044")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(1, n) * 1.1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#395366")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.25)
    fig.text(.035, .05, "The first three groups are exclusive. The other events can overlap. "
             "All counts use pre-action positions.", size=9, color="#395366")
    fig.savefig(folder / "diagnostics.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("outputs/cup_study/A"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    report = summarize(args.folder)
    output = args.folder / "diagnostics.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        plot(args.folder, report)
    print(output, report["official"], "Failed trials", report["failed"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Cannot summarize trajectories. {exc}") from exc
