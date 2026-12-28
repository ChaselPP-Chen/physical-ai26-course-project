"""Summarize the official cup-stacking experiment. Run from the course fork."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import tempfile
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from data_verification import compare_store, ingest_dataset, verify_store
from data_verification.grid import lattice_index
from data_verification.rollout_log import read_rollout_log


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root):
    """Offline geometric proxy on every recorded frame, independent of controller outcomes."""
    cols = ["episode_index", "frame_index", "object_position.blue_cup", "object_position.pink_cup"]
    table = pq.read_table(root / "data", columns=cols).sort_by([(k, "ascending") for k in cols[:2]])
    ep = table[cols[0]].to_numpy()
    frame = table[cols[1]].to_numpy()
    blue, pink = (np.asarray(table[k].to_pylist(), dtype=np.float32) for k in cols[2:])
    require(len(ep) and np.isfinite(blue).all() and np.isfinite(pink).all(),
            f"{root}: no frames or nonfinite cup coordinates")
    dx, dy, dz = (blue - pink).T
    match = (np.abs(dx) <= .02) & (np.abs(dy) <= .02) & (dz >= .08) & (dz <= .10)
    cases = []
    for idx, start, count in zip(*np.unique(ep, return_index=True, return_counts=True)):
        sl = slice(start, start + count)
        require(np.array_equal(frame[sl], np.arange(count)), f"{root}: bad frames for episode {idx}")
        hits = np.flatnonzero(match[sl])
        cases.append(dict(episode=int(idx), frames=int(count), first_hit=int(hits[0]) if hits.size else None,
                          final_hit=bool(match[start + count - 1])))
    meta = load(root / "meta" / "info.json")
    require(len(cases) == meta.get("total_episodes", len(cases)) and len(ep) == meta.get("total_frames", len(ep)),
            f"{root}: inconsistent metadata")
    return dict(episodes=len(cases), frames=len(ep), ever=sum(c["first_hit"] is not None for c in cases),
                final=sum(c["final_hit"] for c in cases), by_episode=cases)


def rate(k, n):
    """Wilson score interval. Empty strata have no point estimate or interval."""
    result = {"successes": k, "trials": n, "rate": None, "wilson95": None}
    if n:
        z = 1.959963984540054
        p = k / n
        center = (k + z**2 / 2) / (n + z**2)
        half = z * math.sqrt(n * p * (1 - p) + z**2 / 4) / (n + z**2)
        result.update(rate=p, wilson95=[0.0 if k == 0 else center - half,
                                        1.0 if k == n else center + half])
    return result


def parse_loss(path, freq=None, steps=None):
    # LeRobot 0.4.4's format_big_number rounds 1000..1499 to the SAME label, 1K.
    # Reconstruct update numbers only when *every* displayed label is consistent.
    rows = []
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fp:
            rows = [(int(r["step"]), float(r["loss"])) for r in csv.DictReader(fp)]
    else:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            m = re.search(r"\bstep:\s*(\d+(?:\.\d+)?)([KMBTQ]?)\b.*?\bloss:\s*(\S+)", line)
            if not m:
                continue
            label, suffix, loss = m.groups()
            if suffix:
                require(freq and freq > 0, f"{path}: rounded steps require --log-freq or train_config.json")
                step = (len(rows) + 1) * freq
                divisor = 1000 ** ("KMBTQ".index(suffix) + 1)
                require(divisor <= step < 1000 * divisor and
                        round(step / divisor, len(label.partition('.')[2])) == float(label),
                        f"{path}: inconsistent label {label}{suffix} at update {step}. Use exact step,loss CSV.")
            else:
                step = int(label)
                require(not freq or step == (len(rows) + 1) * freq,
                        f"{path}: log skips or repeats updates. Use an exact step,loss CSV.")
            rows.append((step, float(loss)))
    require(rows, f"{path}: no training loss samples. Provide an exact step,loss CSV.")
    require(all(math.isfinite(y) for _, y in rows), f"{path}: nonfinite loss")
    require(all(a[0] < b[0] for a, b in zip(rows, rows[1:])), f"{path}: steps must increase")
    if steps and freq and path.suffix.lower() != ".csv":
        require(len(rows) == steps // freq, f"{path}: expected {steps // freq} log records, got {len(rows)}")
    return rows


def reports(folder, dataset, spec, log):
    """Recompute from Parquet in isolation, or consume portable store.py reports."""
    if dataset is None:
        check, = load(folder / "verify.json")["checks"]
        compare, = load(folder / "compare.json")["comparisons"]
        return check, compare, load(folder / "info.json")
    with tempfile.TemporaryDirectory() as temp:
        store, data = ingest_dataset(dataset, Path(temp))
        check, = verify_store(store, [spec]).checks
        result = compare_store(store, [spec], [log], write=False)
        require(result.comparisons, f"{log}: {result.checks}")
        compare, = result.comparisons
        meta = load(dataset / "meta" / "info.json")
        frames = sum(data.frame_counts.values())
        require(meta.get("total_frames", frames) == frames, f"{dataset}: Parquet/metadata frame mismatch")
        return check.to_dict(), compare.to_dict(), dict(meta, total_frames=frames)


def placement(position, table):
    """Match course decimal precision, internal cell edges and closed upper edge."""
    counts = table["counts"]
    nx, ny = len(counts[0]), len(counts)

    def index(v, bounds, n):
        lo, hi = map(lambda x: Decimal(str(x)), bounds)
        return lattice_index(Decimal(str(round(v, 6))), lo, hi, n)

    i = index(position[0], table["x_range"], nx)
    j = index(position[1], table["y_range"], ny)
    count = counts[j][i] if 0 <= i < nx and 0 <= j < ny else None
    return i, j, count, count is not None and count >= table["min_episodes_per_cell"]


def by_group(rows, inside):
    return {k: rate(sum(rows[i].succeeded for i in idx), len(idx))
            for k, idx in [("overall", set(rows)), ("inside", inside), ("outside", set(rows) - inside)]}


def analyze(label, args):
    folder = args.evidence / label
    dataset = getattr(args, "dataset_" + label.lower())
    rollout = getattr(args, "rollout_" + label.lower()) or folder / "rollout.jsonl"
    train = getattr(args, "train_" + label.lower()) or folder / "train.log"
    config_file = folder / "train_config.json"
    config = load(config_file) if config_file.exists() and train == folder / "train.log" else {}
    losses = parse_loss(train, args.log_freq or config.get("log_freq"), config.get("steps"))
    log = read_rollout_log(rollout)
    runs = {r.index: r for r in log.finished_runs}
    require(runs, f"{label}: no completed episodes")
    check, compare, meta = reports(folder, dataset, args.spec, rollout)
    require(not check["errors"] and not compare["errors"],
            f"{label}: verification error {check['errors'] or compare['errors']}")
    require(compare["seed"] == log.header.get("seed") and compare["eval_file"] == log.header.get("eval_file")
            and (compare["runs"], compare["successes"], compare["aborted"]) ==
            (len(runs), log.successes, log.aborted), f"{label}: rollout and compare results disagree")
    saved = check["num_episodes"]
    require(saved > 0 and saved == meta.get("total_episodes", saved), f"{label}: saved episode count mismatch")
    axis, = check["axes"]
    tables = {x["object_name"]: x for x in axis["coverage"]}
    require(set(tables) == {"blue_cup", "pink_cup"}, f"{label}: both cup requirements are needed")
    for table in tables.values():
        cells = [n for row in table["counts"] for n in row]
        table.update(cells_total=len(cells), cells_covered=sum(n >= table["min_episodes_per_cell"] for n in cells),
                     episodes_outside_area=saved - sum(cells))
    inside = set()
    csv_rows = []
    for i, r in sorted(runs.items()):
        row = dict(condition=label, episode=i, status=r.status)
        for name in sorted(tables):
            pos = r.object_positions[name]
            col, line, n, ok = placement(pos, tables[name])
            row.update({name + "_" + key: value for key, value in
                        zip(["x", "y", "i", "j", "examples", "covered"], [*pos[:2], col, line, n, ok])})
        row["inside"] = all(row[name + "_covered"] for name in tables)
        if row["inside"]:
            inside.add(i)
        csv_rows.append(row)
    require(inside == set(compare["inside_runs"]) and
            sum(runs[i].succeeded for i in inside) == compare["successes_in_distribution"],
            f"{label}: positions or statuses disagree with the supplied coverage reports")
    summary = dict(saved_episodes=saved, frames=meta["total_frames"], fps=meta["fps"],
                   coverage_passed=check["passed"], objects=tables, aborted=log.aborted,
                   own_strata=by_group(runs, inside), rollout_header=log.header,
                   loss=dict(samples=len(losses), first=losses[0], last=losses[-1],
                             minimum=min(losses, key=lambda x: x[1])),
                   uncovered_targets=compare["axes"][0].get("to_fill", []),
                   source="fresh Parquet verification" if dataset else "exported course verification files")
    quality_path = folder / "demo_quality.json"
    if dataset is not None:
        quality = audit(dataset)
    elif quality_path.exists():
        quality = load(quality_path)
    else:
        quality = None
    if quality:
        require((quality["episodes"], quality["frames"]) == (saved, meta["total_frames"]),
                f"{label}: offline audit and recorded dataset counts disagree")
        summary["offline_geometry"] = quality
    return summary, runs, inside, losses, csv_rows


def paired(summary, runs, baseline):
    """Require matched initial conditions, then freeze A's coverage for both policies."""
    a, b = (summary[key]["rollout_header"] for key in "AB")
    checks = ["seed", "eval_sha256", "task", "num_envs", "episode_length_s", "robot_base", "fixed_objects"]
    issues = [key for key in checks if a.get(key) is None or a.get(key) != b.get(key)]
    left, right = runs["A"], runs["B"]
    if left.keys() != right.keys():
        issues.append("completed episode IDs")
    for i in sorted(left.keys() & right.keys()):
        r, s = left[i], right[i]
        if (r.factors != s.factors or not r.lighting or not r.instruction or
                r.instruction != s.instruction):
            issues.append(f"initial conditions or instruction at episode {i}")
    if issues:
        return {"matched": False, "issues": issues}
    result = {"matched": True}
    for group, ids in [("overall", set(left)), ("inside", baseline), ("outside", set(left) - baseline)]:
        gains = sum(not left[i].succeeded and right[i].succeeded for i in ids)
        losses = sum(left[i].succeeded and not right[i].succeeded for i in ids)
        result[group] = {k: rate(sum(rs[i].succeeded for i in ids), len(ids)) for k, rs in runs.items()}
        result[group].update(gains=gains, losses=losses,
                             change_pp=(gains - losses) * 100 / len(ids) if ids else None)
    return result


def plot(out, result, losses):
    colors = {"A": "#235291", "B": "#067869"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#adbfc9", "text.color": "#163044",
                         "xtick.color": "#395366", "ytick.color": "#395366", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.7, 3.8), layout="constrained")
    for key, points in losses.items():
        ax.plot(*zip(*points), label=f"Condition {key}", color=colors[key], lw=1.7,
                marker="o" if len(points) < 15 else None, ms=4)
    ax.set(xlabel="Optimizer update", ylabel="Training loss per log interval")
    ax.set_title("ACT training loss", loc="left", weight="bold", pad=12)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(out / "loss.png", dpi=220)
    plt.close(fig)

    frozen = result.get("paired_on_A", {})
    keys = list(losses)
    fig, axes = plt.subplots(1, 2 if frozen.get("matched") else 1, squeeze=False,
                             figsize=(9.6 if frozen.get("matched") else 5.5, 4.0), layout="constrained")
    for panel, ax in enumerate(axes[0]):
        for row, group in enumerate(["overall", "inside", "outside"]):
            for p, key in enumerate(keys):
                y = 2 - row + (len(keys) - 1 - 2 * p) * 0.16
                stats = frozen[group][key] if panel else result[key]["own_strata"][group]
                k, n = stats["successes"], stats["trials"]
                if n:
                    low, high = stats["wilson95"]
                    ax.hlines(y, low, high, color=colors[key], linewidth=2)
                    ax.plot(stats["rate"], y, color=colors[key], marker="o", ms=6)
                ax.text(1.06, y, f"{key}  {k}/{n}" if n else f"{key}  N/A",
                        va="center", color=colors[key], fontsize=9)
        ax.set(xlim=(-.03, 1.46), ylim=(-.45, 2.45), xlabel="Success rate")
        ax.set_yticks([0, 1, 2], ["Outside", "Inside", "All"])
        ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title("Fixed A coverage" if panel else "Each dataset's coverage", loc="left", weight="bold")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Completed trials and 95% Wilson intervals", weight="bold")
    fig.savefig(out / "success.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("outputs/cup_study"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("object_pose.ttl"))
    parser.add_argument("--only-a", action="store_true")
    parser.add_argument("--audit", type=Path, help="Only compute recorded-frame geometry for this dataset")
    parser.add_argument("--log-freq", type=int, help="Log interval for uninterrupted LeRobot console logs")
    for tag in "ab":
        parser.add_argument("--dataset-" + tag, type=Path, help="Recompute with this local LeRobot v3 root")
        parser.add_argument("--rollout-" + tag, type=Path, help="Official rollout JSONL")
        parser.add_argument("--train-" + tag, type=Path, help="Training log or step,loss CSV")
    args = parser.parse_args()
    if args.audit:
        out = args.out or args.evidence
        quality = audit(args.audit)
        out.mkdir(parents=True, exist_ok=True)
        (out / "demo_quality.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
        print(f"Recorded geometry across {quality['episodes']} demonstrations: "
              f"{quality['ever']} ever met the criterion, {quality['final']} ended within it.")
        return
    labels = "A" if args.only_a else "AB"
    out = args.out or args.evidence / ("analysis_A" if args.only_a else "analysis")
    result, runs, inside, losses, trials = {}, {}, {}, {}, []
    for key in labels:
        result[key], runs[key], inside[key], losses[key], records = analyze(key, args)
        trials.extend(records)
        line = result[key]["own_strata"]["overall"]
        print(f"{key}  {result[key]['saved_episodes']} saved demonstrations, "
              f"{line['successes']}/{line['trials']} successful rollouts, {result[key]['aborted']} aborted")
    if labels == "AB":
        paired_result = paired(result, runs, inside["A"])
        result["paired_on_A"] = paired_result
        if paired_result["matched"]:
            for row in trials:
                row["inside_A"] = row["episode"] in inside["A"]
            print(f"Matched B minus A = {paired_result['overall']['change_pp']:+.2f} percentage points")
        else:
            print("WARNING  No paired estimate. Check", ", ".join(paired_result["issues"][:4]))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    with (out / "loss.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["condition", "step", "loss"])
        writer.writerows((key, step, loss) for key in labels for step, loss in losses[key])
    plot(out, result, losses)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Analysis saved in {out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"Cannot analyze the supplied evidence: {exc}") from exc
