"""Compare the third controller against both ACT runs and the B training grid."""
import json
import os
import math
from pathlib import Path

from analyze import by_group, load, paired, read_rollout_log, reports, require
from diagnostics import summarize

base = Path("outputs/cup_study")


def main():
    folder = base / "C"
    log = folder / "rollout.jsonl"
    inputs = Path("datasets") / os.environ["HF_USER"] / "cup_study_cup_b"
    spec = Path(__file__).resolve().parent / "object_pose.ttl"
    check, compare, meta = reports(folder, inputs, spec, log)
    require(not check["errors"] and not compare["errors"] and compare["runs"] == 50
            and compare["aborted"] == 0, "Incomplete verification")
    require(json.loads(json.dumps(check["axes"])) == load(base/"B"/"verify.json")["checks"][0]["axes"],
            "Training coverage mismatch")
    logs = {k: read_rollout_log(base/k/"rollout.jsonl") for k in "ABC"}
    runs = {k: {r.index:r for r in value.finished_runs} for k,value in logs.items()}
    inside = set(compare["inside_runs"])
    summary = {"own_strata": by_group(runs["C"], inside), "episodes": meta["total_episodes"]}
    summary["diagnostics"] = summarize(folder)
    require(logs["C"].successes == compare["successes"]
            == summary["diagnostics"]["official"]["succeeded"], "Status mismatch")
    for k in "AB":
        grid = set(load(base/k/"compare.json")["comparisons"][0]["inside_runs"])
        records = {"A": runs[k], "B": runs["C"]}
        headers = {"A": {"rollout_header": logs[k].header}, "B": {"rollout_header": logs["C"].header}}
        result = paired(headers, records, grid)
        if result["matched"]:
            for group in ("overall", "inside", "outside"):
                item = result[group]
                m, n = item["gains"], item["losses"]
                item["two_sided"] = min(1., 2 * sum(math.comb(m+n, i) for i in range(min(m,n)+1)) / 2**(m+n))
                item["baseline"] = item.pop("A")
                item["C"] = item.pop("B")
        summary["compared_to_"+k] = result
    (folder / "compare.json").write_text(json.dumps(compare, indent=2), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["own_strata"])


if __name__ == "__main__":
    main()
