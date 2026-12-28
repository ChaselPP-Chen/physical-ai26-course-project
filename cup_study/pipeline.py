#!/usr/bin/env python3
"""Individual cup stacking. Run from the course fork root, separately for A and B."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
POSE = HERE / "object_pose.ttl"
TASK = "HCIS-CupStacking-SingleArm-v0"
EVAL = Path("eval/cup_stacking_eval.py")
TASKS = Path("packages/simulator/src/simulator/tasks")
COLLECTION = TASKS / "cup_stacking/cup_stacking_env_cfg.py"
TEMPLATE = TASKS / "template/single_arm_franka_cfg.py"
STAGES = ("collect", "verify", "viz", "train", "rollout", "compare")


def check_source():
    # Course main 60e3e6e. Normalize newlines only when checking source files.
    expected = {
        EVAL: "5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf",
        COLLECTION: "cd1c8838088a391cd76d358deb9d6eeac79d512237a66e2052d45958149edada",
    }
    for file, digest in expected.items():
        if hashlib.sha256(file.read_text(encoding="utf-8").encode()).hexdigest() != digest:
            raise ValueError(f"{file} differs from 60e3e6e. Check the reset ranges and scoring rules.")
    if "self.num_rerenders_on_reset = 5" not in TEMPLATE.read_text(encoding="utf-8"):
        raise ValueError("Missing shared five-render reset fix. Check the course revision.")
    if not POSE.is_file() or '"TODO"' in POSE.read_text(encoding="utf-8"):
        raise ValueError("Missing or unfinished object_pose.ttl.")


def validate_rollout(path, checkpoint, rounds=50):
    header, *episodes = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if (header.get("type") != "header" or header.get("num_envs") != 1
            or header.get("seed") != 42 or header.get("episode_length_s") != 20
            or Path(header["checkpoint"]).resolve() != checkpoint.resolve()
            or header.get("eval_sha256") != hashlib.sha256(EVAL.read_bytes()).hexdigest()):
        raise ValueError("Checkpoint, evaluation source, seed or timing mismatch.")
    if [e.get("episode") for e in episodes] != list(range(rounds)) or any(
        e.get("status") not in ("succeeded", "failed") for e in episodes
    ):
        raise ValueError(f"Expected {rounds} ordered, completed trials. Do not count aborted trials as failures.")


def validate_result(path, stage, returncode, rounds=50):
    data = json.loads(path.read_text(encoding="utf-8"))
    checks = data["checks"]
    comparisons = data["comparisons"]
    if stage == "verify" and (len(checks) != 1 or checks[0]["errors"] or not checks[0]["axes"]):
        raise ValueError(f"{stage} could not verify the dataset. See {path}.")
    if stage == "compare" and (checks or len(comparisons) != 1 or comparisons[0]["errors"]
            or not comparisons[0]["axes"]
            or comparisons[0]["runs"] != rounds or comparisons[0]["aborted"] != 0):
        raise ValueError(f"Invalid rollout comparison. See {path}.")
    if stage == "verify" and returncode == 1 and checks[0]["violations"]:
        print("Coverage violations recorded. Keep the findings for analysis.")
    elif returncode or not data["passed"]:
        raise ValueError(f"{stage} failed. See {path}.")


def valid_name(value):
    """One portable path component, safe on both Linux and Windows."""
    return (bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", value))
            and not value.endswith(".")
            and not re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", value.split(".")[0], re.I))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition", choices=("A", "B"))
    p.add_argument("stage", choices=(*STAGES, "all"))
    p.add_argument("--episode", type=int, default=0, help="Saved demonstration index for the LeRobot visualizer")
    p.add_argument("--attempts", type=int, default=100)
    p.add_argument("--collect-envs", type=int, default=1, help="Parallel state-machine environments per round")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--name-prefix", default="cup_study", help="Separate datasets, jobs and evidence, e.g. pilot01")
    p.add_argument("--skip-viz", action="store_true", help="Skip Rerun export during 'all' (e.g. for a pilot)")
    p.add_argument("--dry-run", action="store_true", help="Check source, then list commands without running them")
    args = p.parse_args()
    if args.episode < 0:
        p.error("An episode index must be nonnegative.")
    if min(args.attempts, args.steps, args.batch_size, args.rounds) < 1:
        p.error("Attempts, steps, batch size and rollout rounds must all be positive.")
    if args.collect_envs < 1 or args.attempts % args.collect_envs:
        p.error("Use a positive collection environment count that divides the number of attempts.")
    if not valid_name(args.name_prefix) or args.name_prefix.lower() in ("train", "rollout"):
        p.error("Choose a portable experiment name without directory separators, e.g. pilot01.")
    check_source()
    cond = args.condition
    seed = 1101 if cond == "A" else 1102
    owner = os.environ.get("HF_USER") or "local"
    if not valid_name(owner) or owner.startswith("hf_"):
        p.error("HF_USER must be a username, never a token.")
    name = f"{args.name_prefix}_cup_{cond.lower()}"
    repo = f"{owner}/{name}"
    dataset = Path("datasets") / repo
    store = Path("stores") / name
    job = Path("outputs/train") / name
    trained = job / "checkpoints/last/pretrained_model"
    out = Path("outputs") / args.name_prefix / cond
    # The course inference loader can strip training-only fields from config.json.
    # Keep the trained checkpoint intact for publication and run from a local copy.
    checkpoint = job / "rollout_model"
    trial_log = out / "rollout.jsonl"
    recording = out / "viewer" / f"{owner}_{name}_episode_{args.episode}.rrd"
    # Guard each stage separately so a fresh prefix never reuses a partial
    # experiment. Individual later stages consume earlier files as read-only input.
    artifacts = {
        "collect": [dataset, out / "info.json"],
        "ingest": [store],
        "verify": [out / "verify.json", out / "figures"],
        "audit": [out / "demo_quality.json"],
        "viz": [recording],
        "train": [job, out / "config.json", out / "train_config.json"],
        "rollout": [checkpoint, trial_log, out / "frames"],
        "compare": [out / "compare.json", out / "figures/compare", store / "figures/compare"],
    }
    windows = os.name == "nt"
    venv = Path(os.environ.get("CUP_GEN_ENV") or ".venv") / ("Scripts" if windows else "bin")
    py = venv / ("python.exe" if windows else "python")
    general = [py, "scripts/store.py"]
    trainer = ([py, HERE / "train_windows.py", "--dataset.video_backend=pyav", "--num_workers=0"]
               if windows else [venv / "lerobot-train"])
    visualizer = ([py, "-m", "lerobot.scripts.lerobot_dataset_viz"] if windows
                  else [venv / "lerobot-dataset-viz"])
    if os.environ.get("CUP_SIM_PYTHON"):
        sim = [os.environ["CUP_SIM_PYTHON"]]
    elif windows:
        sim = [Path(".venv-sim/Scripts/python.exe")]
    else:
        sim = ["bash", "-c", 'source scripts/sim_env.sh && exec python "$@"', "sim"]
    sim += [HERE / "sim_stage.py"]
    sim_flags = ["--num_envs=1", "--headless", "--enable_cameras", "--device=cuda"]
    common = ["--store", store, "--spec", POSE, "--format", "text"]
    commands = {
        "collect": [*sim, "collect", cond, f"--num_envs={args.collect_envs}", *sim_flags[1:], "--task", TASK, f"--num_demos={args.attempts}",
                    f"--seed={seed}", "--record", "--use_lerobot_recorder",
                    "--lerobot_dataset_repo_id", repo],
        "ingest": [*general, "ingest", "--dataset", dataset, "--task", TASK],
        "verify": [*general, "verify", *common, "--json", out / "verify.json"],
        "audit": [py, HERE / "analyze.py", "--audit", dataset, "--out", out],
        "viz": [*visualizer, "--repo-id", repo, "--root", dataset,
                "--episode-index", args.episode, "--num-workers", "0", "--save", "1",
                "--display-compressed-images", "--output-dir", out / "viewer"],
        "train": [*trainer, f"--dataset.repo_id={repo}", f"--dataset.root={dataset.as_posix()}",
                  "--policy.type=act", "--policy.device=cuda", "--policy.chunk_size=100",
                  "--policy.n_action_steps=20", "--policy.optimizer_lr=0.00001",
                  "--policy.optimizer_lr_backbone=0.00001", "--policy.optimizer_weight_decay=0.0001",
                  "--seed=2026", f"--steps={args.steps}", f"--batch_size={args.batch_size}",
                  f"--save_freq={min(args.steps, 5000)}", f"--log_freq={math.gcd(args.steps, 100) if args.steps >= 100 else 1}",
                  f"--output_dir={job.as_posix()}", f"--job_name={name}", "--policy.push_to_hub=false", "--wandb.enable=false"],
        "rollout": [*sim, "rollout", cond, *sim_flags, f"--task={EVAL}", "--policy_type=lerobot-act",
                    f"--policy_checkpoint_path={checkpoint}", "--seed=42", f"--eval_rounds={args.rounds}"],
        "compare": [*general, "compare", *common, "--rollout-log", trial_log, "--json", out / "compare.json"],
    }
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", MPLBACKEND="Agg",
               HF_HUB_DISABLE_TELEMETRY="1", HF_LEROBOT_HOME=str(Path("datasets").resolve()),
               CUP_CAPTURE_DIR=str((out / "frames").resolve()))

    def run(stage):
        cmd = [str(x) for x in commands[stage]]
        display = subprocess.list2cmdline(cmd) if windows else shlex.join(cmd)
        print(display, flush=True)
        if args.dry_run:
            return
        out.mkdir(parents=True, exist_ok=True)
        log = out / (f"viz_{args.episode}.log" if stage == "viz" else stage + ".log")
        for item in [log, *artifacts[stage]]:
            if item.exists() or item.is_symlink():
                raise FileExistsError(f"Preserving {item}. Use a fresh --name-prefix or archive the prior stage.")
        if stage in ("ingest", "train", "viz") and not (dataset / "meta/info.json").is_file():
            raise FileNotFoundError(f"No local recording at {dataset}. Check HF_USER and --name-prefix.")
        if stage == "rollout":
            shutil.copytree(trained, checkpoint)
        if stage == "compare":
            validate_rollout(trial_log, checkpoint, args.rounds)
        with log.open("x", encoding="utf-8") as stream:
            stream.write(display + "\n")
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                  text=True, errors="replace", encoding="utf-8") as process:
                for line in process.stdout:
                    stream.write(line)
                    stream.flush()
                    print(line, end="", flush=True)
                code = process.wait()
        if stage in ("verify", "compare"):
            validate_result(out / f"{stage}.json", stage, code, args.rounds)
            folder = "figures" if stage == "verify" else "figures/compare"
            shutil.copytree(store / folder, out / folder)
            return
        if code:
            raise RuntimeError(f"{stage} exited with {code}. See {log}.")
        if stage == "collect":
            info_path = dataset / "meta/info.json"
            info = json.loads(info_path.read_text())
            text = log.read_text(encoding="utf-8")
            if (f"Completed all {args.attempts} episodes." not in text
                    or not 0 < info["total_episodes"] <= args.attempts
                    or info["fps"] != 60 or info["total_frames"] <= 0):
                raise ValueError("Interrupted or empty collection. Inspect the log and dataset before training.")
            shutil.copy2(info_path, out / "info.json")
        if stage == "viz":
            if not recording.is_file() or not recording.stat().st_size:
                raise ValueError(f"The LeRobot visualizer did not save {recording}.")
        if stage == "train":
            if not (trained / "model.safetensors").is_file():
                raise ValueError("No final model in " + str(trained))
            for file in ("config.json", "train_config.json"):
                shutil.copy2(trained / file, out / file)
        if stage == "rollout":
            logged = re.findall(r"\[rollout\] per-episode log: (outputs/rollout/\d+-\d+\.jsonl)",
                                log.read_text(encoding="utf-8").replace("\\", "/"))
            if len(logged) != 1:
                raise ValueError("Could not locate the exact rollout file. Check " + str(log))
            source = Path(logged[0])
            validate_rollout(source, checkpoint, args.rounds)
            shutil.copy2(source, trial_log)

    for stage in STAGES if args.stage == "all" else (args.stage,):
        if stage == "viz" and args.stage == "all" and args.skip_viz:
            continue
        if stage == "verify":
            run("ingest")
        run(stage)
        if stage == "verify":
            run("audit")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"Pipeline stopped: {exc}")
