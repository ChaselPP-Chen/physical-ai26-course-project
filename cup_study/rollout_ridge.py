"""Evaluate the learned wrist-camera ridge policy in the official cup task.

Run from the course repository root in its Isaac Sim Python environment:
    python cup_study/rollout_ridge.py --checkpoint outputs/train/cup_study_cup_c/ridge.safetensors

The original scripts/rollout.py owns the environment, reset sequence, action
application, termination rules and per-episode log. Only the local inference
adapter differs. The same passive recorder as A and B saves both camera views
and pre-action cup positions for later analysis outside the predictor.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

import pipeline
import sim_stage


COURSE_SCRIPT = Path("scripts/rollout.py")
OUTPUT = Path("outputs/cup_study/C")
ROUNDS = 50


def ridge_adapter(module, predictor_type):
    """Use the exact constructor and per-step interface of the course runner."""
    np = module.np
    torch = module.torch

    class WristRidge:
        def __init__(self, policy_type, pretrained_name_or_path, camera_infos,
                     actions_per_chunk, device, debug_policy_shapes=False):
            if policy_type != "ridge" or actions_per_chunk is not None:
                raise ValueError("Expected wrist ridge control without a horizon override")
            if not {"front", "wrist"}.issubset(camera_infos):
                raise ValueError("The course camera pair is missing")
            self.predictor = predictor_type(pretrained_name_or_path)
            print("[C] RidgePolicy, learned ridge regression, wrist RGB only. "
                  "One action per control step, seven joint targets and one gripper command.",
                  flush=True)

        def reset(self):
            self.predictor.reset()

        def _build_raw_observation(self, observation_dict, env_index):
            # sim_stage.attach_capture wraps this method to record both views.
            # As in the course wrapper, convert the unnormalized RGB to uint8.
            images = {}
            for key in ("front", "wrist"):
                batch = observation_dict[key]
                if tuple(batch.shape) != (1, 480, 640, 3) or env_index != 0:
                    raise ValueError(f"Unexpected {key} camera batch")
                images[key] = batch[env_index].cpu().numpy().astype(np.uint8)
            return images

        def get_action(self, observation_dict):
            # Give the predictor an independent array, never the simulator,
            # full observation dictionary, front image, log or recorded poses.
            wrist = self._build_raw_observation(observation_dict, 0)["wrist"]
            target = self.predictor.act(wrist.copy())
            if (not isinstance(target, np.ndarray) or target.shape != (8,)
                    or target.dtype != np.float32 or not np.isfinite(target).all()):
                raise ValueError("RidgePolicy.act must return eight finite float32 values")
            # The course main loop moves the single-item batch to env.device.
            return torch.from_numpy(target.copy()).unsqueeze(0)

    return WristRidge


def load_course(checkpoint):
    sys.argv = [str(COURSE_SCRIPT), "--num_envs=1", "--headless", "--enable_cameras",
                "--device=cuda", f"--task={pipeline.EVAL}", "--policy_type=ridge",
                f"--policy_checkpoint_path={checkpoint}", "--seed=42", f"--eval_rounds={ROUNDS}"]
    sys.path.insert(0, str(COURSE_SCRIPT.resolve().parent))
    sim_stage.use_local_kit()
    spec = importlib.util.spec_from_file_location("_course_ridge_evaluation", COURSE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module

    # The runner parses at import time and its policy menu contains only stock
    # LeRobot names. Add one custom choice to that argument in this process.
    original = argparse.ArgumentParser.add_argument

    def register(parser, *flags, **options):
        if flags == ("--policy_type",) and options.get("choices") is getattr(module, "POLICY_TYPES", ()):
            options["choices"] = [*module.POLICY_TYPES, "ridge"]
        return original(parser, *flags, **options)

    try:
        argparse.ArgumentParser.add_argument = register
        spec.loader.exec_module(module)
    finally:
        argparse.ArgumentParser.add_argument = original
    return module


def simulate(checkpoint):
    course = load_course(checkpoint)
    from ridge_policy import RidgePolicy

    # The stock get_policy_type removes a LeRobot prefix. This model is custom.
    course.get_policy_type = lambda name: name
    course.LeRobotSyncPolicy = ridge_adapter(course, RidgePolicy)
    parse = course.parse_env_cfg
    course.parse_env_cfg = lambda *a, **kw: sim_stage.choose_robot(parse(*a, **kw))
    sim_stage.attach_capture(course, OUTPUT / "frames")
    course.main()


def evaluate(checkpoint):
    # Keep the parent alive across Kit's fast shutdown so the official JSONL
    # can be verified and copied after the simulator process finishes.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log = OUTPUT / "rollout.log"
    copy = OUTPUT / "rollout.jsonl"
    for artifact in (log, copy, OUTPUT / "frames"):
        if os.path.lexists(artifact):
            raise FileExistsError(f"Preserving existing evidence in {artifact}")
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker",
           "--checkpoint", str(checkpoint)]
    with log.open("x", encoding="utf-8") as out:
        out.write(f"Condition C, wrist RGB ridge policy, checkpoint {checkpoint}\n")
        for path in (COURSE_SCRIPT, pipeline.EVAL, Path(__file__).with_name("ridge_policy.py"), checkpoint):
            if path.is_file():
                with path.open("rb") as src:
                    out.write(f"SHA256 {path.name} {hashlib.file_digest(src, 'sha256').hexdigest()}\n")
        out.flush()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1")) as proc:
            for line in proc.stdout:
                out.write(line)
                out.flush()
                print(line, end="", flush=True)
            code = proc.wait()
    if code:
        raise RuntimeError(f"Simulation exited with {code}. See {log}")
    found = re.findall(r"\[rollout\] per-episode log: (outputs/rollout/\d+-\d+\.jsonl)",
                       log.read_text(encoding="utf-8").replace("\\", "/"))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one official rollout log in {log}")
    source = Path(found[0])
    pipeline.validate_rollout(source, checkpoint, ROUNDS)
    with source.open("rb") as incoming, copy.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    print(f"[C] Verified {ROUNDS} completed public trials. Official log copied to {copy}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local RidgePolicy checkpoint")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not COURSE_SCRIPT.is_file():
        parser.error("Run from the course repository root")
    if not args.checkpoint.exists():
        parser.error(f"Missing checkpoint {args.checkpoint}")
    if not Path(__file__).with_name("ridge_policy.py").is_file():
        parser.error("Place ridge_policy.py beside this script")
    pipeline.check_source()
    if args.worker:
        print("[C] Official cup evaluation, seed 42, one environment, 50 trials, default timeout.",
              flush=True)
        simulate(args.checkpoint)
    else:
        evaluate(args.checkpoint)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if "--worker" in sys.argv or "_course_ridge_evaluation" in sys.modules:
            # Match the course runner's shutdown path on simulator failures.
            os._exit(1)
        sys.exit(1)
