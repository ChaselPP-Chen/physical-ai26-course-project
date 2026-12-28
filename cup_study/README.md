# Cup stacking under position shifts

This experiment uses the Entry Level cup-stacking task at [HCIS-Lab revision 60e3e6e](https://github.com/HCIS-Lab/physical-ai26-course-project/tree/60e3e6ec4c347115e1da25fcbc75410c79f1bafd). All commands below start at the repository root. The experiment folder is `cup_study/`. The environment, controller, public evaluation, and verifier in the parent repository are unchanged.

## Question

How does widening the initial object positions during demonstration collection affect ACT when it must stack the blue cup on the pink one within 20 seconds? Condition A uses the original collection settings. In condition B only the nominal cup positions and horizontal sampling ranges change. Both cups start at z = 1.00 m. The original 0.11 m minimum separation, lighting, phrasing rules and state machine still apply.

| Setting | Blue x (m) | Blue y (m) | Pink x (m) | Pink y (m) |
|---|---|---|---|---|
| A | 8.90–9.00 | 6.47–6.57 | 9.09–9.12 | 6.45–6.48 |
| B and public evaluation | 8.80–9.00 | 6.38–6.58 | 9.00–9.20 | 6.38–6.58 |

`object_pose.ttl` defines a 4 × 4 grid per cup over the public rectangle. Each 5 cm cell requires two saved demonstrations. The verifier evaluates one starting pose per episode. A rollout is inside coverage if both cups start in qualifying cells. An empty subgroup has no rate.

## Reproduce the experiment

Use the course's general and simulator Python 3.11 environments described in `docs/getting_started.md`. Install the dependencies and review the simulator license before using it. LeRobot 0.4.4, PyTorch 2.7.0 with CUDA 12.8, torchvision 0.22.0, Isaac Sim 5.1.0.0, Isaac Lab 4df6560 and LeIsaac 24d3bcd are the reference versions. The general environment also needs PyArrow, Matplotlib and the course data-verification package. The visualizer uses Rerun SDK 0.26.2.

Set `HF_USER` to your dataset namespace. It is a username. The scripts create local files, disable automatic publishing and never require a token for local training. Use a new `--name-prefix` for a new experiment. The default is `cup_study`. The command with `--dry-run` verifies the public evaluation and collection source checksums and lists the commands without collecting data.

```bash
export HF_USER=local
export CUP_WRITER_THREADS=6
python3 cup_study/pipeline.py A all --attempts 100 --collect-envs 4 --dry-run
python3 cup_study/pipeline.py A all --attempts 100 --collect-envs 4
.venv/bin/python cup_study/analyze.py --only-a
.venv/bin/python cup_study/diagnostics.py outputs/cup_study/A --plot
.venv/bin/python cup_study/visualizer_capture.py A --episode 0
```

Review the baseline occupancy maps, rollout records and pre-action traces before the second collection. Keep the same object-pose spec and evaluation file.

```bash
python3 cup_study/pipeline.py B all --attempts 100 --collect-envs 4
.venv/bin/python cup_study/diagnostics.py outputs/cup_study/B --plot
.venv/bin/python cup_study/visualizer_capture.py B --episode 0
.venv/bin/python cup_study/analyze.py
```

The stages are `collect`, `verify`, `viz`, `train`, `rollout`, and `compare`. To run stages separately, replace `all` with a stage name. A successful collection saves only demonstrations that pass the recorder's own check. Always use `meta/info.json` for the saved count. During verification, unmet coverage requirements are retained as experimental findings. Errors in the input data stop execution.

Collection seeds are 1101 and 1102. The trainer uses two camera streams, nine joint readings, batches of eight, 10,000 updates, training seed 2026, chunk size 100 and 20 actions per inference. Both runs start from the same ImageNet ResNet-18 initialization. Each final checkpoint is tested with one environment over 50 trials using seed 42. The evaluator accepts |Δx| and |Δy| up to 0.02 m per axis, with Δz in [0.08, 0.10] m. Physical simulation can vary across drivers and platforms. The analysis compares the logged factors and instructions before it reports a matched difference.

## Outputs

- `datasets/<HF_USER>/cup_study_cup_{a,b}/` holds the LeRobot v3 data.
- `outputs/train/cup_study_cup_{a,b}/checkpoints/last/pretrained_model/` holds the inference bundles. The rollout loader uses a copy so it can strip training-only config fields.
- `outputs/cup_study/{A,B}/` contains the verification figures, official JSONL log, sampled unnormalized camera frames, pre-action coordinates, training log, and visualizer output. The Rerun file is exported by the official LeRobot visualizer. The additional plot reads its two image streams and state and action traces.
- `outputs/cup_study/analysis/` contains loss curves, episode-level coverage assignments, rates and Wilson intervals. `diagnostics.py` describes cup motion before each action. The public rollout log is the sole source of success or failure. A measured rise does not establish finger contact.

## Native Windows execution

The course's Linux installation scripts are separate from the Windows adapters. On Windows point `CUP_SIM_PYTHON` to the simulation interpreter and `CUP_GEN_ENV` to the general environment directory. The simulator environment uses NumPy 1.26.4 and the general environment uses 2.2.6. Both use PyAV 15.1.0. The authorized local setup can run `stage_franka.py --fetch` and `stage_kitchen.py --fetch` to mirror the original NVIDIA files with integrity checks. They are never committed here. Set `CUP_PORTABLE` to a writable local Kit directory to enable that mirror and the Windows startup adapter. It uses Direct3D 12, one GPU, and creates the USD stage after renderer initialization. The HDR reference is remapped in memory.

`train_windows.py` uses a copy for the final checkpoint alias. Optional `CUP_FRAME_CACHE=1` stores decoded RGB frames under `build/frame_cache` and compares selected frames against the stock decoder. It needs around 1.72 GiB per thousand two-camera steps at 640 × 480. Disable it to use the normal PyAV reader. Setting `CUP_WRITER_THREADS=6` overlaps intermediate PNG writes with simulation and flushes the queue before episode export.
