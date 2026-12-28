# A third policy on collection B

This experiment follows the two ACT runs in README.md. A missed the blue cup on most trials. To separate the effect of changing the policy from expanding the demonstrations, train a supervised trajectory predictor C on exactly the B dataset. This is a custom behavioral cloning model with its own inference adapter. It uses the course's unmodified public cup task, termination and logging code.

## Reproduce

Run in the course root using the same two environments as A and B. Set HF_USER to your local namespace as in README.md. The general Python environment needs PyAV, OpenCV, NumPy, PyArrow and Safetensors. The simulator environment needs OpenCV, NumPy and Safetensors. Use fresh output paths. The scripts do not publish anything.

```bash
model=outputs/train/cup_study_cup_c/ridge.safetensors
.venv/bin/python cup_study/train_ridge.py "datasets/$HF_USER/cup_study_cup_b" --checkpoint "$model"
.venv-sim/bin/python cup_study/rollout_ridge.py --checkpoint "$model"
.venv/bin/python cup_study/analyze_ridge.py
```

To run only inference, pass the downloaded ridge.safetensors path instead. Run the analyzer after completing A and B, since it uses their logs, coverage files and the local B data. It checks all 50 official outcomes and recomputes the B-grid comparison with the course verifier. It reports matched results only if both reset logs agree on scene factors, task instructions and evaluation settings.

## Model

The training script uses the first recorded wrist image and the 595 absolute eight-component commands from each B episode. The only input at deployment is the first wrist image at reset. Camera colors are fixed by the task. The model uses the centroids of the largest blue and pink color components above the fingers. During training it estimates image roll from the table edge, rotates centers about (319.5, 269) pixels and includes the estimated angle as a fifth feature. The camera's roll is zero at reset.

At reset the cups start in the air. The recorder skips the first five steps, by which time the cups have dropped and the wrist has started moving. To align the initial views, the predictor scales offsets from (319.5, 239.5) by 0.952 and adds (319.5, 242). This fixed approximation accounts for roughly four steps of free fall at the first recorded camera exposure and small camera motion. It was developed from the camera geometry and demonstration images before fitting C. No public test labels enter training or inference.

Fit the standardized features, all 15 quadratic terms and a constant against 4,760 targets by ridge regression with penalty 0.1 on every coefficient except the intercept. All commands, including the gripper sign, are learned. The controller issues one row per tick and holds the last if the episode continues beyond the predicted horizon. It neither tracks disturbed cups nor retries a missed lift.

The training metrics include leave-one-episode-out estimates on recorded views. Each fold refits normalization and regression. For each held-out trajectory, forward kinematics converts predicted and recorded arm targets to commanded hand positions at indices 234 and 514. The reported horizontal errors in millimeters describe agreement with demonstrations. These estimates exclude the reset-image correction and do not measure tracking or stacking success.

## Integration

The stock CLI lists only built-in LeRobot names. The adapter registers a local ridge choice in memory, delegates initialization and step timing to scripts/rollout.py and sends a copy of the wrist RGB frame to RidgePolicy. The simulator's object coordinates are saved separately for post-hoc diagnostics. They are unavailable to the policy. The checkpoint is a numeric Safetensors file and loads with the RidgePolicy class in ridge_policy.py.
