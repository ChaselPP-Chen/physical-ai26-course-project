"""Windows adapter for LeRobot 0.4.4. Keep the numbered checkpoints intact."""
from pathlib import Path
import shutil
import sys


def main():
    # Do not create a privileged Windows symlink for checkpoints/last.
    # The trainer calls this hook after saving each normal numbered checkpoint.
    from lerobot.scripts import lerobot_train

    last = None

    def remember(checkpoint_dir):
        nonlocal last
        last = Path(checkpoint_dir)
        return last

    for flag in ("policy.push_to_hub", "wandb.enable"):
        options = [s for s in sys.argv[1:] if s.split("=", 1)[0] == "--" + flag]
        if options != [f"--{flag}=false"]:
            raise ValueError(f"Expected --{flag}=false for local-only training.")
    lerobot_train.update_last_checkpoint = remember
    from frame_cache import install
    install()
    lerobot_train.main()
    if last is None or not (last / "pretrained_model/model.safetensors").is_file():
        raise RuntimeError("LeRobot did not produce a numbered checkpoint.")
    # Only the inference bundle is needed here. Optimizer/RNG state remains
    # in the numbered checkpoint, which is the source for any future resume.
    dest = last.parent / "last" / "pretrained_model"
    shutil.copytree(last / "pretrained_model", dest)
    print(f"Saved {last.name} inference files to {dest}", flush=True)


if __name__ == "__main__":
    main()
