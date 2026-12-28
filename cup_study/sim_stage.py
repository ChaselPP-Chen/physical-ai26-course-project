"""Run the course simulator with a collection-only adjustment or passive RGB capture."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import traceback


def use_local_kit():
    """Keep Kit files in the requested portable directory, including paths with spaces."""
    folder = os.environ.get("CUP_PORTABLE")
    if not folder:
        return
    if os.name == "nt":
        import ctypes
        for library in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / library))
    from isaaclab.app import AppLauncher
    from stage_franka import verified_path

    portable = Path(folder).resolve()
    portable.mkdir(parents=True, exist_ok=True)
    assets = Path(verified_path()).parents[4]
    if assets.name != "assets":
        raise RuntimeError("Unexpected asset directory")
    original = AppLauncher._resolve_kit_args
    launch = AppLauncher._create_app

    def create(launcher):
        launcher._sim_app_config["enable_crashreporter"] = False
        launcher._sim_app_config.update(multi_gpu=False, active_gpu=0, physics_gpu=0)
        # Defer stage creation until Kit has attached the GPU to the renderer.
        launcher._sim_app_config["create_new_stage"] = False
        result = launch(launcher)
        import omni.usd
        omni.usd.get_context().new_stage()
        launcher._app.update()
        return result
    def resolve(launcher, args):
        original(launcher, args)
        tokens = [
            "--portable-root", portable.as_posix(),
            f"--/persistent/isaac/asset_root/cloud={assets.as_posix()}",
            "--/app/exts/registryEnabled=false",
            "--/app/enableTelemetry=false",
            "--/app/enableCrashReporter=false",
            "--/app/settings/persistent=false",
            "--/app/fastShutdown=true",
        ]
        if os.name == "nt":
            tokens.extend(["--/app/vulkan=false", "--/app/d3d12=true"])
        launcher._kit_args.extend(tokens)
        sys.argv.extend(tokens)
    AppLauncher._resolve_kit_args = resolve
    AppLauncher._create_app = create


def choose_robot(cfg):
    if os.environ.get("CUP_PORTABLE"):
        from stage_franka import verified_path
        current = cfg.scene.robot.spawn.usd_path
        if not current.replace("\\", "/").endswith("FrankaEmika/panda_instanceable.usd"):
            raise RuntimeError(f"Unexpected robot asset {current}")
        cfg.scene.robot.spawn.usd_path = verified_path()
        print("[asset] Local mirror of Franka Panda USD verified.", flush=True)
        from stage_kitchen import mapping
        from pxr import Sdf, UsdUtils
        remap = mapping()
        layer = Sdf.Layer.FindOrOpen(cfg.scene.scene.spawn.usd_path)
        if layer is None:
            raise FileNotFoundError(cfg.scene.scene.spawn.usd_path)
        # USD keeps a weak layer registry, so keep this in-memory edit alive.
        # Never call Save() on the original scene.
        choose_robot.kitchen = layer
        UsdUtils.ModifyAssetPaths(layer, lambda p: remap.get(p, p))
        print("[asset] Local mirror of kitchen environment light verified.", flush=True)
    return cfg


def configure_cups(cfg, condition):
    """Called only by generate.py, after building the stock config and before gym.make."""
    term = cfg.events.domain_randomize_0
    poses = term.params["pose_ranges"]
    if set(poses) != {"blue_cup", "pink_cup"} or term.params["min_distance"] != 0.11:
        raise RuntimeError("Unexpected reset event. Check the course revision.")
    for name, center in (("blue_cup", (8.90, 6.48)), ("pink_cup", (9.10, 6.48))):
        state = getattr(cfg.scene, name).init_state
        if condition == "B":
            state.pos = (*center, state.pos[2])
            poses[name].update(x=(-0.1, 0.1), y=(-0.1, 0.1))
        print(f"[collection {condition}] {name} base={state.pos} ranges={poses[name]}", flush=True)
    return cfg


def use_writer_threads(mod, count):
    """Overlap lossless intermediate PNG writes with simulation, then drain before reset."""
    setup = mod._replace_recorder_manager

    def replace(env, cfg, args):
        setup(env, cfg, args)
        manager = env.recorder_manager
        dataset = manager._dataset_file_handler._lerobot_dataset
        dataset.start_image_writer(num_processes=0, num_threads=count)
        export = manager.export_episodes
        finalize = manager.finalize

        def drain_and_export(*a, **kw):
            dataset._wait_image_writer()
            return export(*a, **kw)

        def finish():
            dataset._wait_image_writer()
            dataset.stop_image_writer()
            return finalize()

        manager.export_episodes = drain_and_export
        manager.finalize = finish
        print(f"[recorder] Writing intermediate RGB frames on {count} threads.")

    mod._replace_recorder_manager = replace


def attach_capture(mod, directory):
    """Observe the official, unnormalized RGB inputs. Assumes one evaluation environment."""
    from PIL import Image

    if mod.args_cli.num_envs != 1:
        raise ValueError("Frame capture requires one environment.")
    directory.mkdir(parents=True)
    episode, step, last = 0, 0, None
    observe = mod.LeRobotSyncPolicy._build_raw_observation
    start = mod.start_factors
    scene_ref = None
    xyz = []
    open_log = mod.RolloutLogWriter.__init__
    record = mod.RolloutLogWriter.write_episode

    def reserve_log(self, path, header):
        # The stock filename has one-second precision. Avoid overwriting evidence
        # from another evaluation started in the same second.
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch(exist_ok=False)
        open_log(self, path, header)

    def save_images(images, tag):
        for view, image in images.items():
            filename = f"ep{episode:03d}_{tag}_{view}.png"
            Image.fromarray(image).save(directory / filename, compress_level=1)

    def remember_scene(scene, *args, **kwargs):
        nonlocal scene_ref
        scene_ref = scene
        return start(scene, *args, **kwargs)

    def capture(self, observation_dict, env_index):
        nonlocal step, last
        raw = observe(self, observation_dict, env_index)
        # The original method already converts both views to CPU uint8 arrays.
        last = {view: raw[view] for view in ("front", "wrist")}
        # Copy pre-action positions for post-hoc diagnosis. Never feed them to ACT.
        xyz.append(mod.torch.cat([scene_ref[key].data.root_pos_w[env_index, :3]
                                  for key in ("blue_cup", "pink_cup")]))
        if step % 120 == 0:
            save_images(last, f"step{step:04d}")
        step += 1
        return raw

    def finish(self, index, status, factors, instruction):
        nonlocal episode, step, last
        record(self, index, status, factors, instruction)
        if index != episode:
            raise RuntimeError("The rollout and RGB capture are out of sync.")
        if last is not None:
            save_images(last, f"last_input{step - 1:04d}_{status}")
            mod.np.savetxt(directory / f"ep{episode:03d}_positions.csv",
                           mod.torch.stack(xyz).cpu().numpy(), delimiter=",", fmt="%.7f",
                           header="blue_x,blue_y,blue_z,pink_x,pink_y,pink_z", comments="")
            xyz.clear()
        episode, step, last = episode + 1, 0, None

    mod.start_factors = remember_scene
    mod.LeRobotSyncPolicy._build_raw_observation = capture
    mod.RolloutLogWriter.__init__ = reserve_log
    mod.RolloutLogWriter.write_episode = finish


def main():
    stage, condition = sys.argv[1:3]
    path = {"collect": "scripts/datagen/generate.py", "rollout": "scripts/rollout.py"}[stage]
    sys.argv = [path, *sys.argv[3:]]
    sys.path.insert(0, str(Path(path).resolve().parent))
    use_local_kit()
    spec = importlib.util.spec_from_file_location("_course_simulation", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)  # runs the official AppLauncher and argument parser
    parse = mod.parse_env_cfg
    if stage == "collect":
        mod.parse_env_cfg = lambda *a, **kw: configure_cups(choose_robot(parse(*a, **kw)), condition)
        threads = int(os.environ.get("CUP_WRITER_THREADS", "0"))
        if threads > 0:
            use_writer_threads(mod, threads)
    else:
        mod.parse_env_cfg = lambda *a, **kw: choose_robot(parse(*a, **kw))
        capture_path = Path(os.getenv("CUP_CAPTURE_DIR") or Path("outputs/cup_study") / condition / "frames")
        attach_capture(mod, capture_path)
    mod.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        # Same failure path as the course entry points. Isaac can hang on exception.
        sys.stderr.flush()
        os._exit(1)

