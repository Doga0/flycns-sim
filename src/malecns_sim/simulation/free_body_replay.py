"""Render a saved physics-only state trajectory without rerunning CNS or control."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from malecns_sim.simulation.fly import build_fly
from malecns_sim.simulation.free_body import _new_output, model_fingerprint
from malecns_sim.simulation.smoke_test import check_state


def render_saved(run: Path, output: Path, *, episode: int = 0, frames: int = 8) -> dict:
    if frames < 1:
        raise ValueError("frames must be positive")
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    sim = build_fly()
    if model_fingerprint(sim.model) != provenance["body_fingerprint"]:
        raise ValueError("Saved trajectory and compiled body fingerprint differ")
    with np.load(run / "replay.npz", allow_pickle=False) as replay:
        matches = np.flatnonzero(replay["episode"] == episode)
        if not len(matches):
            raise ValueError(f"Unknown episode: {episode}")
        chosen = matches[np.linspace(0, len(matches) - 1, min(frames, len(matches)), dtype=int)]
        poses = replay["qpos"][chosen].copy()
        velocities = replay["qvel"][chosen].copy()
        controls = replay["ctrl"][chosen].copy()
        times = replay["time_ms"][chosen].copy()
    if (
        poses.shape[1] != sim.model.nq
        or velocities.shape[1] != sim.model.nv
        or controls.shape[1] != sim.model.nu
    ):
        raise ValueError("Saved trajectory state dimensions differ from compiled body")
    with _new_output(output) as stage:
        images = []
        with mujoco.Renderer(sim.model, height=480, width=640) as renderer:
            for index, (pose, velocity, control, t_ms) in enumerate(
                zip(poses, velocities, controls, times, strict=True)
            ):
                sim.data.qpos[:] = pose
                sim.data.qvel[:] = velocity
                sim.data.ctrl[:] = control
                sim.data.time = float(t_ms / 1000)
                mujoco.mj_forward(sim.model, sim.data)
                check_state(sim)
                renderer.update_scene(sim.data, camera=sim.camera)
                frame = Image.fromarray(renderer.render())
                frame.save(stage / f"frame_{index:03d}.png")
                images.append(frame)
        images[0].save(
            stage / "replay.gif",
            save_all=True,
            append_images=images[1:],
            duration=150,
            loop=0,
        )
        report = {
            "schema": 1,
            "source_run": str(run.resolve()),
            "episode": episode,
            "frame_count": len(images),
            "sampled_times_ms": times.tolist(),
            "body_fingerprint": provenance["body_fingerprint"],
            "recorded_state_replay": True,
        }
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8)
    args = parser.parse_args()
    report = render_saved(args.run, args.output, episode=args.episode, frames=args.frames)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
