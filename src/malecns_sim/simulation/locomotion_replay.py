"""Render saved reference walking states without rerunning the controller."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from malecns_sim.simulation.free_body import _new_output, model_fingerprint
from malecns_sim.simulation.locomotion import PROFILE, build_locomotion_body, load_profile

LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")


def _gait_diagram(run: Path, output: Path) -> None:
    telemetry = pd.read_parquet(run / "telemetry.parquet")
    image = Image.new("RGB", (900, 290), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), "Measured foot-ground contact | dark = stance", fill="black")
    left, right = 75, 880
    for row, leg in enumerate(LEGS):
        top = 38 + row * 38
        draw.text((12, top + 5), leg.upper(), fill="black")
        values = telemetry[f"{leg}_ground"].to_numpy(dtype=bool)
        for i, value in enumerate(values):
            x0 = left + round((right - left) * i / len(values))
            x1 = left + round((right - left) * (i + 1) / len(values))
            draw.rectangle((x0, top, x1, top + 24), fill="#184f53" if value else "#eed29c")
    draw.text((left, 269), "0 ms", fill="black")
    draw.text((right - 65, 269), f"{telemetry.t_ms.iloc[-1]:.0f} ms", fill="black")
    image.save(output)


def render_saved(run: Path, output: Path, *, frames: int = 24, profile: Path = PROFILE) -> dict:
    if frames < 2:
        raise ValueError("At least two frames are required")
    config, profile_hash = load_profile(profile)
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    sim, _ = build_locomotion_body(config)
    if provenance["profile_sha256"] != profile_hash or provenance[
        "body_fingerprint"
    ] != model_fingerprint(sim.mj_model):
        raise ValueError("Saved locomotion states do not match compiled body/profile")
    with np.load(run / "replay.npz", allow_pickle=False) as replay:
        chosen = np.linspace(0, len(replay["time_ms"]) - 1, frames, dtype=int)
        poses, velocities, controls, times = (
            replay[name][chosen].copy() for name in ("qpos", "qvel", "ctrl", "time_ms")
        )
    if poses.shape[1] != sim.mj_model.nq or controls.shape[1] != sim.mj_model.nu:
        raise ValueError("Saved state dimensions do not match locomotion body")
    with _new_output(output) as stage:
        images = []
        with mujoco.Renderer(sim.mj_model, height=480, width=640) as renderer:
            for i, (pose, velocity, control, t_ms) in enumerate(
                zip(poses, velocities, controls, times, strict=True)
            ):
                sim.mj_data.qpos[:] = pose
                sim.mj_data.qvel[:] = velocity
                sim.mj_data.ctrl[:] = control
                sim.mj_data.time = float(t_ms / 1000)
                mujoco.mj_forward(sim.mj_model, sim.mj_data)
                renderer.update_scene(sim.mj_data, camera="walk/trackcam")
                image = Image.fromarray(renderer.render())
                image.save(stage / f"frame_{i:03d}.png")
                images.append(image)
        images[0].save(
            stage / "walking.gif", save_all=True, append_images=images[1:], duration=100, loop=0
        )
        _gait_diagram(run, stage / "gait_diagram.png")
        report = {
            "frames": len(images),
            "first_ms": float(times[0]),
            "last_ms": float(times[-1]),
            "recorded_state_replay": True,
        }
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(render_saved(args.run, args.output, frames=args.frames), indent=2))


if __name__ == "__main__":
    main()
