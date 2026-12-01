"""View recorded multi-joint body states and their neural/load timeline offline."""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

from malecns_sim.bridge.closed_loop.runner import body_fingerprint
from malecns_sim.cns.graph.store import file_hashes
from malecns_sim.simulation.fly import build_fly


def timeline_figure(directory):
    """Build the measured telemetry figure for export or synchronized replay."""
    import matplotlib.pyplot as plt

    directory = Path(directory)
    states = pd.read_parquet(directory / "channel_timeline.parquet")
    activity = pd.read_parquet(directory / "sensory_activity.parquet")
    commands = pd.read_parquet(directory / "motor_commands.parquet")
    motor = pd.read_parquet(directory / "motor_activity.parquet")
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(11, 10))
    provenance = json.loads((directory / "provenance.json").read_text())
    source = provenance.get("activity_source", "CONNECTOME_DRIVEN")
    fig.suptitle(f"{source}: {provenance['config'].get('mode', 'feedback_on')}")
    for joint, rows in states.groupby("joint_name"):
        axes[0].plot(rows.t_ms, rows.q, label=joint)
        if "external_torque_nm" in rows:
            axes[4].plot(rows.t_ms, rows.external_torque_nm, label=joint)
    for channel, rows in activity.groupby("channel"):
        axes[1].plot(rows.t_start_ms, rows.rate_hz, label=channel)
    population = provenance.get(
        "motor_population", provenance.get("motor_mapping", {}).get("rows", [])
    )
    grouped_motor = len(motor) and motor.body_id.nunique() > 16 and population
    if grouped_motor:
        labels = {r["node_index"]: r["channel"] for r in population}
        for channel, rows in motor.assign(channel=motor.node_index.map(labels)).groupby("channel"):
            axes[2].scatter(rows.t_ms, [channel] * len(rows), marker="|", s=15)
    elif len(motor):
        axes[2].scatter(motor.t_ms, motor.body_id.astype(str), s=8)
    for channel, rows in commands.groupby("channel"):
        axes[3].step(rows.t_ms, rows.target, where="post", label=channel)
    for axis, label in zip(
        axes,
        (
            "q (rad)",
            "Sensory Hz",
            "Motor channel" if grouped_motor else "Motor body ID",
            "Target (rad)",
            "External load",
        ),
    ):
        axis.set_ylabel(label)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=6, loc="upper right")
    axes[-1].set_xlabel("Recorded time (ms)")
    fig.tight_layout()
    return fig, axes


def plot_timeline(directory, output):
    """Export measured multi-channel telemetry on one time axis."""
    import matplotlib.pyplot as plt

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    fig, _ = timeline_figure(directory)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def show(directory, speed=0.1):
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Replay speed must be finite and positive")
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    if report["artifacts"].get("replay.npz") != file_hashes(directory / "replay.npz"):
        raise ValueError("Replay artifact hash mismatch")
    provenance = json.loads((directory / "provenance.json").read_text())
    sim = build_fly()
    if body_fingerprint(sim.model) != provenance["body_model_sha256"]:
        raise ValueError("Replay body differs from recorded model")
    activity = pd.read_parquet(directory / "sensory_activity.parquet")
    commands = pd.read_parquet(directory / "motor_commands.parquet")
    spikes = pd.read_parquet(directory / "motor_activity.parquet")
    timeline = pd.read_parquet(directory / "channel_timeline.parquet")
    import matplotlib.pyplot as plt
    from mujoco.viewer import launch_passive

    position, paused = [0.0], [False]

    def key_callback(keycode):
        if keycode == 32:
            paused[0] = not paused[0]

    fig, axes = timeline_figure(directory)
    cursors = [axis.axvline(0, color="red", linewidth=1) for axis in axes]

    def seek(event):
        if event.inaxes in axes and event.xdata is not None:
            position[0] = max(0.0, min(float(event.xdata), float(timeline.end_ms.max())))
            paused[0] = True

    def plot_key(event):
        if event.key in {" ", "space"}:
            key_callback(32)

    fig.canvas.mpl_connect("button_press_event", seek)
    fig.canvas.mpl_connect("key_press_event", plot_key)
    plt.show(block=False)
    print("Space: pause/resume. Click the timeline: seek and pause. Close either window to stop.")
    with (
        np.load(directory / "replay.npz") as frames,
        launch_passive(sim.model, sim.data, key_callback=key_callback) as viewer,
    ):
        if len(frames["time_ms"]) < 2 or frames["time_ms"][-1] <= 0:
            raise ValueError("Replay needs at least two positive-duration snapshots")
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            # qpos starts with anatomical DOFs for a fixed-root body, not XYZ.
            viewer.cam.lookat[:] = np.mean(sim.data.xpos[1:], axis=0)
            viewer.cam.distance = 6.0
            viewer.cam.azimuth = 60
            viewer.cam.elevation = -65
        previous_wall = time.monotonic()
        last = -1
        while viewer.is_running() and plt.fignum_exists(fig.number):
            now = time.monotonic()
            if not paused[0]:
                position[0] = (position[0] + (now - previous_wall) * 1000 * speed) % frames[
                    "time_ms"
                ][-1]
            previous_wall = now
            t = position[0]
            index = max(0, int(np.searchsorted(frames["time_ms"], t, side="right")) - 1)
            with viewer.lock():
                for name in ("qpos", "qvel", "ctrl"):
                    getattr(sim.data, name)[:] = frames[name][index]
                sim.data.time = frames["time_ms"][index] / 1000
                mujoco.mj_forward(sim.model, sim.data)
            viewer.sync()
            if index != last:
                at = frames["time_ms"][index]
                for cursor in cursors:
                    cursor.set_xdata([at, at])
                fig.canvas.draw_idle()
                rates = activity[activity.t_start_ms == at]
                motor = spikes[(spikes.t_ms >= max(0, at - 10)) & (spikes.t_ms < at)]
                target = commands[commands.t_ms <= at].groupby("channel").tail(1)
                loads = timeline[timeline.t_ms == at]
                print(
                    json.dumps(
                        {
                            "t_ms": float(at),
                            "sensory_rate_hz": rates.groupby("channel").rate_hz.mean().to_dict(),
                            "motor_spikes_in_previous_10ms": len(motor),
                            "targets": dict(zip(target.channel, target.target)),
                            "loads_nm": dict(zip(loads.joint_name, loads.external_torque_nm)),
                        }
                    ),
                    flush=True,
                )
                last = index
            plt.pause(0.01)
    plt.close(fig)


def render_replay(directory, output, *, speed=0.1, max_frames=51):
    """Render saved states only; label artificial activity in the portable GIF."""
    from PIL import Image, ImageDraw

    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != ".gif" or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Expected .gif output and a positive finite replay speed")
    if not 2 <= max_frames <= 201:
        raise ValueError("Frame count must be in [2,201]")
    report = json.loads((directory / "report.json").read_text())
    if report["artifacts"].get("replay.npz") != file_hashes(directory / "replay.npz"):
        raise ValueError("Replay artifact hash mismatch")
    provenance = json.loads((directory / "provenance.json").read_text())
    sim = build_fly()
    if body_fingerprint(sim.model) != provenance["body_model_sha256"]:
        raise ValueError("Replay body differs from recorded model")
    images = []
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.mean(sim.data.xpos[1:], axis=0)
    camera.distance, camera.azimuth, camera.elevation = 6.0, 90, -25
    with (
        np.load(directory / "replay.npz") as frames,
        mujoco.Renderer(sim.model, height=480, width=640) as renderer,
    ):
        times = frames["time_ms"]
        if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Replay times must be finite and strictly increasing")
        indices = np.linspace(0, len(times) - 1, min(max_frames, len(times)), dtype=int)
        for index in indices:
            for name in ("qpos", "qvel", "ctrl"):
                value = frames[name][index]
                if value.shape != getattr(sim.data, name).shape or not np.isfinite(value).all():
                    raise ValueError("Invalid saved body state")
                getattr(sim.data, name)[:] = value
            sim.data.time = times[index] / 1000
            mujoco.mj_forward(sim.model, sim.data)
            views = []
            # Opposite views expose both sets of three legs without changing geometry.
            for azimuth in (90, 270):
                camera.azimuth = azimuth
                renderer.update_scene(sim.data, camera=camera)
                views.append(renderer.render().copy())
            pixels = np.concatenate(views, axis=1)
            if np.ptp(pixels) == 0:
                raise ValueError("Blank replay render")
            frame = Image.fromarray(pixels)
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, frame.width, 24), fill="white")
            draw.text(
                (6, 5),
                f"{provenance.get('activity_source', 'CONNECTOME_DRIVEN')} | "
                f"{provenance['config'].get('case', '')} | t={times[index]:.0f} ms",
                fill="black",
            )
            draw.text((650, 5), "Opposite camera view - same recorded body/time", fill="black")
            images.append(frame)
        frame_ms = max(10, round((times[-1] - times[0]) / (len(indices) - 1) / speed))
        images[0].save(output, save_all=True, append_images=images[1:], duration=frame_ms, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument(
        "--plot", type=Path, help="Export telemetry figure instead of opening viewer"
    )
    parser.add_argument("--gif", type=Path, help="Headless recorded-state animation; no CNS rerun")
    args = parser.parse_args()
    if args.plot is not None and args.gif is not None:
        parser.error("Select either --plot or --gif")
    if args.gif is not None:
        render_replay(args.run, args.gif, speed=args.speed)
    elif args.plot is not None:
        plot_timeline(args.run, args.plot)
    else:
        show(args.run, args.speed)


if __name__ == "__main__":
    main()
