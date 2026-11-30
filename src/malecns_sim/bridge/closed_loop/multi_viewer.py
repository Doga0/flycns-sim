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
    fig.suptitle(f"Recorded simulation: {provenance['config'].get('mode', 'feedback_on')}")
    for joint, rows in states.groupby("joint_name"):
        axes[0].plot(rows.t_ms, rows.q, label=joint)
        if "external_torque_nm" in rows:
            axes[4].plot(rows.t_ms, rows.external_torque_nm, label=joint)
    for channel, rows in activity.groupby("channel"):
        axes[1].plot(rows.t_start_ms, rows.rate_hz, label=channel)
    if len(motor):
        axes[2].scatter(motor.t_ms, motor.body_id.astype(str), s=8)
    for channel, rows in commands.groupby("channel"):
        axes[3].step(rows.t_ms, rows.target, where="post", label=channel)
    for axis, label in zip(
        axes, ("q (rad)", "Sensory Hz", "Motor body ID", "Target (rad)", "External load")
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
            viewer.cam.lookat[:] = frames["qpos"][0, :3]
            viewer.cam.distance = 6.0
            viewer.cam.azimuth = 60
            viewer.cam.elevation = -35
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument(
        "--plot", type=Path, help="Export telemetry figure instead of opening viewer"
    )
    args = parser.parse_args()
    if args.plot is not None:
        plot_timeline(args.run, args.plot)
    else:
        show(args.run, args.speed)


if __name__ == "__main__":
    main()
