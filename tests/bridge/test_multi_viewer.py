"""Seeking offline replay selects the saved state without advancing physics or CNS."""

from contextlib import nullcontext

import matplotlib
import mujoco
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from malecns_sim.bridge.closed_loop import multi_viewer  # noqa: E402
from malecns_sim.bridge.closed_loop.runner import body_fingerprint  # noqa: E402
from malecns_sim.cns.graph.store import file_hashes, write_json  # noqa: E402
from malecns_sim.simulation.fly import build_fly  # noqa: E402


def test_seek_replays_saved_pose_and_time(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseEvent

    sim = build_fly()
    qpos = np.tile(sim.data.qpos, (2, 1))
    qpos[1, 105] += 0.1
    np.savez_compressed(
        tmp_path / "replay.npz",
        time_ms=[0.0, 10.0],
        qpos=qpos,
        qvel=np.tile(sim.data.qvel, (2, 1)),
        ctrl=np.tile(sim.data.ctrl, (2, 1)),
    )
    write_json(
        tmp_path / "report.json",
        {"artifacts": {"replay.npz": file_hashes(tmp_path / "replay.npz")}},
    )
    write_json(
        tmp_path / "provenance.json",
        {
            "config": {"mode": "feedback_on"},
            "body_model_sha256": body_fingerprint(sim.model),
            "activity_source": "TEST_SNAPSHOT",
        },
    )
    tables = {
        "channel_timeline": {
            "t_ms": [0.0, 10.0],
            "end_ms": [10.0, 10.0],
            "joint_name": ["probe"] * 2,
            "q": [0.0, 0.1],
            "external_torque_nm": [0.0, 0.0],
        },
        "sensory_activity": {"t_start_ms": [0.0], "channel": ["probe"], "rate_hz": [0.0]},
        "motor_commands": {"t_ms": [0.0], "channel": ["probe"], "target": [0.0]},
        "motor_activity": {"t_ms": [], "body_id": []},
    }
    for name, data in tables.items():
        pd.DataFrame(data).to_parquet(tmp_path / f"{name}.parquet")
    monkeypatch.setattr(multi_viewer, "build_fly", lambda: sim)

    class Viewer:
        cam = mujoco.MjvCamera()
        synced = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def lock(self):
            return nullcontext()

        def is_running(self):
            return not self.synced

        def sync(self):
            self.synced = True

    from mujoco import viewer as viewer_api

    monkeypatch.setattr(viewer_api, "launch_passive", lambda *_a, **_k: Viewer())

    def click_timeline(**_kwargs):
        fig = plt.gcf()
        fig.canvas.draw()
        x, y = fig.axes[0].transData.transform((10.25, 0.05))
        event = MouseEvent("button_press_event", fig.canvas, x, y, button=1)
        fig.canvas.callbacks.process("button_press_event", event)

    monkeypatch.setattr(plt, "show", click_timeline)
    multi_viewer.show(tmp_path)
    np.testing.assert_array_equal(sim.data.qpos, qpos[1])
    assert sim.data.time == 0.01
    output = tmp_path / "saved.gif"
    multi_viewer.render_replay(tmp_path, output, max_frames=2)
    from PIL import Image

    with Image.open(output) as frames:
        assert frames.n_frames == 2
        assert frames.size == (1280, 480)
    np.testing.assert_array_equal(sim.data.qpos, qpos[1])
    assert sim.data.time == 0.01  # Rendering never advances physics.
    with pytest.raises(FileExistsError):
        multi_viewer.render_replay(tmp_path, output)
