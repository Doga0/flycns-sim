"""The physical gate must reject a changed discrete event or command."""

import json

import pandas as pd

from malecns_sim.bridge.closed_loop.regression import compare


def test_gate_detects_changed_event(tmp_path):
    current, old = tmp_path / "new", tmp_path / "old"
    names = (
        "body_states",
        "sensory_activity",
        "sensory_events",
        "neural_spikes",
        "motor_activity",
        "motor_commands",
    )
    for mode in ("feedback_off", "sensory_clamp", "motor_clamp", "feedback_on"):
        a, b = current / mode / "run", old / mode
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        for name in names:
            frame = (
                pd.DataFrame({"joint_position_rad": [0.0, 0.1]})
                if name == "body_states"
                else pd.DataFrame({"t_ms": [0.0], "node_index": [0], "body_id": [1]})
            )
            frame.to_parquet(a / f"{name}.parquet")
            frame.to_parquet(b / f"{name}.parquet")
    (old / "comparison.json").write_text(json.dumps({"acceptance_passed": True}))
    assert compare(current, old)["passed"]
    path = current / "feedback_on/run/sensory_events.parquet"
    events = pd.read_parquet(path)
    events.loc[0, "t_ms"] = 0.1
    events.to_parquet(path)
    assert not compare(current, old)["passed"]
