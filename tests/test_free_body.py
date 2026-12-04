"""Physics-only checks that keep neural and physical claims separate."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import pytest

from malecns_sim.simulation.fly import build_fly
from malecns_sim.simulation.free_body import _check_safety, load_profile, run
from malecns_sim.simulation.free_body_compare import compare_runs
from malecns_sim.simulation.free_body_replay import render_saved
from malecns_sim.simulation.ground_contact import LEGS, foot_states, ground_contacts
from malecns_sim.simulation.physical_units import audit_units


@pytest.fixture(scope="module")
def compiled():
    return build_fly()


def test_existing_body_is_free_and_actuator_correspondence_is_complete(compiled):
    model = compiled.model
    audit = audit_units(model)
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert audit["compiled"]["gravity_model_mm_s2"] == [0, 0, -9810]
    assert len(audit["actuator_correspondence"]) == 42
    assert len({row["joint_name"] for row in audit["actuator_correspondence"]}) == 42
    assert audit["model_convention"]["si_torque_conversion"] is None


def test_contact_reader_only_counts_plane_and_reports_six_distal_legs(compiled):
    model, data = compiled.model, compiled.data
    for _ in range(1000):
        mujoco.mj_step(model, data)
    rows = ground_contacts(model, data)
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    assert rows
    assert all(ground in (row["geom1"], row["geom2"]) for row in rows)
    assert all(row["normal_force_model"] >= 0 for row in rows)
    assert {row["leg"] for row in foot_states(model, data)} == {leg.upper() for leg in LEGS}


def test_passive_drop_records_gravity_contacts_and_replays(tmp_path):
    output = tmp_path / "drop"
    report = run("passive_drop", output)
    assert report["execution_mode"] == "PASSIVE_PHYSICS"
    assert report["actuation_disabled"]
    assert report["episodes"][0]["root_drop_mm"] > 0
    assert report["ground_contact_rows"] > 0
    assert set(report["episodes"][0]["contacted_legs"]) == {leg.upper() for leg in LEGS}
    assert np.isfinite(pd.read_parquet(output / "body_states.parquet")["root_z_mm"]).all()
    recorded = pd.read_parquet(output / "body_states.parquet").iloc[0]
    reconstructed = build_fly()
    with np.load(output / "replay.npz", allow_pickle=False) as replay:
        reconstructed.data.qpos[:] = replay["qpos"][0]
        reconstructed.data.qvel[:] = replay["qvel"][0]
    mujoco.mj_forward(reconstructed.model, reconstructed.data)
    root_body = int(reconstructed.model.jnt_bodyid[0])
    assert recorded["com_z_mm"] == pytest.approx(reconstructed.data.subtree_com[root_body, 2])
    assert json.loads((output / "provenance.json").read_text())["neural_model"] is None
    with pytest.raises(FileExistsError):
        run("passive_drop", output)
    replay = render_saved(output, tmp_path / "replayed", frames=2)
    assert replay["frame_count"] == 2
    assert (tmp_path / "replayed" / "replay.gif").exists()


def test_all_actuators_have_measured_physical_effect(tmp_path):
    output = tmp_path / "individual"
    report = run("individual_actuators", output)
    assert report["tested_actuator_count"] == 42
    effects = [abs(row["joint_effect_vs_neutral_rad"]) for row in report["episodes"][1:]]
    assert len(effects) == 42
    assert min(effects) > 1e-6
    states = pd.read_parquet(output / "actuators_states.parquet")
    assert states["control_source"].eq("REFERENCE_CONTROLLED").any()
    assert states["control_source"].eq("NEUTRAL_POSITION_HOLD").any()


def test_six_tibia_commands_are_distinct_from_neutral_hold(tmp_path):
    report = run("multi_actuator", tmp_path / "multi")
    assert report["tested_actuator_count"] == 6
    assert report["measurably_moved_actuators"] == 6
    assert len(report["episodes"]) == 2
    assert len(report["episodes"][1]["joint_effects_vs_neutral_rad"]) == 6


def test_profile_rejects_uncontrolled_runtime(tmp_path):
    profile = load_profile(Path("configs/physics/free_body_validation_v1.yaml"))
    assert profile["root_mode"] == "free"
    text = Path("configs/physics/free_body_validation_v1.yaml").read_text(encoding="utf-8")
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace("duration_ms: 100.0", "duration_ms: 1000.0"))
    with pytest.raises(ValueError, match="safety guard"):
        load_profile(path)


def test_platform_compare_accepts_repeated_physics_and_rejects_profile_mismatch(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    run("initial_pose", left)
    run("initial_pose", right)
    assert compare_runs(left, right)["passed"]
    provenance_path = right / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["profile_sha256"] = "mismatch"
    provenance_path.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="profiles differ"):
        compare_runs(left, right)


def test_physical_safety_guard_stops_runaway_root(compiled):
    config = load_profile(Path("configs/physics/free_body_validation_v1.yaml"))
    original = float(compiled.data.qpos[0])
    try:
        compiled.data.qpos[0] = config["safety"]["max_abs_root_position_mm"] + 1
        with pytest.raises(RuntimeError, match="ABORTED_SAFETY_LIMIT"):
            _check_safety(compiled, config)
    finally:
        compiled.data.qpos[0] = original
