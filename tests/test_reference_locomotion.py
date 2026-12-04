"""Reference locomotion keeps its body and output boundaries explicit."""

import json

import numpy as np
import pandas as pd
import pytest

from malecns_sim.simulation.locomotion import PROFILE, build_locomotion_body, load_profile, run
from malecns_sim.simulation.locomotion_report import compare


def test_locomotion_body_has_independent_adhesion_channels():
    config, _ = load_profile(PROFILE)
    sim, _ = build_locomotion_body(config)
    assert sim.mj_model.nu == 48
    assert sim.mj_model.nq > sim.mj_model.nv
    assert all(
        "adhesion" in name for name in [sim.mj_model.actuator(i).name for i in range(42, 48)]
    )


def test_short_reference_run_is_finite_and_deterministic(tmp_path):
    config, _ = load_profile(PROFILE)
    config["duration_ms"] = 20
    profile = tmp_path / "short.yaml"
    import yaml

    profile.write_text(yaml.safe_dump(config), encoding="utf-8")
    first = run(profile, tmp_path / "first")
    second = run(profile, tmp_path / "second")
    assert first == second
    with np.load(tmp_path / "first" / "replay.npz") as replay:
        assert replay["ctrl"].shape[1] == 48
        assert np.isfinite(replay["qpos"]).all()
    assert (
        json.loads((tmp_path / "first" / "provenance.json").read_text())["control_source"]
        == "reference_cpg_no_cns"
    )
    with pytest.raises(FileExistsError):
        run(profile, tmp_path / "first")


def test_acceptance_requires_matched_runs_and_measured_swing(tmp_path):
    walk, stand = tmp_path / "walk", tmp_path / "stand"
    walk.mkdir()
    stand.mkdir()
    provenance = {
        "body_fingerprint": "same",
        "profile_sha256": "same",
        "initial_forward_xy": [1, 0],
        "seed": 42,
    }
    for directory in (walk, stand):
        (directory / "provenance.json").write_text(json.dumps(provenance))
    gait = {
        "condition": "cpg",
        "duration_ms": 2000,
        "forward_displacement_mm": 4,
        "forward_body_lengths": 2,
        "body_length_proxy_mm": 2,
        "contact_transitions": dict.fromkeys(("lf", "lm", "lh", "rf", "rm", "rh"), 2),
        "max_nonfoot_ground_contacts": 0,
        "mujoco_warning_count": 0,
        "min_root_height_mm": 0.8,
        "peak_abs_roll_pitch_rad": 0.1,
    }
    baseline = {"condition": "standing", "duration_ms": 2000, "forward_displacement_mm": 0.1}
    (walk / "report.json").write_text(json.dumps(gait))
    (stand / "report.json").write_text(json.dumps(baseline))
    frame = pd.DataFrame(
        {f"{leg}_ground": [True, False, True] for leg in gait["contact_transitions"]}
    )
    frame["t_ms"] = [0, 1000, 2000]
    for leg in gait["contact_transitions"]:
        frame[f"{leg}_phase_rad"] = [0, np.pi, 2 * np.pi]
    frame.to_parquet(walk / "telemetry.parquet")
    assert compare(walk, stand)["reference_walking_pass"]
    gait["contact_transitions"]["rf"] = 0
    (walk / "report.json").write_text(json.dumps(gait))
    assert not compare(walk, stand)["reference_walking_pass"]
    provenance["body_fingerprint"] = "different"
    (stand / "provenance.json").write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="provenance"):
        compare(walk, stand)
