"""Standing physics gates use actual free-root and contact measurements."""

import json

import numpy as np
import pandas as pd
import pytest

from malecns_sim.simulation.standing import run, support_margin


def test_support_polygon_signed_margin():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert support_margin(square, (0.5, 0.5)) == pytest.approx(0.5)
    assert support_margin(square, (2, 0.5)) < 0
    assert support_margin(square[:2], (0.5, 0)) is None


def test_reference_pose_supports_weight_and_passive_control_fails(tmp_path):
    standing = run("reference", 1000, tmp_path / "standing")
    passive = run("passive", 500, tmp_path / "passive")
    assert standing["standing_gate_passed"]
    assert standing["metrics"]["min_supporting_feet"] >= 3
    assert standing["metrics"]["min_com_support_margin_mm"] > 0
    assert 0.8 < standing["metrics"]["mean_weight_support_ratio"] < 1.2
    assert standing["metrics"]["max_nonfoot_ground_contacts"] == 0
    assert not passive["standing_gate_passed"]
    states = pd.read_parquet(tmp_path / "standing" / "standing_states.parquet")
    assert np.isfinite(states[["com_x_mm", "com_y_mm", "com_z_mm"]]).all().all()
    provenance = json.loads((tmp_path / "standing" / "provenance.json").read_text())
    assert provenance["neural_model"] is None
    with pytest.raises(FileExistsError):
        run("reference", 1000, tmp_path / "standing")
