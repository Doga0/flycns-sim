"""RF mapping identity is checked against released annotations, never mirrored IDs."""

from pathlib import Path

import pytest

from malecns_sim.bridge.mapping import load_policy, resolve_mapping
from malecns_sim.bridge.sensory.mapping import load_policy as sensory_policy
from malecns_sim.bridge.sensory.mapping import resolve_mapping as resolve_sensory
from malecns_sim.io.catalogue import IOCatalog
from malecns_sim.simulation.fly import build_fly


@pytest.mark.io_catalogue
def test_explicit_rf_population_matches_released_anatomy():
    catalogue = IOCatalog.load(Path("data/processed/malecns-v1.0/published-v1/io-v1"))
    sim = build_fly()
    motor = resolve_mapping(load_policy("configs/bridge/rf_tibia_v1.yaml"), catalogue, sim)
    sensory = resolve_sensory(
        sensory_policy("configs/bridge/sensory_rf_tibia_v1.yaml"), catalogue, sim
    )
    assert len(motor.rows) == 7
    assert len(sensory.rows) == 13
    assert all(row["side"] == "R" for row in (*motor.rows, *sensory.rows))
    assert set(sensory.channels[0]["nodes"]).isdisjoint(motor.motor_identity)
    assert motor.channels[0]["body"]["leg"] == "RF"
