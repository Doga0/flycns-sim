"""Independent endpoint resolution, explicit coverage and artificial replay provenance."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from malecns_sim.bridge.closed_loop.channels import Channel, ChannelRegistry, MultiJointMuJoCoBody
from malecns_sim.bridge.closed_loop.clocks import Clocks
from malecns_sim.bridge.closed_loop.multi_runner import resolve_channels
from malecns_sim.bridge.controlled_replay import DEFAULT_PROTOCOL, LEGS, make_trace
from malecns_sim.bridge.motor_coverage import audit_coverage
from malecns_sim.bridge.motor_observation import CONFIG, case_config
from malecns_sim.cns.graph.store import file_hashes
from malecns_sim.io.catalogue import IOCatalog
from malecns_sim.io.inspect import DEFAULT_CATALOGUE
from malecns_sim.simulation.fly import build_fly


def test_controlled_protocol_routes_membership_windows_and_antagonists():
    mapping = SimpleNamespace(
        channels=[
            {"body": {"leg": leg}, "groups": {"flexor": [2 * i], "extensor": [2 * i + 1]}}
            for i, leg in enumerate(LEGS)
        ],
        motor_identity={i: i + 100 for i in range(12)},
    )
    protocol = yaml.safe_load(DEFAULT_PROTOCOL.read_text())
    assert make_trace(mapping, protocol, "baseline") == []
    single = make_trace(mapping, protocol, "LF")
    assert {r["node_index"] for r in single} == {0, 1}
    assert all(r["body_id"] == r["node_index"] + 100 for r in single)
    tripod = make_trace(mapping, protocol, "alternating_tripod")
    assert {r["node_index"] for r in tripod if 100 <= r["t_ms"] < 300} == {0, 4, 8}
    assert {r["node_index"] for r in tripod if 300 <= r["t_ms"] < 500} == {2, 6, 10}
    both = make_trace(mapping, protocol, "coactivation")
    assert {r["node_index"] for r in both if r["t_ms"] == 100} == set(range(12))
    assert max(r["t_ms"] for r in both) < 800
    with pytest.raises(ValueError, match="Unknown"):
        make_trace(mapping, protocol, "walking")


def test_observation_cases_never_add_artificial_motor_events():
    config = yaml.safe_load(CONFIG.read_text())
    baseline = case_config(config, "no_input")
    assert baseline["sensory_channels"] == [] and baseline["perturbations"] == []
    assert len(baseline["motor_channels"]) == 6
    left = case_config(config, "lf_input")
    assert left["sensory_clamped_channels"] == ["rf_tibia"]
    assert {p["channel"] for p in left["perturbations"]} == {"lf_tibia"}
    assert case_config(config, "motor_clamp")["mode"] == "motor_clamp"
    assert len(config["sensory_channels"]) == 2  # source profile not mutated


@pytest.mark.io_catalogue
def test_released_mapping_resolves_independent_directions_and_coverage(tmp_path):
    import pyarrow.parquet as pq

    config = yaml.safe_load(CONFIG.read_text())
    catalogue, sim = IOCatalog.load(DEFAULT_CATALOGUE), build_fly()
    graph_hash = file_hashes(DEFAULT_CATALOGUE.parent / "manifest.json")
    cat_hash = file_hashes(DEFAULT_CATALOGUE / "manifest.json")

    def resolve(cfg):
        channels, _ = resolve_channels(
            cfg, catalogue, sim, graph_hash, cat_hash, lambda label, fn, *args: fn(*args)
        )
        return ChannelRegistry(channels, sensory_dt_ms=1, motor_dt_ms=10)

    registry = resolve(config)
    assert len(registry.motor_channels) == 6
    assert len(registry.sensory_channels) == 2
    assert len(registry.motor_mapping().rows) == 49
    body = MultiJointMuJoCoBody(sim, registry, Clocks(0.1, 0.1, 1, 10), config["safety"])
    assert len(body.read()) == 6
    # Independently named sensory endpoints on the same joint preserve motor guards.
    endpoints = [Channel(c.name, motor=c.motor) for c in registry.motor_channels]
    endpoints += [Channel("zz_" + c.name, sensory=c.sensory) for c in registry.sensory_channels]
    independent = ChannelRegistry(endpoints, sensory_dt_ms=1, motor_dt_ms=10)
    shifted = build_fly()
    joint = registry.motor_channels[0].joint
    shifted.data.qpos[body.readers[joint].qpos_address] += 0.1
    alias_body = MultiJointMuJoCoBody(
        shifted, independent, Clocks(0.1, 0.1, 1, 10), config["safety"]
    )
    assert alias_body.neutrals == body.neutrals
    sensory_only = copy.deepcopy(config)
    sensory_only["motor_channels"] = []
    sensory = resolve(sensory_only)
    assert not sensory.motor_mapping().channels
    assert len(sensory.input_gains) == 36
    assert (
        len(
            MultiJointMuJoCoBody(
                build_fly(), sensory, Clocks(0.1, 0.1, 1, 10), config["safety"]
            ).read()
        )
        == 2
    )
    bad = copy.deepcopy(config)
    bad["motor_channels"][0]["id"] = "invented"
    sim = build_fly()  # Controller installs bounds; resolve artifacts before that mutation.
    with pytest.raises(ValueError, match="absent"):
        resolve(bad)
    mapping_dir = Path(config["motor_channels"][0]["mapping"])
    result = audit_coverage(mapping_dir, DEFAULT_CATALOGUE, tmp_path / "coverage")
    assert result["mapped_motor_neurons"] == 49
    assert result["mapped_actuators"] == 6 and result["body_actuators"] == 42
    assert len(result["unmapped_actuators"]) == 36
    assert pq.read_table(tmp_path / "coverage/motor_neurons.parquet").num_rows == 815
    with pytest.raises(FileExistsError):
        audit_coverage(mapping_dir, DEFAULT_CATALOGUE, tmp_path / "coverage")


def test_endpoint_without_either_direction_is_rejected():
    with pytest.raises(ValueError, match="explicit"):
        ChannelRegistry([Channel("empty")], sensory_dt_ms=1, motor_dt_ms=10)


def test_real_cns_observation_refuses_failed_lf_gate(tmp_path, monkeypatch):
    from malecns_sim.bridge import motor_observation

    monkeypatch.setattr(motor_observation, "compare", lambda *args: {"passed": False})

    def forbidden(*args):
        raise AssertionError("Neural run must not start before the LF gate passes")

    monkeypatch.setattr(motor_observation, "run_experiment", forbidden)
    with pytest.raises(ValueError, match="regression"):
        motor_observation.run_observation({}, "bilateral", tmp_path / "new", "gate", "reference")
    assert not (tmp_path / "new").exists()
