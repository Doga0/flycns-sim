"""Two physical channels share one synthetic Brian2 connectome and causal clock."""

from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from malecns_sim.bridge.closed_loop.channels import (
    Channel,
    ChannelRegistry,
    MultiJointMuJoCoBody,
)
from malecns_sim.bridge.closed_loop.clocks import Clocks
from malecns_sim.bridge.closed_loop.multi_recorder import save_multichannel
from malecns_sim.bridge.closed_loop.perturbation import JointTorque
from malecns_sim.bridge.closed_loop.runtime_profile import RuntimeProfile
from malecns_sim.bridge.closed_loop.scheduler import ClosedLoopScheduler
from malecns_sim.bridge.decoder import MotorDecoder
from malecns_sim.bridge.mapping import MotorMapping
from malecns_sim.bridge.motor_catalogue import body_actuators
from malecns_sim.bridge.sensory.body_state import BodyState
from malecns_sim.bridge.sensory.encoder import SensoryEncoder
from malecns_sim.bridge.sensory.mapping import SensoryMapping
from malecns_sim.neural.backends.base import NeuralGraph
from malecns_sim.neural.backends.brian2_lif import Brian2LIFBackend
from malecns_sim.neural.stimulus import Stimulus
from malecns_sim.simulation.fly import build_fly


class TwoJointBody:
    def __init__(self):
        self.time_ms = 0.0
        self.q = {"joint_a": 0.0, "joint_b": 0.0}
        self.target = dict(self.q)
        self.applied = []

    def read(self):
        return {
            name: BodyState(self.time_ms, name, value, 0.0, self.target[name])
            for name, value in self.q.items()
        }

    def advance(self, duration_ms):
        for name in self.q:
            self.q[name] += (self.target[name] - self.q[name]) * 0.1
        self.time_ms += duration_ms

    def apply(self, command):
        name = command.actuator_name.removeprefix("act_")
        self.target[name] = command.target
        self.applied.append((command.t_ms, name, command.target))

    def external_torque_at(self, _t):
        return 0.0


def channel(name, sensory_node, flexor_node, extensor_node):
    joint = f"joint_{name}"
    sensory = SensoryMapping(
        {"sensory_dt_ms": 1.0},
        (
            {
                "name": f"source_{name}",
                "source": {"joint": joint, "signal": "position"},
                "nodes": [sensory_node],
                "encoder": {
                    "type": "linear_position_encoder_v1",
                    "min_value": 0.0,
                    "max_value": 1.0,
                    "min_rate_hz": 1000.0,
                    "max_rate_hz": 1000.0,
                    "gain_mv": 68.75,
                },
            },
        ),
        ({"node_index": sensory_node, "body_id": sensory_node + 10},),
        {sensory_node: sensory_node + 10},
    )
    motor = MotorMapping(
        {"control_dt_ms": 10.0},
        (
            {
                "name": name,
                "body": {
                    "joint_name": joint,
                    "actuator_name": f"act_{joint}",
                    "neutral_position": 0.0,
                },
                "groups": {"flexor": [flexor_node], "extensor": [extensor_node]},
                "decoder": {
                    "tau_ms": 20.0,
                    "r0_hz": 0.0,
                    "rmax_hz": 100.0,
                    "gain_rad": 0.2,
                    "extensor_direction": 1,
                    "max_delta_rad": 0.2,
                },
                "minimum": -0.3,
                "maximum": 0.3,
            },
        ),
        tuple({"node_index": node, "body_id": node + 10} for node in (flexor_node, extensor_node)),
        {node: node + 10 for node in (2, 3, 4, 5)},
    )
    return Channel(name, sensory, motor)


def make_run(
    order=("a", "b"),
    *,
    sensory_clamps=(),
    motor_clamps=(),
    mode="feedback_on",
    profile=None,
    layout="paired",
    recorded=(),
    external=False,
):
    channels = {"a": channel("a", 0, 2, 3), "b": channel("b", 1, 4, 5)}
    endpoints = []
    for name in order:
        c = channels[name]
        if layout == "paired":
            endpoints.append(c)
        else:
            if layout in {"independent", "sensory"}:
                endpoints.append(Channel(name + "_input", sensory=c.sensory))
            if layout in {"independent", "motor"}:
                endpoints.append(Channel(name, motor=c.motor))
    registry = ChannelRegistry(endpoints, sensory_dt_ms=1, motor_dt_ms=10)
    # Each sensory cell drives the OTHER channel's extensor through the shared CNS.
    graph = NeuralGraph(
        np.arange(10, 16, dtype=np.uint64),
        np.arange(6, dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([5, 3], dtype=np.int32),
        np.array([1000, 1000], dtype=np.uint32),
        ["acetylcholine"] * 6,
        {},
    )
    neural = Brian2LIFBackend(graph, seed=42)
    if registry.input_gains:
        neural.configure_event_input(
            list(registry.input_gains), list(registry.input_gains.values())
        )
    if external:
        neural.schedule(
            Stimulus(
                (0, 1),
                type="spikes",
                times_ms=(0, 4, 8, 12, 16),
                start_ms=0,
                stop_ms=20,
                gain_mv=68.75,
            )
        )
    body = TwoJointBody()
    scheduler = ClosedLoopScheduler(
        body=body,
        neural=neural,
        encoder=registry.encoder(mode="explicit_spikes", seed=42),
        decoder=MotorDecoder(registry.motor_mapping()),
        clocks=Clocks(0.1, 0.1, 1, 10),
        safety={
            "max_duration_ms": 100,
            "max_sensory_rate_hz": 2000,
            "max_motor_rate_hz": 2000,
            "max_total_spikes_per_ms": 10000,
        },
        node_identity={n: n + 10 for n in range(6)},
        input_gains=registry.input_gains,
        mode=mode,
        sensory_clamped_channels=sensory_clamps,
        motor_clamped_channels=motor_clamps,
        measure_performance=True,
        recorded_motor=recorded,
    )
    if profile is not None:
        profile.bind(scheduler, graph)
    scheduler.run(20)
    return scheduler


def test_independent_endpoints_preserve_causality_and_support_one_way_runs(tmp_path):
    paired = make_run()
    independent = make_run(layout="independent")
    assert paired.sensory_events == independent.sensory_events
    assert paired.neural_spikes == independent.neural_spikes
    assert paired.motor_commands == independent.motor_commands
    assert paired.body.q == independent.body.q
    sensory = make_run(layout="sensory")
    assert sensory.neural.total_spikes > 0
    assert sensory.sensory_events and not sensory.motor_commands
    assert sensory.body.q == {"joint_a": 0.0, "joint_b": 0.0}
    report = save_multichannel(
        tmp_path / "sensory_only", sensory, {}, wall_seconds=1, peak_rss_bytes=None
    )
    assert report["motor_channels"] == []
    assert report["sensory_channels"] == ["a_input", "b_input"]
    motor = make_run(layout="motor")
    assert not motor.sensory_events and motor.neural.total_spikes == 0
    assert motor.motor_commands and all(r["source_activity"] == 0 for r in motor.motor_commands)
    driven = make_run(layout="motor", external=True)
    assert not driven.sensory_events and driven.neural.total_spikes > 0
    assert driven.motor_activity and all(q > 0 for q in driven.body.q.values())
    replay = make_run(
        layout="motor",
        mode="motor_only",
        recorded=[
            {"t_ms": t, "node_index": n, "body_id": n + 10} for t in range(10) for n in (3, 5)
        ],
    )
    assert all(q > 0 for q in replay.body.q.values())
    clamped = make_run(layout="independent", sensory_clamps=("a_input",))
    assert clamped.body.q["joint_b"] == 0
    assert clamped.body.q["joint_a"] > 0


def test_observation_preserves_closed_loop_routing_and_physics(tmp_path):
    plain = make_run()
    with RuntimeProfile() as profile:
        measured = make_run(profile=profile)
        profile.finish(tmp_path, duration_ms=20)
    assert plain.sensory_events == measured.sensory_events
    assert plain.neural_spikes == measured.neural_spikes
    assert plain.motor_commands == measured.motor_commands
    assert plain.body.q == measured.body.q
    assert measured.motor_activity  # Active routing rather than a silent-network check.


def test_cross_channel_routing_order_clamp_and_reproduction(tmp_path):
    first = make_run()
    reversed_order = make_run(("b", "a"))
    repeated = make_run()
    assert first.status == "COMPLETED"
    assert first.sensory_events == reversed_order.sensory_events == repeated.sensory_events
    assert first.neural_spikes == reversed_order.neural_spikes == repeated.neural_spikes
    assert first.motor_commands == reversed_order.motor_commands == repeated.motor_commands
    assert {r["node_index"] for r in first.motor_activity} >= {3, 5}
    assert len(first.sensory_events) == 40
    assert first.body.q["joint_a"] > 0 and first.body.q["joint_b"] > 0
    assert all(t >= 10 for t, _, _ in first.body.applied)
    assert first.drift_max < 1e-7
    assert first.perf_ms["neural_advance"] > 0

    clamped = make_run(motor_clamps=("a",))
    assert clamped.body.q["joint_a"] == 0
    assert clamped.body.q["joint_b"] > 0
    assert any(r["channel"] == "a" and not r["applied"] for r in clamped.motor_commands)
    sensory_clamped = make_run(sensory_clamps=("a",))
    assert sensory_clamped.body.q["joint_b"] == 0
    assert sensory_clamped.body.q["joint_a"] > 0
    assert sum(r["injected"] for r in sensory_clamped.sensory_events) == 20
    global_clamp = make_run(mode="motor_clamp")
    assert global_clamp.body.q == {"joint_a": 0.0, "joint_b": 0.0}
    assert not any(r["applied"] for r in global_clamp.motor_commands)
    report = save_multichannel(
        tmp_path / "synthetic",
        first,
        {"graph": "six-node synthetic"},
        wall_seconds=1.0,
        peak_rss_bytes=None,
    )
    assert report["channels"] == ["a", "b"]
    assert (tmp_path / "synthetic" / "channel_timeline.parquet").exists()


def test_channel_collision_and_unknown_clamp():
    a = channel("a", 0, 2, 3)
    with pytest.raises(ValueError, match="distinct names"):
        ChannelRegistry((a, a), sensory_dt_ms=1, motor_dt_ms=10)
    with pytest.raises(ValueError, match="clock"):
        ChannelRegistry((a,), sensory_dt_ms=2, motor_dt_ms=10)
    with pytest.raises(ValueError, match="collision"):
        ChannelRegistry((a, channel("b", 0, 4, 5)), sensory_dt_ms=1, motor_dt_ms=10)
    b = channel("b", 1, 4, 5)
    b.motor.channels[0]["body"]["actuator_name"] = "act_joint_a"
    with pytest.raises(ValueError, match="collision"):
        ChannelRegistry((a, b), sensory_dt_ms=1, motor_dt_ms=10)
    second_source = {
        **a.sensory.channels[0],
        "name": "source_a_velocity",
        "nodes": [6],
    }
    extra = SensoryMapping(
        a.sensory.policy,
        (*a.sensory.channels, second_source),
        a.sensory.rows,
        a.sensory.sensory_identity,
    )
    registry = ChannelRegistry((Channel("a", extra, a.motor),), sensory_dt_ms=1, motor_dt_ms=10)
    assert set(registry.input_gains) == {0, 6}


def test_one_channel_router_matches_existing_encoder_and_scheduler():
    single = channel("a", 0, 2, 3)
    registry = ChannelRegistry((single,), sensory_dt_ms=1, motor_dt_ms=10)
    graph = NeuralGraph(
        np.arange(10, 14, dtype=np.uint64),
        np.arange(4, dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([3], dtype=np.int32),
        np.array([1000], dtype=np.uint32),
        ["acetylcholine"] * 4,
        {},
    )

    def run(multi):
        neural = Brian2LIFBackend(graph, seed=42)
        neural.configure_event_input([0], [68.75])
        body = TwoJointBody()
        body.q = {"joint_a": 0.0}
        body.target = dict(body.q)
        if not multi:
            body.read = lambda: next(iter(TwoJointBody.read(body).values()))
        scheduler = ClosedLoopScheduler(
            body=body,
            neural=neural,
            encoder=(
                registry.encoder(mode="explicit_spikes", seed=42)
                if multi
                else SensoryEncoder(single.sensory, mode="explicit_spikes", seed=42)
            ),
            decoder=MotorDecoder(registry.motor_mapping()),
            clocks=Clocks(0.1, 0.1, 1, 10),
            safety={
                "max_duration_ms": 100,
                "max_sensory_rate_hz": 2000,
                "max_motor_rate_hz": 2000,
                "max_total_spikes_per_ms": 10000,
            },
            node_identity={n: n + 10 for n in range(4)},
            input_gains={0: 68.75},
        ).run(20)
        return scheduler

    legacy, multi = run(False), run(True)
    assert legacy.status == multi.status == "COMPLETED"
    assert legacy.sensory_events == multi.sensory_events
    assert legacy.neural_spikes == multi.neural_spikes
    assert legacy.body_states == multi.body_states
    for old, new in zip(legacy.motor_commands, multi.motor_commands):
        assert all(old[key] == value for key, value in new.items() if key != "channel")


def test_two_real_mujoco_joints_with_one_synthetic_cns():
    sim = build_fly()
    inventory = body_actuators(sim)
    names = {
        "a": "fly/lf_trochanterfemur-lf_tibia-pitch-position",
        "b": "fly/rf_trochanterfemur-rf_tibia-pitch-position",
    }
    channels = []
    for name, actuator_name in names.items():
        item = channel(
            name, 0 if name == "a" else 1, 2 if name == "a" else 4, 3 if name == "a" else 5
        )
        body = asdict(inventory[actuator_name])
        item.motor.channels[0]["body"] = body
        item.motor.channels[0]["minimum"] = body["neutral_position"] - 0.3
        item.motor.channels[0]["maximum"] = body["neutral_position"] + 0.3
        item.sensory.channels[0]["source"]["joint"] = body["joint_name"]
        channels.append(item)
    registry = ChannelRegistry(channels, sensory_dt_ms=1, motor_dt_ms=10)
    graph = NeuralGraph(
        np.arange(10, 16, dtype=np.uint64),
        np.arange(6, dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([5, 3], dtype=np.int32),
        np.array([1000, 1000], dtype=np.uint32),
        ["acetylcholine"] * 6,
        {},
    )
    neural = Brian2LIFBackend(graph, seed=42)
    neural.configure_event_input(list(registry.input_gains), list(registry.input_gains.values()))
    clocks = Clocks(0.1, 0.1, 1, 10)
    safety = {
        "max_duration_ms": 100,
        "max_abs_joint_offset_rad": 1,
        "max_abs_velocity_rad_s": 1000,
        "max_sensory_rate_hz": 2000,
        "max_motor_rate_hz": 2000,
        "max_total_spikes_per_ms": 10000,
    }
    loads = [
        JointTorque.from_config(
            {
                "type": "step_torque",
                "joint": joint,
                "amplitude_nm": amplitude,
                "start_ms": 0.0,
                "hold_duration_ms": 10.0,
            },
            sim.model,
        )
        for joint, amplitude in zip(registry.joints.values(), (1.0, -2.0))
    ]
    with pytest.raises(ValueError, match="Duplicate external torque"):
        MultiJointMuJoCoBody(sim, registry, clocks, safety, [loads[0], loads[0]])
    body = MultiJointMuJoCoBody(sim, registry, clocks, safety, loads)
    scheduler = ClosedLoopScheduler(
        body=body,
        neural=neural,
        encoder=registry.encoder(mode="explicit_spikes", seed=42),
        decoder=MotorDecoder(registry.motor_mapping()),
        clocks=clocks,
        safety=safety,
        node_identity={n: n + 10 for n in range(6)},
        input_gains=registry.input_gains,
    ).run(20)
    assert scheduler.status == "COMPLETED"
    assert set(body.read()) == set(registry.joints.values())
    assert {row["actuator_name"] for row in scheduler.motor_commands} == set(names.values())
    assert all(row["end_ms"] == scheduler.time_ms for row in scheduler.channel_timeline[-2:])
    assert {row["external_torque_nm"] for row in scheduler.channel_timeline[:2]} == {1.0, -2.0}
    assert not np.any(sim.data.qfrc_applied)


def test_feedback_off_records_typed_empty_events(tmp_path):
    scheduler = make_run(mode="feedback_off")
    assert scheduler.status == "COMPLETED"
    save_multichannel(
        tmp_path / "off",
        scheduler,
        {"graph": "six-node synthetic"},
        wall_seconds=1.0,
        peak_rss_bytes=None,
    )
    events = pq.read_table(tmp_path / "off" / "sensory_events.parquet")
    assert events.num_rows == 0
    assert events.schema.field("body_id").type == pa.uint64()
