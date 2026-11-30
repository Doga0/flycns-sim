"""Explicit multi-channel routing around one persistent neural and body state."""

from dataclasses import dataclass

import mujoco
import pyarrow as pa

from malecns_sim.bridge.closed_loop.clocks import steps
from malecns_sim.bridge.closed_loop.scheduler import SafetyLimit
from malecns_sim.bridge.controller import BodyController
from malecns_sim.bridge.mapping import MotorMapping
from malecns_sim.bridge.sensory.body_state import JointStateReader
from malecns_sim.bridge.sensory.encoder import SensoryEncoder, SensoryInput
from malecns_sim.simulation.smoke_test import check_state


@dataclass(frozen=True)
class Channel:
    """One reviewed sensory/motor pair; no body IDs are inferred here."""

    name: str
    sensory: object
    motor: MotorMapping


class ChannelRegistry:
    """Reject collisions before scheduling and order channels independently of YAML order."""

    def __init__(self, channels, *, sensory_dt_ms, motor_dt_ms):
        self.channels = tuple(sorted(channels, key=lambda c: c.name))
        if not self.channels or len({c.name for c in self.channels}) != len(self.channels):
            raise ValueError("Channels must have distinct names")
        seen_nodes, seen_motors, seen_actuators, seen_names, seen_joints = (
            set(),
            set(),
            set(),
            set(),
            set(),
        )
        for channel in self.channels:
            if not channel.sensory.channels or len(channel.motor.channels) != 1:
                raise ValueError("Each active channel needs sensory and one motor mapping")
            if (
                channel.sensory.sensory_dt_ms != sensory_dt_ms
                or channel.motor.control_dt_ms != motor_dt_ms
            ):
                raise ValueError("Channel clock differs from scheduler clock")
            motor = channel.motor.channels[0]
            sensory_names = [s["name"] for s in channel.sensory.channels]
            nodes = [n for s in channel.sensory.channels for n in s["nodes"]]
            if any(
                s["source"]["joint"] != motor["body"]["joint_name"]
                for s in channel.sensory.channels
            ):
                raise ValueError("Sensory/motor joint differs within channel")
            motor_nodes = {r["node_index"] for r in channel.motor.rows}
            actuator = motor["body"]["actuator_name"]
            if (
                len(nodes) != len(set(nodes))
                or seen_nodes & set(nodes)
                or seen_motors & motor_nodes
                or actuator in seen_actuators
                or motor["body"]["joint_name"] in seen_joints
                or len(sensory_names) != len(set(sensory_names))
                or seen_names & set(sensory_names)
                or motor["name"] in seen_names
            ):
                raise ValueError("Channel node, name or actuator collision")
            seen_nodes.update(nodes)
            seen_motors.update(motor_nodes)
            seen_actuators.add(actuator)
            seen_joints.add(motor["body"]["joint_name"])
            seen_names.update((*sensory_names, motor["name"]))
        self.input_gains = {
            n: s["encoder"]["gain_mv"]
            for c in self.channels
            for s in c.sensory.channels
            for n in s["nodes"]
        }
        self.motor_by_actuator = {
            c.motor.channels[0]["body"]["actuator_name"]: c.name for c in self.channels
        }
        self.joints = {c.name: c.motor.channels[0]["body"]["joint_name"] for c in self.channels}
        self.channel_by_source = {
            s["name"]: c.name for c in self.channels for s in c.sensory.channels
        }

    def encoder(self, *, mode, seed):
        return MultiChannelEncoder(self, mode=mode, seed=seed)

    def motor_mapping(self):
        first = self.channels[0].motor
        identity = {}
        for channel in self.channels:
            for node, body in channel.motor.motor_identity.items():
                if node in identity and identity[node] != body:
                    raise ValueError("Motor node identity collision")
                identity[node] = body
        return MotorMapping(
            first.policy,
            tuple(c.motor.channels[0] for c in self.channels),
            tuple(row for c in self.channels for row in c.motor.rows),
            identity,
        )


class MultiChannelEncoder:
    """All encoders consume the same pre-step body snapshot in stable channel order."""

    def __init__(self, registry, *, mode, seed):
        self.channels = registry.channels
        self.encoders = {
            c.name: SensoryEncoder(c.sensory, mode=mode, seed=seed) for c in self.channels
        }
        self.channel_names = frozenset(self.encoders)
        self.channel_by_source = registry.channel_by_source

    def encode(self, states, start, end) -> SensoryInput:
        if not isinstance(states, dict):
            raise ValueError("Multi-channel encoder requires a joint-state snapshot")
        activity, spikes = [], []
        for channel in self.channels:
            state = states.get(channel.motor.channels[0]["body"]["joint_name"])
            if state is None:
                raise ValueError(f"Missing body state for {channel.name}")
            result = self.encoders[channel.name].encode(state, start, end)
            activity.append(result.activity)
            spikes.append(result.spikes)
        first = self.encoders[self.channels[0].name]
        return SensoryInput(
            pa.concat_tables(activity), pa.concat_tables(spikes), first.mode, first.seed
        )


class MultiJointMuJoCoBody:
    """Read and guard every mapped joint while stepping one MuJoCo model."""

    def __init__(self, sim, registry, clocks, safety, perturbations=()):
        self.sim, self.clocks, self.safety = sim, clocks, safety
        mapping = registry.motor_mapping()
        self.controller = BodyController(mapping, sim.model)
        self.readers = {}
        self.neutrals = {}
        self.perturbations = tuple(perturbations)
        self.torque_dofs = [p.dof(sim.model) for p in self.perturbations]
        if len(set(self.torque_dofs)) != len(self.torque_dofs):
            raise ValueError("Duplicate external torque joint")
        for channel in registry.channels:
            motor = channel.motor.channels[0]
            joint, actuator = motor["body"]["joint_name"], motor["body"]["actuator_name"]
            self.readers[joint] = JointStateReader(sim.model, joint, actuator)
            self.neutrals[joint] = motor["body"]["neutral_position"]

    @property
    def time_ms(self):
        return float(self.sim.data.time * 1000)

    def read(self):
        states = {joint: reader.read(self.sim.data) for joint, reader in self.readers.items()}
        for joint, state in states.items():
            if (
                abs(state.joint_position_rad - self.neutrals[joint])
                > self.safety["max_abs_joint_offset_rad"]
            ):
                raise SafetyLimit("max_abs_joint_offset_rad")
            if abs(state.joint_velocity_rad_s) > self.safety["max_abs_velocity_rad_s"]:
                raise SafetyLimit("max_abs_velocity_rad_s")
        return states

    def advance(self, duration_ms):
        for _ in range(steps(duration_ms, self.clocks.physics_dt_ms)):
            for torque, dof in zip(self.perturbations, self.torque_dofs):
                self.sim.data.qfrc_applied[dof] = torque.torque_at(self.time_ms)
            mujoco.mj_step(self.sim.model, self.sim.data)
            check_state(self.sim)
            self.read()
        for dof in self.torque_dofs:
            self.sim.data.qfrc_applied[dof] = 0.0

    def apply(self, command):
        self.controller.apply(command, self.sim.data)

    def external_torque_at(self, time_ms):
        return sum(p.torque_at(time_ms) for p in self.perturbations)

    def joint_torque_at(self, joint, time_ms):
        return sum(p.torque_at(time_ms) for p in self.perturbations if p.joint == joint)
