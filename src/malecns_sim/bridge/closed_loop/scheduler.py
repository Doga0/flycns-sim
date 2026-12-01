"""Causal ticks: observe, encode, advance both systems, then apply next-window command."""

from time import perf_counter

import mujoco
import numpy as np
import pyarrow as pa

from malecns_sim.bridge.closed_loop.clocks import steps
from malecns_sim.simulation.smoke_test import check_state

SPIKE_SCHEMA = pa.schema(
    [
        ("t_ms", pa.float64()),
        ("node_index", pa.int32()),
        ("body_id", pa.uint64()),
    ]
)


class SafetyLimit(RuntimeError):
    """An engineering guard ended an experiment; partial artifacts must be retained."""


class MuJoCoBody:
    """The scheduler sees a body boundary, not MuJoCo address arithmetic."""

    def __init__(self, sim, reader, controller, clocks, safety, neutral, perturbation=None):
        self.sim, self.reader, self.controller = sim, reader, controller
        self.clocks, self.safety, self.neutral = clocks, safety, neutral
        self.perturbation = perturbation
        self.torque_dof = None if perturbation is None else perturbation.dof(sim.model)

    def external_torque_at(self, t_ms):
        return 0.0 if self.perturbation is None else self.perturbation.torque_at(t_ms)

    @property
    def time_ms(self):
        return float(self.sim.data.time * 1000)

    def read(self):
        state = self.reader.read(self.sim.data)
        if abs(state.joint_position_rad - self.neutral) > self.safety["max_abs_joint_offset_rad"]:
            raise SafetyLimit("max_abs_joint_offset_rad")
        if abs(state.joint_velocity_rad_s) > self.safety["max_abs_velocity_rad_s"]:
            raise SafetyLimit("max_abs_velocity_rad_s")
        return state

    def advance(self, duration_ms):
        for _ in range(steps(duration_ms, self.clocks.physics_dt_ms)):
            if self.torque_dof is not None:
                self.sim.data.qfrc_applied[self.torque_dof] = self.external_torque_at(self.time_ms)
            mujoco.mj_step(self.sim.model, self.sim.data)
            check_state(self.sim)
            self.read()
        if self.torque_dof is not None:
            self.sim.data.qfrc_applied[self.torque_dof] = 0.0

    def apply(self, command):
        self.controller.apply(command, self.sim.data)


class ClosedLoopScheduler:
    """Injectable interfaces keep orchestration independent of neural/encoder internals.

    modes: feedback_on, feedback_off, sensory_clamp, motor_clamp; compatibility probes:
    motor_only accepts recorded motor events, sensory_only accepts a driven body.
    """

    def __init__(
        self,
        *,
        body,
        neural,
        encoder,
        decoder,
        clocks,
        safety,
        node_identity,
        input_gains,
        mode="feedback_on",
        recorded_motor=(),
        on_sample=None,
        sensory_clamped_channels=(),
        motor_clamped_channels=(),
        measure_performance=False,
    ):
        if mode not in {
            "feedback_on",
            "feedback_off",
            "sensory_clamp",
            "motor_clamp",
            "motor_only",
            "sensory_only",
        }:
            raise ValueError("Unknown closed-loop condition")
        self.body, self.neural, self.encoder, self.decoder = body, neural, encoder, decoder
        self.clocks, self.safety, self.mode = clocks, safety, mode
        self.node_identity, self.input_gains = node_identity, input_gains
        self.recorded_motor = list(recorded_motor)
        self.on_sample = on_sample
        self.sensory_clamped_channels = frozenset(sensory_clamped_channels)
        self.motor_clamped_channels = frozenset(motor_clamped_channels)
        self.channel_by_actuator = {
            c["body"]["actuator_name"]: c["name"] for c in decoder.mapping.channels
        }
        self.source_by_joint = {}
        for c in getattr(encoder, "channels", ()):
            for source in c.sensory.channels:
                self.source_by_joint.setdefault(source["source"]["joint"], set()).add(
                    source["name"]
                )
        known_sensory = getattr(encoder, "channel_names", None)
        if known_sensory is not None and not self.sensory_clamped_channels <= known_sensory:
            raise ValueError("Unknown sensory clamp channel")
        if not self.motor_clamped_channels <= set(self.channel_by_actuator.values()):
            raise ValueError("Unknown motor clamp channel")
        self.body_states, self.sensory_activity, self.sensory_events = [], [], []
        self.neural_spikes, self.motor_activity, self.motor_commands, self.timeline = [], [], [], []
        self.channel_timeline = []
        self.measure_performance = measure_performance
        self.perf_ms = {
            name: 0.0
            for name in (
                "body_read",
                "sensory_encode",
                "neural_advance",
                "physics_advance",
                "motor_decode_apply",
                "recording",
            )
        }
        self.status, self.reason = "COMPLETED", None
        self.time_ms, self.drift_max = 0.0, 0.0

    def run(self, duration_ms):
        count = steps(duration_ms, self.clocks.sensory_dt_ms)
        steps(duration_ms, self.clocks.motor_dt_ms)
        if duration_ms > self.safety["max_duration_ms"]:
            raise ValueError("Requested duration exceeds engineering safety limit")
        interval = steps(self.clocks.motor_dt_ms, self.clocks.sensory_dt_ms)
        cursor, accumulator, last_rates = 0, [], (0.0, 0.0)
        try:
            self.clocks.check(0, self.neural.time_ms, self.body.time_ms)
            for tick in range(count):
                tick_start = perf_counter() if self.measure_performance else 0.0
                start = tick * self.clocks.sensory_dt_ms
                end = (tick + 1) * self.clocks.sensory_dt_ms
                state = self.body.read()
                if self.measure_performance:
                    self.perf_ms["body_read"] += (perf_counter() - tick_start) * 1000
                multichannel = isinstance(state, dict)
                self.body_states.extend(
                    [s.to_dict() for s in state.values()] if multichannel else [state.to_dict()]
                )
                if self.on_sample is not None:
                    self.on_sample(start)
                phase = perf_counter() if self.measure_performance else 0.0
                activity, events = [], []
                if self.mode not in {"feedback_off", "motor_only"}:
                    sensory = self.encoder.encode(state, start, end)
                    activity, events = sensory.activity.to_pylist(), sensory.spikes.to_pylist()
                    for row in activity:
                        if (
                            not np.isfinite(row["rate_hz"])
                            or not 0 <= row["rate_hz"] <= self.safety["max_sensory_rate_hz"]
                        ):
                            raise SafetyLimit("max_sensory_rate_hz")
                    for event in events:
                        if (
                            event["node_index"] not in self.input_gains
                            or not start <= event["t_ms"] < end
                        ):
                            raise ValueError("Unmapped/future sensory event")
                        event["body_id"] = self.node_identity[event["node_index"]]
                        event["body_sample_t_ms"] = start
                        event["injected"] = (
                            self.mode != "sensory_clamp"
                            and getattr(self.encoder, "channel_by_source", {}).get(
                                event["source_channel"], event["source_channel"]
                            )
                            not in self.sensory_clamped_channels
                        )
                    self.sensory_activity.extend(activity)
                    self.sensory_events.extend(events)
                    if self.mode != "sensory_clamp" and self.input_gains:
                        self.neural.inject_events([e for e in events if e["injected"]])
                if self.measure_performance:
                    now = perf_counter()
                    self.perf_ms["sensory_encode"] += (now - phase) * 1000
                    phase = now
                before = self.neural.total_spikes
                self.neural.advance(self.clocks.sensory_dt_ms)
                total = self.neural.total_spikes - before
                (times, nodes), cursor = self.neural.spikes_since(cursor)
                new = [
                    {"t_ms": float(t), "node_index": int(n), "body_id": self.node_identity[int(n)]}
                    for t, n in zip(times, nodes)
                ]
                if any(not start <= row["t_ms"] < end for row in new):
                    raise ValueError("Neural cursor returned past/future spikes")
                self.neural_spikes.extend(new)
                if total > self.safety["max_total_spikes_per_ms"] * self.clocks.sensory_dt_ms:
                    raise SafetyLimit("max_total_spikes_per_ms")
                motors = [r for r in new if r["node_index"] in self.decoder.mapping.motor_identity]
                if self.mode == "motor_only":
                    motors = [r for r in self.recorded_motor if start <= r["t_ms"] < end]
                self.motor_activity.extend(motors)
                accumulator.extend(motors)
                # Physics must consume the OLD target throughout [start,end).
                if self.measure_performance:
                    self.perf_ms["neural_advance"] += (perf_counter() - phase) * 1000
                phase = perf_counter() if self.measure_performance else 0.0
                self.body.advance(self.clocks.sensory_dt_ms)
                if self.measure_performance:
                    self.perf_ms["physics_advance"] += (perf_counter() - phase) * 1000
                drift = self.clocks.check(end, self.neural.time_ms, self.body.time_ms)
                self.drift_max = max(self.drift_max, drift)
                self.time_ms = end
                if (tick + 1) % interval == 0:
                    phase = perf_counter() if self.measure_performance else 0.0
                    window_start = end - self.clocks.motor_dt_ms
                    counts = {}
                    for row in accumulator:
                        counts[row["node_index"]] = counts.get(row["node_index"], 0) + 1
                    if any(
                        n * 1000 / self.clocks.motor_dt_ms > self.safety["max_motor_rate_hz"]
                        for n in counts.values()
                    ):
                        raise SafetyLimit("max_motor_rate_hz")
                    commands = self.decoder.decode(
                        pa.Table.from_pylist(accumulator, schema=SPIKE_SCHEMA), window_start, end
                    )
                    accumulator = []
                    for command in commands:
                        channel = self.channel_by_actuator[command.actuator_name]
                        applied = (
                            self.mode
                            not in {
                                "feedback_off",
                                "sensory_clamp",
                                "motor_clamp",
                                "sensory_only",
                            }
                            and channel not in self.motor_clamped_channels
                        )
                        if applied:
                            self.body.apply(command)
                        record = {
                            **command.to_dict(),
                            "window_start_ms": window_start,
                            "window_end_ms": end,
                            "applied": applied,
                        }
                        if multichannel:
                            record["channel"] = channel
                        self.motor_commands.append(record)
                        last_rates = (command.flexor_rate_hz, command.extensor_rate_hz)
                    if self.measure_performance:
                        self.perf_ms["motor_decode_apply"] += (perf_counter() - phase) * 1000
                phase = perf_counter() if self.measure_performance else 0.0
                if multichannel:
                    for joint, sample in state.items():
                        self.channel_timeline.append(
                            {
                                "t_ms": start,
                                "end_ms": end,
                                "joint_name": joint,
                                "q": sample.joint_position_rad,
                                "qvel": sample.joint_velocity_rad_s,
                                "target": sample.actuator_target_rad,
                                "external_torque_nm": (
                                    self.body.joint_torque_at(joint, start)
                                    if hasattr(self.body, "joint_torque_at")
                                    else 0.0
                                ),
                                "sensory_rate_hz": sum(
                                    r["rate_hz"] for r in activity if r["joint"] == joint
                                ),
                                "sensory_events": sum(
                                    r["source_channel"] in self.source_by_joint.get(joint, set())
                                    for r in events
                                ),
                            }
                        )
                self.timeline.append(
                    {
                        "t_ms": start,
                        "end_ms": end,
                        "scheduler_time_ms": end,
                        "neural_time_ms": self.neural.time_ms,
                        "physics_time_ms": self.body.time_ms,
                        "q": None if multichannel else state.joint_position_rad,
                        "qvel": None if multichannel else state.joint_velocity_rad_s,
                        "target": None if multichannel else state.actuator_target_rad,
                        "external_torque_nm": self.body.external_torque_at(start),
                        "sensory_rate_hz": sum(r["rate_hz"] for r in activity),
                        "sensory_events": len(events),
                        "injected_events": sum(r["injected"] for r in events),
                        "cns_spikes": total,
                        "flexor_rate_hz": None if multichannel else last_rates[0],
                        "extensor_rate_hz": None if multichannel else last_rates[1],
                    }
                )
                if self.measure_performance:
                    self.perf_ms["recording"] += (perf_counter() - phase) * 1000
            final = self.body.read()
            self.body_states.extend(
                [s.to_dict() for s in final.values()]
                if isinstance(final, dict)
                else [final.to_dict()]
            )
            if self.on_sample is not None:
                self.on_sample(self.time_ms)
        except (SafetyLimit, FloatingPointError, RuntimeError) as exc:
            self.status = "ABORTED_SAFETY_LIMIT"
            self.reason = f"{type(exc).__name__}: {exc}"
        return self
