"""Record multi-channel runs without changing the v0.8.1 artifact schema."""

from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

from malecns_sim.bridge.closed_loop.scheduler import SPIKE_SCHEMA
from malecns_sim.cns.graph.store import file_hashes, write_json

EMPTY_SAMPLES = {
    "body_states": {
        "t_ms": 0.0,
        "joint_name": "",
        "joint_position_rad": 0.0,
        "joint_velocity_rad_s": 0.0,
        "actuator_target_rad": 0.0,
    },
    "sensory_activity": {
        "t_start_ms": 0.0,
        "t_end_ms": 0.0,
        "channel": "",
        "joint": "",
        "signal": "",
        "body_value": 0.0,
        "normalized_value": 0.0,
        "rate_hz": 0.0,
        "encoder": "",
    },
    "sensory_events": {
        "t_ms": 0.0,
        "node_index": 0,
        "source_channel": "",
        "encoder": "",
        "body_id": 0,
        "body_sample_t_ms": 0.0,
        "injected": False,
    },
    "motor_commands": {
        "t_ms": 0.0,
        "actuator_name": "",
        "target": 0.0,
        "source_activity": 0.0,
        "flexor_rate_hz": 0.0,
        "extensor_rate_hz": 0.0,
        "flexor_filtered_hz": 0.0,
        "extensor_filtered_hz": 0.0,
        "window_start_ms": 0.0,
        "window_end_ms": 0.0,
        "applied": False,
        "channel": "",
    },
    "timeline": {
        "t_ms": 0.0,
        "end_ms": 0.0,
        "scheduler_time_ms": 0.0,
        "neural_time_ms": 0.0,
        "physics_time_ms": 0.0,
        "q": 0.0,
        "qvel": 0.0,
        "target": 0.0,
        "external_torque_nm": 0.0,
        "sensory_rate_hz": 0.0,
        "sensory_events": 0,
        "injected_events": 0,
        "cns_spikes": 0,
        "flexor_rate_hz": 0.0,
        "extensor_rate_hz": 0.0,
    },
    "channel_timeline": {
        "t_ms": 0.0,
        "end_ms": 0.0,
        "joint_name": "",
        "q": 0.0,
        "qvel": 0.0,
        "target": 0.0,
        "sensory_rate_hz": 0.0,
        "sensory_events": 0,
    },
}
SENSORY_EVENT_SCHEMA = pa.schema(
    [
        ("t_ms", pa.float64()),
        ("node_index", pa.int32()),
        ("body_id", pa.uint64()),
        ("source_channel", pa.string()),
        ("encoder", pa.string()),
        ("body_sample_t_ms", pa.float64()),
        ("injected", pa.bool_()),
    ]
)


def save_multichannel(directory, scheduler, provenance, *, wall_seconds, peak_rss_bytes):
    """Write one causal timeline and channel-specific traces to a new directory."""
    began = perf_counter()
    directory.mkdir()
    tables = {
        "body_states": scheduler.body_states,
        "sensory_activity": scheduler.sensory_activity,
        "sensory_events": scheduler.sensory_events,
        "neural_spikes": scheduler.neural_spikes,
        "motor_activity": scheduler.motor_activity,
        "motor_commands": scheduler.motor_commands,
        "timeline": scheduler.timeline,
        "channel_timeline": scheduler.channel_timeline,
    }
    for name, rows in tables.items():
        if name in {"neural_spikes", "motor_activity"}:
            table = pa.Table.from_pylist(rows, schema=SPIKE_SCHEMA)
        elif name == "sensory_events":
            table = pa.Table.from_pylist(rows, schema=SENSORY_EVENT_SCHEMA)
        elif rows:
            table = pa.Table.from_pylist(rows)
        else:
            table = pa.Table.from_pylist([EMPTY_SAMPLES[name]]).slice(0, 0)
        pq.write_table(table, directory / f"{name}.parquet", compression="zstd")
    write_json(directory / "provenance.json", provenance)
    source_to_channel = scheduler.encoder.channel_by_source
    motor_to_channel = {
        node: channel["name"]
        for channel in scheduler.decoder.mapping.channels
        for group in channel["groups"].values()
        for node in group
    }
    by_channel = {
        name: {
            "sensory_events": sum(
                source_to_channel[row["source_channel"]] == name for row in scheduler.sensory_events
            ),
            "injected_events": sum(
                row["injected"] and source_to_channel[row["source_channel"]] == name
                for row in scheduler.sensory_events
            ),
            "mapped_motor_spikes": sum(
                motor_to_channel.get(row["node_index"]) == name for row in scheduler.motor_activity
            ),
            "applied_commands": sum(
                row["applied"] and row["channel"] == name for row in scheduler.motor_commands
            ),
        }
        for name in sorted(
            set(scheduler.channel_by_actuator.values()) | set(scheduler.encoder.channel_names)
        )
    }
    for channel in scheduler.decoder.mapping.channels:
        name = channel["name"]
        neutral = channel["body"]["neutral_position"]
        commands = [r for r in scheduler.motor_commands if r.get("channel") == name]
        by_channel[name]["decoded_nonneutral_commands"] = sum(
            abs(r["target"] - neutral) > 1e-12 for r in commands
        )
        by_channel[name]["applied_nonneutral_commands"] = sum(
            r["applied"] and abs(r["target"] - neutral) > 1e-12 for r in commands
        )
    report = {
        "status": scheduler.status,
        "reason": scheduler.reason,
        "duration_ms": scheduler.time_ms,
        "channels": sorted(by_channel),
        "motor_channels": sorted(scheduler.channel_by_actuator.values()),
        "sensory_channels": sorted(scheduler.encoder.channel_names),
        "channel_counts": by_channel,
        "sensory_events": len(scheduler.sensory_events),
        "injected_events": sum(row["injected"] for row in scheduler.sensory_events),
        "recorded_neural_spikes": len(scheduler.neural_spikes),
        "total_cns_spikes": scheduler.neural.total_spikes,
        "mapped_motor_spikes": len(scheduler.motor_activity),
        "applied_motor_commands": sum(row["applied"] for row in scheduler.motor_commands),
        "clock_drift_max_ms": scheduler.drift_max,
        "wall_seconds": wall_seconds,
        "serialization_seconds": perf_counter() - began,
        "real_time_factor": scheduler.time_ms / 1000 / wall_seconds,
        "peak_rss_bytes_sampled": peak_rss_bytes,
        "phase_time_ms": scheduler.perf_ms,
        "mujoco_warnings": [int(w.number) for w in scheduler.body.sim.data.warning if w.number]
        if hasattr(scheduler.body, "sim")
        else [],
        "artifacts": {
            f"{name}.parquet": file_hashes(directory / f"{name}.parquet") for name in tables
        },
    }
    write_json(directory / "report.json", report)
    return report
