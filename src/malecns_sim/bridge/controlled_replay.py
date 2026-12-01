"""Explicitly artificial motor tests through the existing decoder and causal scheduler."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from malecns_sim.bridge.closed_loop.channels import Channel, ChannelRegistry, MultiJointMuJoCoBody
from malecns_sim.bridge.closed_loop.clocks import Clocks, steps
from malecns_sim.bridge.closed_loop.multi_recorder import save_multichannel
from malecns_sim.bridge.closed_loop.runner import body_fingerprint, digest
from malecns_sim.bridge.closed_loop.scheduler import SPIKE_SCHEMA, ClosedLoopScheduler
from malecns_sim.bridge.decoder import MotorDecoder
from malecns_sim.bridge.mapping import MotorMapping
from malecns_sim.bridge.motor_coverage import SIX_LEG_MAPPING
from malecns_sim.bridge.store import stage_output
from malecns_sim.bridge.validate import validate_mapping
from malecns_sim.cns.graph.store import file_hashes, write_json
from malecns_sim.io.catalogue import IOCatalog
from malecns_sim.io.inspect import DEFAULT_CATALOGUE
from malecns_sim.io.validate import validate_catalogue
from malecns_sim.simulation.fly import build_fly

DEFAULT_PROTOCOL = Path("configs/bridge/six_leg_replay_v1.yaml")
LEGS = ("LF", "LM", "LH", "RF", "RM", "RH")


class ReplayClock:
    """No neural network: only the clock/cursor boundary needed for motor-only tests."""

    total_spikes = 0

    def __init__(self, dt_ms):
        self.dt_ms, self.ticks = dt_ms, 0

    @property
    def time_ms(self):
        return self.ticks * self.dt_ms

    def advance(self, duration_ms):
        self.ticks += steps(duration_ms, self.dt_ms)

    def spikes_since(self, cursor):
        return (np.array([], dtype=float), np.array([], dtype=np.int32)), cursor


def make_trace(mapping, protocol, case):
    """Deterministic 100 Hz test events, never passed to the real CNS runner."""
    if protocol["version"] != "controlled-six-leg-replay-v1":
        raise ValueError("Unknown controlled replay protocol")
    cases = {
        "baseline",
        "bilateral",
        "all_legs",
        "alternating_tripod",
        "pulse",
        "coactivation",
        *LEGS,
    }
    if case not in cases:
        raise ValueError("Unknown controlled replay case")
    duration = float(protocol["duration_ms"])
    rate = float(protocol["rate_hz"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid replay rate")
    interval = 1000 / rate
    steps(interval, protocol["clocks"]["neural_dt_ms"])
    windows = protocol["standard_windows"]
    if case == "pulse":
        windows = protocol["pulse_windows"]
    elif case == "coactivation":
        windows = protocol["coactivation_windows"]
    elif case == "alternating_tripod":
        windows = protocol["tripod_windows"]
    rows, seen = [], set()
    for start, stop, population, *selected in windows:
        if not 0 <= start < stop <= duration or population not in {"flexor", "extensor", "both"}:
            raise ValueError("Invalid replay window")
        legs = selected[0] if selected else (LEGS if case not in LEGS else (case,))
        if not set(legs) <= set(LEGS):
            raise ValueError("Unknown replay leg")
        if case == "baseline":
            continue
        if case == "bilateral":
            legs = ("LF", "RF")
        for channel in mapping.channels:
            if channel["body"]["leg"] not in legs:
                continue
            groups = ("flexor", "extensor") if population == "both" else (population,)
            for group in groups:
                for time in np.arange(start, stop, interval):
                    for node in channel["groups"][group]:
                        key = (float(time), node)
                        if key in seen:
                            raise ValueError("Duplicate controlled spike")
                        seen.add(key)
                        rows.append(
                            {
                                "t_ms": float(time),
                                "node_index": node,
                                "body_id": mapping.motor_identity[node],
                            }
                        )
    return sorted(rows, key=lambda r: (r["t_ms"], r["node_index"]))


def run_controlled(mapping_dir, catalogue_dir, protocol, case, output):
    output, mapping_dir, catalogue_dir = map(Path, (output, mapping_dir, catalogue_dir))
    if output.exists():
        raise FileExistsError(output)
    validate_catalogue(catalogue_dir)
    sim, catalogue = build_fly(), IOCatalog.load(catalogue_dir)
    mapping = validate_mapping(mapping_dir, catalogue, sim)
    clocks = Clocks(**protocol["clocks"])
    if sim.model.opt.timestep * 1000 != clocks.physics_dt_ms:
        raise ValueError("Physics clock mismatch")
    if set(c["body"]["leg"] for c in mapping.channels) != set(LEGS):
        raise ValueError("Six-leg replay needs reviewed coverage of all six legs")
    channels = [
        Channel(
            c["name"],
            motor=MotorMapping(
                mapping.policy,
                (c,),
                tuple(r for r in mapping.rows if r["channel"] == c["name"]),
                mapping.motor_identity,
            ),
        )
        for c in mapping.channels
    ]
    registry = ChannelRegistry(
        channels, sensory_dt_ms=clocks.sensory_dt_ms, motor_dt_ms=clocks.motor_dt_ms
    )
    trace = make_trace(mapping, protocol, case)
    fingerprint = body_fingerprint(sim.model)
    body = MultiJointMuJoCoBody(sim, registry, clocks, protocol["safety"])
    frames = []

    def sample(t):
        if abs(t / clocks.motor_dt_ms - round(t / clocks.motor_dt_ms)) < 1e-8:
            frames.append(
                {"time_ms": t, **{k: getattr(sim.data, k).copy() for k in ("qpos", "qvel", "ctrl")}}
            )

    scheduler = ClosedLoopScheduler(
        body=body,
        neural=ReplayClock(clocks.neural_dt_ms),
        encoder=registry.encoder(mode="explicit_spikes", seed=42),
        decoder=MotorDecoder(mapping),
        clocks=clocks,
        safety=protocol["safety"],
        node_identity=mapping.motor_identity,
        input_gains={},
        mode="motor_only",
        recorded_motor=trace,
        on_sample=sample,
    )
    provenance = {
        "schema": 1,
        "activity_source": "CONTROLLED_MOTOR_REPLAY",
        "cns_simulated": False,
        "config": {"mode": "motor_only", "case": case, "protocol": protocol},
        "config_sha256": digest({"case": case, "protocol": protocol}),
        "graph_manifest": catalogue.manifest["graph"]["manifest"],
        "catalogue_manifest": file_hashes(catalogue_dir / "manifest.json"),
        "mapping_manifest": file_hashes(mapping_dir / "manifest.json"),
        "motor_mapping": {
            "policy": mapping.policy,
            "channels": mapping.channels,
            "rows": mapping.rows,
        },
        "body_model_sha256": fingerprint,
        "shared_neural_networks": 0,
        "shared_physics_bodies": 1,
        "interpretation": (
            "Artificial motor interface test; not connectome-driven activity or walking."
        ),
    }
    with stage_output(output) as stage:
        began = perf_counter()
        scheduler.run(protocol["duration_ms"])
        elapsed = perf_counter() - began
        report = save_multichannel(
            stage / "run", scheduler, provenance, wall_seconds=elapsed, peak_rss_bytes=None
        )
        pq.write_table(
            pa.Table.from_pylist(trace, schema=SPIKE_SCHEMA),
            stage / "run/controlled_spikes.parquet",
        )
        np.savez_compressed(
            stage / "run/replay.npz", **{k: np.asarray([r[k] for r in frames]) for k in frames[0]}
        )
        report.update(
            activity_source="CONTROLLED_MOTOR_REPLAY",
            cns_simulated=False,
            controlled_motor_spikes=len(trace),
        )
        for name in ("controlled_spikes.parquet", "replay.npz", "provenance.json"):
            report["artifacts"][name] = file_hashes(stage / "run" / name)
        write_json(stage / "run/report.json", report)
    return report


def validate_suite(directory):
    """Check routing and measured joint effects; this never asserts neural activation."""
    import pandas as pd

    directory = Path(directory)
    cases = (
        "baseline",
        *LEGS,
        "bilateral",
        "all_legs",
        "alternating_tripod",
        "pulse",
        "coactivation",
    )
    baseline = pd.read_parquet(directory / "baseline/run/body_states.parquet")
    results = {}
    reference_identity = None
    for case in cases:
        run = directory / case / "run"
        report = json.loads((run / "report.json").read_text())
        for name, expected in report["artifacts"].items():
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or file_hashes(run / name) != expected
            ):
                raise ValueError("Controlled replay artifact integrity failure")
        provenance = json.loads((run / "provenance.json").read_text())
        identity = {
            key: provenance[key]
            for key in (
                "graph_manifest",
                "catalogue_manifest",
                "mapping_manifest",
                "body_model_sha256",
            )
        }
        if reference_identity is None:
            reference_identity = identity
        commands = pd.read_parquet(run / "motor_commands.parquet")
        states = pd.read_parquet(run / "body_states.parquet")
        trace = pd.read_parquet(run / "controlled_spikes.parquet")
        recorded = pd.read_parquet(run / "motor_activity.parquet")
        joined = states.merge(
            baseline, on=["t_ms", "joint_name"], suffixes=("", "_baseline"), validate="one_to_one"
        )
        if len(joined) != len(states) or len(joined) != len(baseline):
            raise ValueError("Unmatched controlled/baseline trajectories")
        channels = provenance["motor_mapping"]["channels"]
        saved = provenance["motor_mapping"]
        resolved = MotorMapping(
            saved["policy"],
            tuple(channels),
            tuple(saved["rows"]),
            {r["node_index"]: r["body_id"] for r in saved["rows"]},
        )
        prescribed = pa.Table.from_pylist(
            make_trace(resolved, provenance["config"]["protocol"], case), schema=SPIKE_SCHEMA
        ).to_pandas()
        expected_legs = (
            {case}
            if case in LEGS
            else {"LF", "RF"}
            if case == "bilateral"
            else set()
            if case in {"baseline", "coactivation"}
            else set(LEGS)
        )
        driven, metrics = set(), {}
        safe = True
        for c in channels:
            leg, neutral = c["body"]["leg"], c["body"]["neutral_position"]
            values = commands[commands.channel == c["name"]]
            offsets = values.target.to_numpy() - neutral
            if np.any(np.abs(offsets) > 1e-12):
                driven.add(leg)
            trajectory = joined[joined.joint_name == c["body"]["joint_name"]]
            effect = float(
                np.max(
                    np.abs(trajectory.joint_position_rad - trajectory.joint_position_rad_baseline)
                )
            )
            metrics[leg] = {
                "peak_effect_vs_baseline_rad": effect,
                "minimum_target_offset_rad": float(offsets.min()),
                "maximum_target_offset_rad": float(offsets.max()),
            }
            targets = np.r_[neutral, values.target.to_numpy()]
            safe &= (
                len(values)
                == round(
                    report["duration_ms"]
                    / provenance["config"]["protocol"]["clocks"]["motor_dt_ms"]
                )
                and bool(np.all((targets >= c["minimum"]) & (targets <= c["maximum"])))
                and bool(np.all(np.abs(np.diff(targets)) <= c["decoder"]["max_delta_rad"] + 1e-12))
            )
        checks = {
            "case_identity": provenance["config"]["case"] == case,
            "prescribed_test_events": trace.equals(prescribed),
            "complete": report["status"] == "COMPLETED",
            "not_cns": provenance["activity_source"] == "CONTROLLED_MOTOR_REPLAY"
            and not provenance["cns_simulated"]
            and report["total_cns_spikes"] == 0,
            "same_identity": identity == reference_identity,
            "finite_states": bool(
                np.isfinite(
                    states[
                        [
                            "t_ms",
                            "joint_position_rad",
                            "joint_velocity_rad_s",
                            "actuator_target_rad",
                        ]
                    ].to_numpy()
                ).all()
            ),
            "spikes_preserved": trace.equals(recorded),
            "correct_actuators_only": driven == expected_legs,
            "bounded_commands": safe,
            "selected_joints_moved": all(
                metrics[leg]["peak_effect_vs_baseline_rad"] > 1e-4 for leg in expected_legs
            ),
            "both_command_directions": all(
                metrics[leg]["minimum_target_offset_rad"] < -1e-4
                and metrics[leg]["maximum_target_offset_rad"] > 1e-4
                for leg in expected_legs
            ),
            "balanced_control": case != "coactivation"
            or all(m["peak_effect_vs_baseline_rad"] <= 1e-9 for m in metrics.values()),
            "no_warnings": not report["mujoco_warnings"],
            "synchronized": report["clock_drift_max_ms"] < 1e-7,
        }
        results[case] = {
            "passed": all(checks.values()),
            "checks": checks,
            "legs": metrics,
            "report": file_hashes(run / "report.json"),
        }
    return {
        "passed": all(r["passed"] for r in results.values()),
        "cases": results,
        "interpretation": (
            "Controlled motor replay only; movements are not CNS or locomotion results."
        ),
    }


def compare_suites(left, right):
    """Exact commands/test spikes, bounded continuous states across platforms."""
    import pandas as pd

    checks = {
        "left_acceptance": validate_suite(left)["passed"],
        "right_acceptance": validate_suite(right)["passed"],
    }
    maxima = {}
    for case in (
        "baseline",
        *LEGS,
        "bilateral",
        "all_legs",
        "alternating_tripod",
        "pulse",
        "coactivation",
    ):
        directories = [Path(root) / case / "run" for root in (left, right)]
        identities = [json.loads((d / "provenance.json").read_text()) for d in directories]
        checks[case + "/identity"] = all(
            identities[0][key] == identities[1][key]
            for key in ("config_sha256", "graph_manifest", "catalogue_manifest", "mapping_manifest")
        )
        for name in (
            "controlled_spikes",
            "motor_activity",
            "motor_commands",
            "body_states",
            "channel_timeline",
        ):
            a, b = (pd.read_parquet(d / (name + ".parquet")) for d in directories)
            key = case + "/" + name
            if name in {"controlled_spikes", "motor_activity", "motor_commands"}:
                checks[key] = a.equals(b)
            else:
                aligned = len(a) == len(b) and list(a.columns) == list(b.columns)
                checks[key] = aligned and all(
                    np.allclose(a[c], b[c], rtol=0, atol=1e-9, equal_nan=False)
                    if pd.api.types.is_numeric_dtype(a[c])
                    else a[c].equals(b[c])
                    for c in a
                )
                if aligned:
                    maxima[key] = {
                        c: float(np.max(np.abs(a[c] - b[c])))
                        for c in a
                        if pd.api.types.is_numeric_dtype(a[c])
                    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "maximum_numeric_differences": maxima,
        "continuous_atol": 1e-9,
        "discrete_policy": "exact test events and decoded commands",
    }


def run_suite(mapping_dir, catalogue_dir, protocol, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    progress = {}
    for case in (
        "baseline",
        *LEGS,
        "bilateral",
        "all_legs",
        "alternating_tripod",
        "pulse",
        "coactivation",
    ):
        print(f"Controlled replay: {case}", flush=True)
        report = run_controlled(mapping_dir, catalogue_dir, protocol, case, output / case)
        progress[case] = {"status": report["status"], "spikes": report["controlled_motor_spikes"]}
        write_json(output / "progress.json", progress)
        if report["status"] != "COMPLETED":
            raise ValueError("Controlled replay aborted; partial evidence retained")
    result = validate_suite(output)
    write_json(output / "suite_report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=SIX_LEG_MAPPING)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--case", default="all_legs")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--validate-dir", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.validate_dir is not None:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = (
            compare_suites(args.validate_dir, args.compare)
            if args.compare is not None
            else validate_suite(args.validate_dir)
        )
        write_json(args.output, result)
        print(json.dumps({"passed": result["passed"], "report": str(args.output)}))
        if not result["passed"]:
            raise SystemExit(1)
        return
    if args.compare is not None:
        parser.error("--compare requires --validate-dir")
    protocol = yaml.safe_load(args.protocol.read_text("utf-8"))
    result = (
        run_suite(args.mapping, args.catalogue, protocol, args.output)
        if args.suite
        else run_controlled(args.mapping, args.catalogue, protocol, args.case, args.output)
    )
    print(json.dumps(result, indent=2))
    if args.suite and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
