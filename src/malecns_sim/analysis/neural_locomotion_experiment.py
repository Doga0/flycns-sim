"""Probe descending drive in the full MaleCNS LIF without FlyGym or gait input."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from malecns_sim.analysis.neural_locomotion_audit import DEFAULT_PROFILE, load_profile
from malecns_sim.bridge.store import stage_output
from malecns_sim.cns.graph.store import CNSGraph, file_hashes, write_json
from malecns_sim.neural.backends.base import NeuralGraph
from malecns_sim.neural.backends.brian2_lif import Brian2LIFBackend
from malecns_sim.neural.config import load_config
from malecns_sim.neural.stimulus import Stimulus

DEFAULT_AUDIT = Path("outputs/analysis/neural_locomotion_audit_20261205")
MAPPED_MOTOR_PROFILE = Path("configs/bridge/six_leg_tibia_v1.yaml")
CONDITIONS = (
    "no_input",
    "DNg100_L",
    "DNg100_R",
    "DNg100_bilateral",
    "DNb08_bilateral",
    "DNg97_bilateral",
)


def mapped_motor_ids(path: Path) -> set[int]:
    """Read existing reviewed motor IDs as a diagnostic subset, never as new mappings."""
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = {
        int(body_id)
        for channel in profile["channels"]
        for group in ("flexor", "extensor")
        for body_id in channel["male_cns"][group]["body_ids"]
    }
    if not ids or len(ids) != 49:
        raise ValueError("Expected the reviewed 49-cell tibia motor profile")
    return ids


def source_ids(profile: dict, condition: str) -> tuple[int, ...]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown descending condition: {condition}")
    if condition == "no_input":
        return ()
    typ, side = condition.rsplit("_", 1)
    sides = profile["descending"][typ]
    return tuple(
        sorted(
            int(i)
            for ids in (sides.values() if side == "bilateral" else (sides[side],))
            for i in ids
        )
    )


def run_experiment(
    profile_path: Path,
    audit_dir: Path,
    output: Path,
    *,
    condition: str,
    seed: int = 42,
    duration_ms: float | None = None,
    onset_ms: float | None = None,
    offset_ms: float | None = None,
    rate_hz: float | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(output)
    profile, profile_hash = load_profile(profile_path)
    audit_provenance = json.loads((audit_dir / "provenance.json").read_text(encoding="utf-8"))
    if audit_provenance["profile_sha256"] != profile_hash:
        raise ValueError("Audit and research profile hashes differ")
    catalog = pd.read_parquet(audit_dir / "observed_neurons.parquet")
    if catalog.body_id.duplicated().any() or catalog.node_index.duplicated().any():
        raise ValueError("Observation catalogue is not bijective")
    mapped = mapped_motor_ids(MAPPED_MOTOR_PROFILE)
    observed_motor = set(catalog.loc[catalog.group == "leg_motor_observation", "body_id"])
    if not mapped <= observed_motor:
        raise ValueError("Reviewed mapped motor cells missing from observation catalogue")
    config = load_config(profile["lif_config"])
    drive = profile["drive"]
    duration = float(duration_ms if duration_ms is not None else drive["duration_ms"])
    onset = float(onset_ms if onset_ms is not None else drive["onset_ms"])
    offset = float(offset_ms if offset_ms is not None else drive["offset_ms"])
    rate = float(rate_hz if rate_hz is not None else drive["rate_hz"])
    for value in (duration, onset, offset):
        config.steps(value)
    if not 0 <= onset < offset <= duration or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid tonic experiment timing/rate")
    chosen = source_ids(profile, condition)
    available = set(catalog.body_id)
    if not set(chosen) <= available:
        raise ValueError("Unreviewed descending body ID")
    began = time.perf_counter()
    with CNSGraph.load(profile["graph"]) as stored, stage_output(output) as stage:
        if (
            audit_provenance["graph_manifest_sha256"]
            != file_hashes(stored.directory / "manifest.json")["sha256"]
        ):
            raise ValueError("Audit and graph hashes differ")
        if (
            audit_provenance["lif_config_sha256"]
            != file_hashes(Path(profile["lif_config"]))["sha256"]
        ):
            raise ValueError("Audit and LIF config hashes differ")
        graph = NeuralGraph.from_graph(stored)
        recording = tuple(sorted(int(n) for n in catalog.node_index))
        print(
            f"Building full MaleCNS LIF: {len(graph.body_ids):,} neurons, "
            f"{len(graph.src):,} edges...",
            flush=True,
        )
        backend = Brian2LIFBackend(graph, config, seed=seed, spike_record_nodes=recording)
        stimulus = None
        if chosen:
            stimulus = Stimulus(
                tuple(sorted(stored.node_index(i) for i in chosen)),
                rate_hz=rate,
                gain_mv=float(drive["gain_mv"]),
                start_ms=onset,
                stop_ms=offset,
            )
            backend.schedule(stimulus)
        print(f"Running {condition}: {duration:g} ms, seed {seed}...", flush=True)
        backend.run(duration)
        times, node_indices = backend.get_spikes()
        metadata = catalog.set_index("node_index")
        spikes = pd.DataFrame(
            {
                "t_ms": times.astype(float),
                "node_index": node_indices.astype(np.int32),
                "body_id": np.asarray(graph.body_ids[node_indices], dtype=np.uint64),
            }
        )
        spikes["group"] = (
            metadata.loc[spikes.node_index, "group"].to_numpy()
            if len(spikes)
            else pd.Series(dtype=str)
        )
        spikes["type"] = (
            metadata.loc[spikes.node_index, "type"].to_numpy()
            if len(spikes)
            else pd.Series(dtype=str)
        )
        spikes["side"] = (
            metadata.loc[spikes.node_index, "side"].to_numpy()
            if len(spikes)
            else pd.Series(dtype=str)
        )
        spikes["mapped_tibia_motor"] = spikes.body_id.isin(mapped)
        spikes.to_parquet(stage / "observed_spikes.parquet", index=False)
        bin_ms = float(drive["bin_ms"])
        bins = np.arange(0, duration + bin_ms, bin_ms)
        if not np.isclose(bins[-1], duration):
            raise ValueError("Experiment duration must be a whole number of analysis bins")
        populations = []
        for group, members in catalog.groupby("group", sort=True):
            group_times = spikes.loc[spikes.group == group, "t_ms"].to_numpy()
            counts, _ = np.histogram(group_times, bins=bins)
            populations.extend(
                {
                    "t_start_ms": float(t),
                    "group": group,
                    "spikes": int(count),
                    "n_neurons": int(len(members)),
                    "population_rate_hz_per_neuron": float(count / len(members) / (bin_ms / 1000)),
                }
                for t, count in zip(bins[:-1], counts, strict=True)
            )
        pd.DataFrame(populations).to_parquet(stage / "population_activity.parquet", index=False)
        report = {
            "condition": condition,
            "seed": seed,
            "duration_ms": duration,
            "drive_window_ms": [onset, offset],
            "source_body_ids": list(chosen),
            "input_kind": "stationary_poisson_nonperiodic_expected_rate",
            "nominal_input_rate_hz": rate if chosen else 0.0,
            "external_gain_mv": float(drive["gain_mv"]),
            "full_cns_total_spikes": backend.total_spikes,
            "observed_spikes": len(spikes),
            "source_cell_spikes": int(spikes.body_id.isin(chosen).sum()),
            "core_candidate_spikes": int(spikes.group.str.startswith("core_").sum()),
            "leg_motor_spikes": int((spikes.group == "leg_motor_observation").sum()),
            "mapped_tibia_motor_spikes": int(spikes.mapped_tibia_motor.sum()),
            "elapsed_wall_s": time.perf_counter() - began,
            "interpretation": (
                "Diagnostic LIF response; no physical walking or biological rhythm claim."
            ),
        }
        write_json(stage / "report.json", report)
        write_json(
            stage / "provenance.json",
            {
                "research_profile_sha256": profile_hash,
                "audit_provenance_sha256": file_hashes(audit_dir / "provenance.json")["sha256"],
                "graph_manifest_sha256": audit_provenance["graph_manifest_sha256"],
                "io_manifest_sha256": audit_provenance["io_manifest_sha256"],
                "lif_config_sha256": audit_provenance["lif_config_sha256"],
                "mapped_motor_profile_sha256": file_hashes(MAPPED_MOTOR_PROFILE)["sha256"],
                "stimulus": stimulus.to_dict() if stimulus else None,
                "recorded_nodes": len(recording),
                "graph_nodes": len(graph.body_ids),
                "graph_edges": len(graph.src),
            },
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-ms", type=float)
    parser.add_argument("--onset-ms", type=float)
    parser.add_argument("--offset-ms", type=float)
    parser.add_argument("--rate-hz", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_experiment(
        args.profile,
        args.audit,
        args.output,
        condition=args.condition,
        seed=args.seed,
        duration_ms=args.duration_ms,
        onset_ms=args.onset_ms,
        offset_ms=args.offset_ms,
        rate_hz=args.rate_hz,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
