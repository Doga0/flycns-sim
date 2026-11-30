"""Read recorded runtime trials; never infer scientific success from speed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from malecns_sim.cns.graph.store import file_hashes, write_json


def compare_state(left, right, *, atol=0.0):
    """Compare final states and exact sparse spikes, allowing explicit OS tolerance."""
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Invalid state tolerance")
    checks, maximum = {}, {}
    physical = (Path(left) / "provenance.json").exists()
    identity_file = "provenance.json" if physical else "experiment.json"
    identity_keys = (
        (
            "config_sha256",
            "graph_manifest",
            "catalogue_manifest",
            "lif_config_sha256",
            "mapping_manifests",
        )
        if physical
        else ("config", "duration_ms", "seed", "graph_provenance", "stimuli", "silence_events")
    )
    identities = [json.loads((Path(p) / identity_file).read_text("utf-8")) for p in (left, right)]
    checks["scientific_identity"] = all(
        identities[0][key] == identities[1][key] for key in identity_keys
    )
    for directory in (left, right):
        stored = json.loads((Path(directory) / "runtime_profile.json").read_text("utf-8"))
        if stored["final_neural_state"] != file_hashes(Path(directory) / "final_neural_state.npz"):
            raise ValueError("Final state artifact hash mismatch")
    with (
        np.load(Path(left) / "final_neural_state.npz") as a,
        np.load(Path(right) / "final_neural_state.npz") as b,
    ):
        for key in ("v", "g"):
            checks[key] = a[key].shape == b[key].shape and np.allclose(
                a[key], b[key], atol=atol, rtol=0, equal_nan=False
            )
            maximum[key] = (
                float(np.max(np.abs(a[key] - b[key]))) if a[key].shape == b[key].shape else None
            )
    name = (
        "neural_spikes.parquet"
        if (Path(left) / "neural_spikes.parquet").exists()
        else "spikes.parquet"
    )
    checks["spikes"] = pd.read_parquet(Path(left) / name).equals(
        pd.read_parquet(Path(right) / name)
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "max_difference": maximum,
        "state_atol": atol,
    }


def summarize(paths):
    rows = []
    for path in paths:
        metadata = json.loads((path / "benchmark.json").read_text("utf-8"))
        for trial in metadata["trials"]:
            source = path / trial["output"] / "run/runtime_profile.json"
            if "artifacts" in trial and file_hashes(source) != trial["artifacts"][source.name]:
                raise ValueError("Runtime profile artifact hash mismatch")
            profile = json.loads(source.read_text("utf-8"))
            result_path = source.with_name("report.json")
            if not result_path.exists():
                result_path = source.with_name("summary.json")
            result = json.loads(result_path.read_text("utf-8"))
            phases = profile["phase_seconds_inclusive"]
            execution = profile["execution_seconds"]
            calls = profile["network_run_windows"]
            steady = calls[max(1, profile.get("python_network_windows_profiled", 1)) :]
            rows.append(
                {
                    "source": str(source),
                    "source_hash": file_hashes(source),
                    "workload": metadata["workload"],
                    "duration_ms": metadata["duration_ms"],
                    "completed_duration_ms": profile.get(
                        "completed_duration_ms", result["duration_ms"]
                    ),
                    "status": result.get(
                        "status", "COMPLETED" if result.get("finite_state") else "UNKNOWN"
                    ),
                    "advance_ms": metadata["advance_ms"],
                    "detail": metadata["detail"],
                    "cache": trial["cache"],
                    "host": profile["host"],
                    "total_seconds": trial["total_seconds_excluding_imports"],
                    "execution_seconds": execution,
                    "execution_rtf": profile["execution_rtf"],
                    "initialization_seconds": sum(
                        value
                        for key, value in phases.items()
                        if key
                        in {
                            "graph_loading",
                            "graph_validation",
                            "neural_graph_materialization",
                            "catalogue_loading",
                            "catalogue_validation",
                            "mapping_validation",
                            "body_construction",
                            "network_construction",
                            "input_construction",
                        }
                    ),
                    "first_advance_seconds": profile["first_network_run_seconds"],
                    "sustained_ms_per_window": 1000
                    * sum(c["wall_seconds"] for c in steady)
                    / len(steady)
                    if steady
                    else None,
                    "peak_rss_bytes_sampled": profile["peak_rss_bytes_sampled"],
                    "phase_seconds_inclusive": phases,
                    "brian_category_seconds": profile["brian_category_seconds"],
                    "queued_recurrent_edge_events": profile["queued_recurrent_edge_events"],
                    "queued_recurrent_edge_events_per_second": profile[
                        "queued_recurrent_edge_events_per_second"
                    ],
                    "neural_steps_per_second": profile["neural_steps_per_second"],
                }
            )
    return {
        "schema": 1,
        "trials": rows,
        "limits": "Inclusive timing levels overlap. Sampled peak RSS, not OS high-water. "
        "Fresh process is not cold OS cache. Detailed profiling has overhead. "
        "No biological or performance improvement claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("LEFT_RUN", "RIGHT_RUN"))
    parser.add_argument("--state-atol", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = (
        compare_state(*args.compare, atol=args.state_atol)
        if args.compare
        else summarize(args.paths)
    )
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if args.compare and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
