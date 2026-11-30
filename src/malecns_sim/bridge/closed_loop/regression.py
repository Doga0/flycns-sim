"""Compare multi-channel LF load traces against the frozen v0.8.1 artifact."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from malecns_sim.cns.graph.store import file_hashes, write_json


def compare(root, reference):
    results = {}
    for mode in ("feedback_off", "sensory_clamp", "motor_clamp", "feedback_on"):
        current = Path(root) / mode / "run"
        old = Path(reference) / mode
        checks = {}
        for table in (
            "body_states",
            "sensory_activity",
            "sensory_events",
            "neural_spikes",
            "motor_activity",
            "motor_commands",
        ):
            left = pd.read_parquet(current / f"{table}.parquet")
            right = pd.read_parquet(old / f"{table}.parquet")
            columns = list(right.columns)
            if table == "neural_spikes":
                columns = ["t_ms", "node_index", "body_id"]
            if not set(columns) <= set(left.columns) or len(left) != len(right):
                checks[table] = False
                continue
            if table == "body_states":
                checks[table] = all(
                    np.allclose(left[c], right[c], rtol=0, atol=1e-9)
                    if pd.api.types.is_numeric_dtype(right[c])
                    else left[c].equals(right[c])
                    for c in columns
                )
            else:
                checks[table] = left[columns].equals(right[columns])
        results[mode] = {"checks": checks, "passed": all(checks.values())}
    on = pd.read_parquet(Path(root) / "feedback_on/run/body_states.parquet")
    off = pd.read_parquet(Path(root) / "feedback_off/run/body_states.parquet")
    effect = float(np.max(np.abs(on.joint_position_rad - off.joint_position_rad)))
    return {
        "passed": all(r["passed"] for r in results.values()),
        "conditions": results,
        "peak_physical_effect_rad": effect,
        "reference_comparison_hash": file_hashes(Path(reference) / "comparison.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    report = compare(args.root, args.reference)
    write_json(args.report, report)
    print(report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
