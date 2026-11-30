"""Compare recorded multi-channel runs with exact discrete traces and bounded physics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from malecns_sim.cns.graph.store import file_hashes, write_json


def compare_runs(left, right):
    left, right = Path(left), Path(right)
    a = json.loads((left / "provenance.json").read_text())
    b = json.loads((right / "provenance.json").read_text())
    checks = {
        key: a[key] == b[key]
        for key in (
            "config_sha256",
            "graph_manifest",
            "catalogue_manifest",
            "lif_config_sha256",
            "mapping_manifests",
        )
    }
    checks["completed"] = all(
        json.loads((directory / "report.json").read_text())["status"] == "COMPLETED"
        for directory in (left, right)
    )
    for name in (
        "sensory_events",
        "neural_spikes",
        "motor_activity",
        "motor_commands",
        "body_states",
        "sensory_activity",
        "channel_timeline",
    ):
        for directory in (left, right):
            report = json.loads((directory / "report.json").read_text())
            if report["artifacts"][name + ".parquet"] != file_hashes(
                directory / (name + ".parquet")
            ):
                raise ValueError("Recorded artifact hash mismatch")
        x, y = (
            pd.read_parquet(left / (name + ".parquet")),
            pd.read_parquet(right / (name + ".parquet")),
        )
        if name in {"sensory_events", "neural_spikes", "motor_activity", "motor_commands"}:
            checks[name] = x.equals(y)
        else:
            checks[name] = (
                list(x.columns) == list(y.columns)
                and len(x) == len(y)
                and all(
                    np.allclose(x[c], y[c], rtol=0, atol=1e-9, equal_nan=False)
                    if pd.api.types.is_numeric_dtype(x[c])
                    else x[c].equals(y[c])
                    for c in x.columns
                )
            )
    return {"passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    result = compare_runs(args.left, args.right)
    write_json(args.report, result)
    print(result)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
