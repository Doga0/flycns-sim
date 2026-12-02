"""Compare two physics-only runs across Windows and Docker."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare_runs(left: Path, right: Path, *, tolerance: float = 1e-9) -> dict:
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    provenance = [json.loads((path / "provenance.json").read_text()) for path in (left, right)]
    reports = [json.loads((path / "report.json").read_text()) for path in (left, right)]
    if provenance[0]["profile_sha256"] != provenance[1]["profile_sha256"]:
        raise ValueError("Physics profiles differ")
    if reports[0]["case"] != reports[1]["case"]:
        raise ValueError("Physical cases differ")
    if reports[0]["tested_actuator_count"] != reports[1]["tested_actuator_count"]:
        raise ValueError("Actuator coverage differs")
    units = [json.loads((path / "physical_units.json").read_text()) for path in (left, right)]
    names = [
        [(row["name"], row["joint_name"]) for row in unit["actuator_correspondence"]]
        for unit in units
    ]
    if names[0] != names[1]:
        raise ValueError("Compiled actuator/joint correspondence differs")
    if units[0]["compiled"]["gravity_model_mm_s2"] != units[1]["compiled"]["gravity_model_mm_s2"]:
        raise ValueError("Compiled gravity differs")
    maxima = {}
    rows = {}
    for table in ("body", "feet", "contacts", "actuators"):
        frames = [pd.read_parquet(path / f"{table}_states.parquet") for path in (left, right)]
        if frames[0].shape != frames[1].shape or list(frames[0].columns) != list(frames[1].columns):
            raise ValueError(f"{table} table shape/schema differs")
        numeric = list(frames[0].select_dtypes(include="number").columns)
        if numeric != list(frames[1].select_dtypes(include="number").columns):
            raise ValueError(f"{table} numeric schema differs")
        other = frames[0].columns.difference(numeric)
        if not frames[0][other].equals(frames[1][other]):
            raise ValueError(f"{table} discrete fields differ")
        arrays = [frame[numeric].to_numpy(dtype=float) for frame in frames]
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError(f"{table} has nonfinite values")
        maximum = float(np.max(np.abs(arrays[0] - arrays[1]))) if arrays[0].size else 0.0
        maxima[table] = maximum
        rows[table] = len(frames[0])
    with (
        np.load(left / "replay.npz", allow_pickle=False) as a,
        np.load(right / "replay.npz", allow_pickle=False) as b,
    ):
        for key in ("episode", "time_ms", "qpos", "qvel", "ctrl"):
            if a[key].shape != b[key].shape:
                raise ValueError(f"Replay {key} shape differs")
            maximum = float(np.max(np.abs(a[key] - b[key]))) if a[key].size else 0.0
            maxima[f"replay_{key}"] = maximum
    result = {
        "schema": 1,
        "case": reports[0]["case"],
        "profile_sha256": provenance[0]["profile_sha256"],
        "body_fingerprints": [item["body_fingerprint"] for item in provenance],
        "note": "Platform-specific MuJoCo model binaries may have different SHA-256 hashes.",
        "rows": rows,
        "max_abs_differences": maxima,
        "tolerance": tolerance,
        "passed": max(maxima.values()) <= tolerance,
    }
    if not result["passed"]:
        raise ValueError(f"Physical trajectories differ beyond {tolerance}: {maxima}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare_runs(args.left, args.right, tolerance=args.tolerance)
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Output exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
