"""Run the declared bilateral experiment matrix only after LF physical regression."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from malecns_sim.bridge.closed_loop.multi_runner import run_experiment
from malecns_sim.bridge.closed_loop.regression import compare
from malecns_sim.cns.graph.store import file_hashes, write_json


def run_matrix(config, output, regression_root, reference):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    gate = compare(regression_root, reference)
    if not gate["passed"]:
        raise ValueError("LF physical regression gate failed; bilateral run refused")
    output.mkdir(parents=True)
    write_json(output / "lf_regression.json", gate)
    results = {}
    cases = (
        ("baseline", (), "feedback_on", (), ()),
        ("unilateral_lf", ("lf_tibia",), "feedback_on", (), ()),
        ("unilateral_rf", ("rf_tibia",), "feedback_on", (), ()),
        ("bilateral", ("lf_tibia", "rf_tibia"), "feedback_on", (), ()),
        ("bilateral_feedback_off", ("lf_tibia", "rf_tibia"), "feedback_off", (), ()),
        ("bilateral_sensory_clamp", ("lf_tibia", "rf_tibia"), "sensory_clamp", (), ()),
        ("bilateral_motor_clamp", ("lf_tibia", "rf_tibia"), "motor_clamp", (), ()),
        ("lf_sensory_clamp", ("lf_tibia", "rf_tibia"), "feedback_on", ("lf_tibia",), ()),
        ("rf_sensory_clamp", ("lf_tibia", "rf_tibia"), "feedback_on", ("rf_tibia",), ()),
        ("lf_motor_clamp", ("lf_tibia", "rf_tibia"), "feedback_on", (), ("lf_tibia",)),
        ("rf_motor_clamp", ("lf_tibia", "rf_tibia"), "feedback_on", (), ("rf_tibia",)),
    )
    for name, loaded, mode, sensory, motor in cases:
        trial = copy.deepcopy(config)
        trial["mode"] = mode
        trial["perturbations"] = [p for p in trial["perturbations"] if p["channel"] in loaded]
        trial["sensory_clamped_channels"] = list(sensory)
        trial["motor_clamped_channels"] = list(motor)
        print(f"Starting {name}", flush=True)
        results[name] = run_experiment(trial, output / name)
        write_json(output / "progress.json", results)
    summary = {"cases": results, "effects_vs_matched_load_feedback_off_rad": {}}
    off = pd.read_parquet(output / "bilateral_feedback_off/run/body_states.parquet")
    for name in (
        "bilateral",
        "bilateral_sensory_clamp",
        "bilateral_motor_clamp",
        "lf_sensory_clamp",
        "rf_sensory_clamp",
        "lf_motor_clamp",
        "rf_motor_clamp",
    ):
        if (
            results[name]["status"] != "COMPLETED"
            or results["bilateral_feedback_off"]["status"] != "COMPLETED"
        ):
            summary["effects_vs_matched_load_feedback_off_rad"][name] = {
                "unavailable": "Incomplete safety-aborted trajectory; inspect case report"
            }
            continue
        current = pd.read_parquet(output / name / "run/body_states.parquet")
        joined = current.merge(
            off, on=["t_ms", "joint_name"], suffixes=("", "_off"), validate="one_to_one"
        )
        if len(joined) != len(current) or len(joined) != len(off):
            raise ValueError("Cannot compare unmatched trajectory samples")
        summary["effects_vs_matched_load_feedback_off_rad"][name] = {
            joint: float(np.max(np.abs(rows.joint_position_rad - rows.joint_position_rad_off)))
            for joint, rows in joined.groupby("joint_name")
        }
    summary["provenance"] = {
        "lf_regression": file_hashes(output / "lf_regression.json"),
        "interpretation": "Engineering effect; per-channel clamps can retain mechanical coupling",
    }
    write_json(output / "report.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lf-regression", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    result = run_matrix(
        yaml.safe_load(args.config.read_text()), args.output, args.lf_regression, args.reference
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
