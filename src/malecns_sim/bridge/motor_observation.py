"""Observe all reviewed motor populations with one real CNS; no artificial motor drive."""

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

CONFIG = Path("configs/closed_loop/six_leg_io_v1.yaml")
CASES = ("no_input", "lf_input", "rf_input", "bilateral", "motor_clamp")


def case_config(config, case):
    if case not in CASES or config.get("version") != "independent-io-v1":
        raise ValueError("Unknown real-CNS observation case/configuration")
    trial = copy.deepcopy(config)
    if case == "no_input":
        trial["sensory_channels"] = []
        trial["perturbations"] = []
    elif case in {"lf_input", "rf_input"}:
        active = case[:2] + "_tibia"
        trial["perturbations"] = [p for p in trial["perturbations"] if p["channel"] == active]
        trial["sensory_clamped_channels"] = [
            r["id"] for r in trial["sensory_channels"] if r["id"] != active
        ]
    elif case == "motor_clamp":
        trial["mode"] = "motor_clamp"
    return trial


def run_observation(config, case, output, regression, reference):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    gate = compare(regression, reference)
    if not gate["passed"]:
        raise ValueError("Full LF physical regression failed; observation refused")
    report = run_experiment(case_config(config, case), output)
    write_json(
        output / "observation.json",
        {
            "case": case,
            "activity_source": "CONNECTOME_DRIVEN",
            "artificial_motor_spikes": False,
            "regression": gate,
            "report": file_hashes(output / "run/report.json"),
            "interpretation": (
                "Prescribed physical loads drive the unchanged LF/RF sensory encoder; "
                "all reviewed motor outputs are observed without activation requirements."
            ),
        },
    )
    return report


def summarize(directory):
    directory = Path(directory)
    reports = {}
    for case in CASES:
        run = directory / case / "run"
        report = json.loads((run / "report.json").read_text())
        if report["status"] != "COMPLETED":
            raise ValueError("Incomplete real-CNS observation; do not infer a functional outcome")
        for name, expected in report["artifacts"].items():
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or file_hashes(run / name) != expected
            ):
                raise ValueError("Observation artifact hash mismatch")
        provenance = json.loads((run / "provenance.json").read_text())
        if provenance["shared_neural_networks"] != 1 or provenance["shared_physics_bodies"] != 1:
            raise ValueError("Observation must use one shared CNS and body")
        reports[case] = {
            "total_cns_spikes": report["total_cns_spikes"],
            "channel_counts": report["channel_counts"],
            "mujoco_warnings": report["mujoco_warnings"],
            "report": file_hashes(run / "report.json"),
        }
    on = pd.read_parquet(directory / "bilateral/run/body_states.parquet")
    off = pd.read_parquet(directory / "motor_clamp/run/body_states.parquet")
    joined = on.merge(
        off, on=["t_ms", "joint_name"], suffixes=("", "_clamp"), validate="one_to_one"
    )
    if len(joined) != len(on) or len(joined) != len(off):
        raise ValueError("Unmatched observation/clamp trajectories")
    return {
        "cases": reports,
        "bilateral_effect_vs_global_motor_clamp_rad": {
            joint: float(np.max(np.abs(rows.joint_position_rad - rows.joint_position_rad_clamp)))
            for joint, rows in joined.groupby("joint_name")
        },
        "interpretation": "Real CNS activity, not controlled replay. Zero activation is a valid "
        "research result. Global-clamp differences can include mechanical "
        "coupling; individual direct motor effects require own-channel clamps.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--regression", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize is not None:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = summarize(args.summarize)
        write_json(args.output, result)
    else:
        if args.case is None or args.regression is None or args.reference is None:
            parser.error("Real-CNS runs require --case, --regression and --reference")
        result = run_observation(
            yaml.safe_load(args.config.read_text("utf-8")),
            args.case,
            args.output,
            args.regression,
            args.reference,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
