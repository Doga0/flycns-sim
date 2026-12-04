"""Compare measured reference gait to a same-body static control."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")


def compare(walking: Path, standing: Path) -> dict:
    gait = json.loads((walking / "report.json").read_text(encoding="utf-8"))
    baseline = json.loads((standing / "report.json").read_text(encoding="utf-8"))
    gait_provenance = json.loads((walking / "provenance.json").read_text(encoding="utf-8"))
    base_provenance = json.loads((standing / "provenance.json").read_text(encoding="utf-8"))
    if gait["condition"] != "cpg" or baseline["condition"] != "standing":
        raise ValueError("Expected CPG walk and standing baseline")
    for key in ("body_fingerprint", "profile_sha256", "initial_forward_xy", "seed"):
        if gait_provenance[key] != base_provenance[key]:
            raise ValueError(f"Unmatched walking and standing provenance: {key}")
    if gait["duration_ms"] != baseline["duration_ms"]:
        raise ValueError("Walking and standing durations differ")
    telemetry = pd.read_parquet(walking / "telemetry.parquet")
    phase = telemetry[[f"{leg}_phase_rad" for leg in LEGS]].to_numpy(dtype=float)
    elapsed_s = (float(telemetry.t_ms.iloc[-1]) - float(telemetry.t_ms.iloc[0])) / 1000
    cycles = (phase[-1] - phase[0]) / (2 * np.pi)
    phase_late = phase[len(phase) // 2 :]
    interleg_phase = {
        leg: float(np.angle(np.mean(np.exp(1j * (phase_late[:, i] - phase_late[:, 0])))))
        for i, leg in enumerate(LEGS)
        if leg != "lf"
    }
    evidence = {
        "forward_delta_vs_standing_mm": gait["forward_displacement_mm"]
        - baseline["forward_displacement_mm"],
        "forward_body_lengths": gait["forward_body_lengths"],
        "all_legs_have_stance_and_swing": all(
            telemetry[f"{leg}_ground"].any() and (~telemetry[f"{leg}_ground"]).any() for leg in LEGS
        ),
        "all_legs_have_repeated_ground_transitions": all(
            gait["contact_transitions"][leg] >= 2 for leg in LEGS
        ),
        "no_nonfoot_ground_contact": gait["max_nonfoot_ground_contacts"] == 0,
        "no_mujoco_warning": gait["mujoco_warning_count"] == 0,
        "minimum_root_height_mm": gait["min_root_height_mm"],
        "peak_abs_roll_pitch_rad": gait["peak_abs_roll_pitch_rad"],
        "mean_controller_frequency_hz": float(np.mean(cycles) / elapsed_s),
        "forward_per_controller_cycle_mm": float(gait["forward_displacement_mm"] / np.mean(cycles)),
        "late_interleg_phase_from_lf_rad": interleg_phase,
    }
    # Pilot-frozen engineering gates in model units; these do not imply biological gait.
    evidence["reference_walking_pass"] = bool(
        evidence["forward_body_lengths"] >= 1
        and evidence["forward_delta_vs_standing_mm"] >= gait["body_length_proxy_mm"]
        and evidence["all_legs_have_stance_and_swing"]
        and evidence["all_legs_have_repeated_ground_transitions"]
        and evidence["no_nonfoot_ground_contact"]
        and evidence["no_mujoco_warning"]
        and evidence["minimum_root_height_mm"] >= 0.5
        and evidence["peak_abs_roll_pitch_rad"] <= 0.5
    )
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("walking", type=Path)
    parser.add_argument("standing", type=Path)
    args = parser.parse_args()
    result = compare(args.walking, args.standing)
    print(json.dumps(result, indent=2))
    if not result["reference_walking_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
