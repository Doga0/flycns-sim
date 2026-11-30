"""Read measured bilateral/clamp artifacts without changing models or accepting neutral commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from malecns_sim.cns.graph.store import file_hashes, write_json


def summarize(root):
    root = Path(root)
    matrix = json.loads((root / "report.json").read_text())
    path = root / "bilateral/run"
    provenance = json.loads((path / "provenance.json").read_text())

    def read(case, name):
        directory = root / case / "run"
        report = json.loads((directory / "report.json").read_text())
        artifact = directory / (name + ".parquet")
        if report["artifacts"][artifact.name] != file_hashes(artifact):
            raise ValueError("Bilateral report artifact hash mismatch")
        return pd.read_parquet(artifact)

    commands = read("bilateral", "motor_commands")
    baseline = read("baseline", "motor_commands")
    states = read("bilateral", "body_states")
    result = {
        "cases_completed": sum(r["status"] == "COMPLETED" for r in matrix["cases"].values()),
        "cases_declared": len(matrix["cases"]),
        "channels": {},
        "input_report_hash": file_hashes(root / "report.json"),
        "interpretation": (
            "Engineering physical effects; neural coordination and biological reflex not inferred"
        ),
    }
    off = read("bilateral_feedback_off", "body_states")
    result["global_clamps_match_matched_load_feedback_off"] = {
        name: read(name, "body_states").equals(off)
        for name in ("bilateral_sensory_clamp", "bilateral_motor_clamp")
    }
    result["rf_sensory_clamp_preserves_mapped_motor_train"] = read(
        "bilateral", "motor_activity"
    ).equals(read("rf_sensory_clamp", "motor_activity"))
    events = read("bilateral", "sensory_events")
    injected = events[events.injected]
    result["windows_with_both_sensory_sources_injected"] = int(
        (injected.groupby("body_sample_t_ms").source_channel.nunique() == 2).sum()
    )
    for item in provenance["config"]["channels"]:
        if not item.get("enabled", True):
            continue
        channel = item["id"]
        manifest = Path(item["motor_mapping"]) / "manifest.json"
        if file_hashes(manifest) != provenance["mapping_manifests"][channel]["motor"]:
            raise ValueError("Motor mapping changed after recorded experiment")
        body = json.loads(manifest.read_text())["resolved_channels"][0]["body"]
        joint, neutral = body["joint_name"], body["neutral_position"]
        rows = commands[(commands.channel == channel) & commands.applied]
        nonneutral = int((abs(rows.target - neutral) > 1e-12).sum())
        control = f"{channel.split('_')[0]}_motor_clamp"
        effect = None
        if (
            matrix["cases"]["bilateral"]["status"] == "COMPLETED"
            and matrix["cases"][control]["status"] == "COMPLETED"
        ):
            clamped = read(control, "body_states")
            paired = states[states.joint_name == joint].merge(
                clamped[clamped.joint_name == joint],
                on=["t_ms", "joint_name"],
                suffixes=("", "_clamp"),
                validate="one_to_one",
            )
            if len(paired) != len(states[states.joint_name == joint]):
                raise ValueError("Incomplete matched motor-clamp trajectory")
            effect = float(np.max(abs(paired.joint_position_rad - paired.joint_position_rad_clamp)))
        counts = matrix["cases"]["bilateral"]["channel_counts"][channel]
        result["channels"][channel] = {
            **counts,
            "applied_nonneutral_commands": nonneutral,
            "effect_vs_own_motor_clamp_rad": effect,
            "functional_target_met": bool(
                counts["mapped_motor_spikes"] > 0
                and nonneutral > 0
                and effect is not None
                and effect > 1e-9
            ),
            "baseline_nonneutral_commands": int(
                (abs(baseline[baseline.channel == channel].target - neutral) > 1e-12).sum()
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = summarize(args.root)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
