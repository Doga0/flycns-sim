"""Audit reviewed motor coverage against every actuator; never invent correspondences."""

import argparse
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from malecns_sim.bridge.closed_loop.runner import body_fingerprint
from malecns_sim.bridge.motor_catalogue import audit_motors, body_actuators
from malecns_sim.bridge.store import stage_output
from malecns_sim.bridge.validate import validate_mapping
from malecns_sim.cns.graph.store import file_hashes, write_json
from malecns_sim.io.catalogue import IOCatalog
from malecns_sim.io.inspect import DEFAULT_CATALOGUE
from malecns_sim.io.validate import validate_catalogue
from malecns_sim.simulation.fly import build_fly

SIX_LEG_MAPPING = DEFAULT_CATALOGUE.parent / "bridge-six-leg-v1"


def audit_coverage(mapping_dir, catalogue_dir, output):
    catalogue_dir, mapping_dir, output = map(Path, (catalogue_dir, mapping_dir, output))
    if output.exists():
        raise FileExistsError(output)
    validate_catalogue(catalogue_dir, catalogue_dir.parent)
    catalogue, sim = IOCatalog.load(catalogue_dir), build_fly()
    mapping = validate_mapping(mapping_dir, catalogue, sim)
    inventory = body_actuators(sim)
    if len(inventory) != sim.model.nu:
        raise ValueError("Audit requires explicit inventory support for every actuator")
    by_actuator = {c["body"]["actuator_name"]: c for c in mapping.channels}
    by_node = {r["node_index"]: r for r in mapping.rows}
    rows = []
    for actuator in inventory.values():
        channel = by_actuator.get(actuator.actuator_name)
        cells = [r for r in mapping.rows if r["actuator_name"] == actuator.actuator_name]
        rows.append(
            {
                **asdict(actuator),
                "mapped": channel is not None,
                "channel": channel["name"] if channel else None,
                "motor_body_ids": [r["body_id"] for r in cells],
                "safe_minimum": channel["minimum"] if channel else None,
                "safe_maximum": channel["maximum"] if channel else None,
                "extensor_direction": channel["decoder"]["extensor_direction"] if channel else None,
                "evidence": channel["evidence"]["confidence"] if channel else None,
                "status": "reviewed_engineering_correspondence" if channel else "unmapped",
            }
        )
    motors = catalogue.motor().table
    mapped_rows = [by_node.get(r["node_index"]) for r in motors.to_pylist()]
    motors = motors.append_column(
        "mapped_actuator",
        pa.array([r["actuator_name"] if r else None for r in mapped_rows], type=pa.string()),
    )
    motors = motors.append_column(
        "motor_channel",
        pa.array([r["channel"] if r else None for r in mapped_rows], type=pa.string()),
    )
    report = {
        "schema": 1,
        "graph": catalogue.manifest["graph"]["manifest"],
        "catalogue_manifest": file_hashes(catalogue_dir / "manifest.json"),
        "mapping_manifest": file_hashes(mapping_dir / "manifest.json"),
        "body_model_sha256": body_fingerprint(sim.model),
        "body_actuators": sim.model.nu,
        "mapped_actuators": len(by_actuator),
        "unmapped_actuators": sorted(set(inventory) - set(by_actuator)),
        "mapped_motor_neurons": len(mapping.rows),
        "unmapped_motor_neurons": motors.num_rows - len(mapping.rows),
        "per_leg": {
            leg: {
                "actuators": sum(r["leg"] == leg for r in rows),
                "mapped_actuators": sum(r["leg"] == leg and r["mapped"] for r in rows),
                "motor_neurons": sum(
                    r["side"] == leg[0]
                    and r["channel"]
                    in {c["name"] for c in mapping.channels if c["body"]["leg"] == leg}
                    for r in mapping.rows
                ),
            }
            for leg in ("LF", "LM", "LH", "RF", "RM", "RH")
        },
        "annotation_audit": audit_motors(catalogue),
        "assumption": "Only existing reviewed populations are mapped. Direction and bounds "
        "are engineering hypotheses, not physiological muscle calibration.",
    }
    with stage_output(output) as stage:
        pq.write_table(pa.Table.from_pylist(rows), stage / "actuators.parquet")
        pq.write_table(motors, stage / "motor_neurons.parquet")
        write_json(stage / "resolved_mapping.json", {"channels": mapping.channels})
        report["artifacts"] = {p.name: file_hashes(p) for p in sorted(stage.iterdir())}
        write_json(stage / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, default=SIX_LEG_MAPPING)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_coverage(args.mapping, args.catalogue, args.output)
    print(
        f"Mapped {report['mapped_motor_neurons']} neurons to "
        f"{report['mapped_actuators']}/{report['body_actuators']} actuators"
    )


if __name__ == "__main__":
    main()
