"""Audit published CPG candidates against released MaleCNS v1.0 IDs and edges."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from malecns_sim.bridge.store import stage_output
from malecns_sim.cns.graph.store import CNSGraph, file_hashes, write_json
from malecns_sim.io.catalogue import IOCatalog
from malecns_sim.neural.config import load_config
from malecns_sim.neural.signs import transmitter_signs

DEFAULT_PROFILE = Path("configs/research/neural_locomotion_v1.yaml")


def load_profile(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    profile = yaml.safe_load(raw)
    if not isinstance(profile, dict) or profile.get("version") != "neural-locomotion-research-v1":
        raise ValueError("Unknown neural locomotion research profile")
    for typ, sides in profile["descending"].items():
        for side, body_ids in sides.items():
            if side not in {"L", "R"} or not body_ids or len(set(body_ids)) != len(body_ids):
                raise ValueError(f"Invalid descending selection: {typ}/{side}")
    drive = profile["drive"]
    if (
        drive["kind"] != "stationary_poisson"
        or not 0 < drive["onset_ms"] < drive["offset_ms"] <= drive["duration_ms"]
    ):
        raise ValueError("Invalid nonperiodic drive schedule")
    if drive["rate_hz"] <= 0 or drive["gain_mv"] <= 0 or drive["bin_ms"] <= 0:
        raise ValueError("Invalid drive parameters")
    return profile, hashlib.sha256(raw).hexdigest()


def resolve_populations(profile: dict, catalog: IOCatalog) -> pd.DataFrame:
    """Select observed cells by exact released IDs or explicit annotation fields."""
    columns = (
        "body_id",
        "node_index",
        "role",
        "type",
        "side",
        "subclass",
        "somaNeuromere",
        "mancBodyid",
        "mancType",
        "consensus_nt",
    )
    table = catalog.neurons.select(columns).to_pandas()
    selected = []
    used = set()

    def add(row, group, evidence):
        body_id = int(row.body_id)
        if body_id in used:
            raise ValueError(f"Overlapping observation populations: {body_id}")
        used.add(body_id)
        result = row.to_dict()
        result.update(
            body_id=body_id, node_index=int(row.node_index), group=group, evidence=evidence
        )
        selected.append(result)

    for typ, sides in profile["descending"].items():
        for side, body_ids in sides.items():
            for body_id in body_ids:
                matches = table[table.body_id == body_id]
                if len(matches) != 1:
                    raise ValueError(f"Missing exact descending body ID {body_id}")
                row = matches.iloc[0]
                if (row["type"], row.side, row.role) != (typ, side, "descending"):
                    raise ValueError(f"Descending annotation mismatch: {body_id}")
                add(row, f"descending_{typ}_{side}", "exact_body_id_type_side_role")

    for label, spec in profile["core_t1_left_crosswalk"].items():
        matches = table[table.body_id == spec["malecns_body_id"]]
        if len(matches) != 1:
            raise ValueError(f"Missing exact core body ID for {label}")
        row = matches.iloc[0]
        if (
            row.mancBodyid != spec["manc_body_id"]
            or row["type"] != profile["core_type_candidates"][label]
            or row.side != "L"
            or row.somaNeuromere != "T1"
        ):
            raise ValueError(f"Core MANC crosswalk mismatch: {label}")

    for label, cell_type in profile["core_type_candidates"].items():
        candidates = table[table["type"] == cell_type].sort_values("body_id")
        if candidates.empty:
            raise ValueError(f"No released core type candidates: {label}")
        for _, row in candidates.iterrows():
            evidence = (
                "exact_manc_body_id_crosswalk"
                if int(row.body_id) == profile["core_t1_left_crosswalk"][label]["malecns_body_id"]
                else "released_type_candidate_not_individual_circuit_proof"
            )
            add(row, f"core_{label}", evidence)

    motor_policy = profile["leg_motor_observation"]
    if motor_policy["role"] != "motor" or not motor_policy["subclass"]:
        raise ValueError("Leg motor observation needs explicit annotation selection")
    motors = table[
        (table.role == "motor") & table.subclass.isin(motor_policy["subclass"])
    ].sort_values("body_id")
    for _, row in motors.iterrows():
        add(row, "leg_motor_observation", "released_role_and_subclass_no_actuator_mapping")
    return pd.DataFrame(selected).sort_values("node_index").reset_index(drop=True)


def selected_edges(
    graph: CNSGraph, selected: pd.DataFrame, signs: np.ndarray, gain: float
) -> pd.DataFrame:
    """Read only the outgoing rows of selected DN/core cells from canonical CSR."""
    lookup = {int(row.node_index): row for row in selected.itertuples()}
    src_rows = selected[selected.group.str.startswith(("descending_", "core_"))]
    rows = []
    for source in src_rows.itertuples():
        dsts, contacts = graph.outgoing(int(source.node_index))
        for dst, count in zip(dsts, contacts, strict=True):
            target = lookup.get(int(dst))
            if target is not None:
                rows.append(
                    {
                        "src_node_index": int(source.node_index),
                        "dst_node_index": int(dst),
                        "src_body_id": int(source.body_id),
                        "dst_body_id": int(target.body_id),
                        "src_group": source.group,
                        "dst_group": target.group,
                        "contacts": int(count),
                        "shiu_sign": int(signs[source.node_index]),
                        "shiu_weight_mv": float(count * signs[source.node_index] * gain),
                    }
                )
    return (
        pd.DataFrame(rows).sort_values(["src_node_index", "dst_node_index"]).reset_index(drop=True)
    )


def run_audit(profile_path: Path, output: Path) -> dict:
    profile, profile_hash = load_profile(profile_path)
    if output.exists():
        raise FileExistsError(output)
    catalog = IOCatalog.load(profile["io_catalogue"])
    selected = resolve_populations(profile, catalog)
    config = load_config(profile["lif_config"])
    with CNSGraph.load(profile["graph"]) as graph, stage_output(output) as stage:
        for row in selected.itertuples():
            if graph.node_index(int(row.body_id)) != row.node_index:
                raise ValueError(f"Catalogue/graph index mismatch: {row.body_id}")
        signs, sign_report = transmitter_signs(graph.nodes["consensus_nt"].to_pylist(), config)
        edges = selected_edges(graph, selected, signs, config.weight_per_contact_mv)
        selected.to_parquet(stage / "observed_neurons.parquet", index=False)
        edges.to_parquet(stage / "selected_edges.parquet", index=False)
        counts = {name: int(count) for name, count in selected.group.value_counts().items()}
        report = {
            "schema": 1,
            "observed_neurons": len(selected),
            "population_counts": counts,
            "selected_directed_edges": len(edges),
            "selected_contacts": int(edges.contacts.sum()),
            "core_t1_left_crosswalk": profile["core_t1_left_crosswalk"],
            "source_commit": profile["source"]["repository_commit"],
            "limitations": [
                "Type-level core candidates outside T1L are not proven rhythm generators.",
                "Leg motor subclass is an observation set, not a body actuator mapping.",
                "Signed weights use the unchanged Shiu LIF model assumption.",
            ],
        }
        write_json(stage / "report.json", report)
        write_json(
            stage / "provenance.json",
            {
                "profile_sha256": profile_hash,
                "graph_manifest_sha256": file_hashes(graph.directory / "manifest.json")["sha256"],
                "io_manifest_sha256": file_hashes(catalog.directory / "manifest.json")["sha256"],
                "lif_config_sha256": file_hashes(Path(profile["lif_config"]))["sha256"],
                "upstream_repository_commit": profile["source"]["repository_commit"],
                "sign_report": sign_report,
            },
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_audit(args.profile, args.output), indent=2))


if __name__ == "__main__":
    main()
