"""Read-only evidence catalogue for the 23 reviewed LF chordotonal cells."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from malecns_sim.bridge.store import stage_output
from malecns_sim.cns.graph.store import file_hashes, write_json

CATALOGUE = Path("data/processed/malecns-v1.0/published-v1/io-v1/neurons.parquet")
PROFILE = Path("configs/bridge/sensory_lf_tibia_v1.yaml")
PATHWAY = Path("outputs/analysis/lf_tibia_pathway")
SUBSETS = Path("outputs/analysis/lf_tibia_subset_sweep")
PAPER = "https://elifesciences.org/reviewed-preprints/97766v1"
PHYSIOLOGY = "https://pmc.ncbi.nlm.nih.gov/articles/PMC6481666/"
EXPLORER = "https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types"
TYPE_EVIDENCE = {
    "SNpp39": ("hook", "type-level MANC morphology/connectivity"),
    "SNpp50": ("claw", "type-level MANC morphology/connectivity"),
    "SNpp51": ("claw", "type-level MANC morphology/connectivity"),
}


def build(output, catalogue=CATALOGUE, profile=PROFILE, pathway=PATHWAY, subsets=SUBSETS):
    """Preserve released identity and distinguish type evidence from cell physiology."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    policy = yaml.safe_load(Path(profile).read_text(encoding="utf-8"))
    ids = [int(x) for c in policy["channels"] for x in c["malecns"]["body_ids"]]
    if len(ids) != 23 or len(set(ids)) != 23:
        raise ValueError("Expected exactly 23 distinct reviewed sensory body IDs")
    frame = pq.read_table(catalogue).to_pandas().set_index("body_id")
    if not set(ids) <= set(frame.index):
        raise ValueError("Sensory profile contains a body absent from the I/O catalogue")
    rows = frame.loc[ids].reset_index()
    for field, expected in policy["channels"][0]["malecns"]["annotations"].items():
        if not (rows[field] == expected).all():
            raise ValueError(f"Released annotation differs from reviewed profile: {field}")
    edges = pq.read_table(pathway / "edges.parquet").to_pandas()
    path_rows = pq.read_table(pathway / "paths.parquet").to_pandas()
    motor_ids = set(
        int(x)
        for x in yaml.safe_load(
            Path("configs/bridge/lf_tibia_v1.yaml").read_text(encoding="utf-8")
        )["channels"][0]["male_cns"]["flexor"]["body_ids"]
    )
    motor_ids |= set(
        int(x)
        for x in yaml.safe_load(
            Path("configs/bridge/lf_tibia_v1.yaml").read_text(encoding="utf-8")
        )["channels"][0]["male_cns"]["extensor"]["body_ids"]
    )
    direct = edges[edges.dst_body_id.isin(motor_ids)].groupby("src_body_id").size()
    two_hop = path_rows[path_rows.hops == 2]
    indirect = two_hop.groupby("source_body_id").size()
    premotor = two_hop.groupby("source_body_id").body_id_path.apply(
        lambda paths: sorted({int(path[1]) for path in paths})
    )
    rows["direct_mapped_motor_pairs"] = rows.body_id.map(direct).fillna(0).astype("int32")
    rows["two_hop_mapped_motor_paths"] = rows.body_id.map(indirect).fillna(0).astype("int32")
    rows["two_hop_premotor_body_ids"] = rows.body_id.map(premotor).map(
        lambda value: value if isinstance(value, list) else []
    )
    rows["candidate_subtype"] = rows.type.map(lambda x: TYPE_EVIDENCE.get(x, (None,))[0])
    rows["candidate_evidence_level"] = rows.type.map(
        lambda x: "supported_type_only" if x in TYPE_EVIDENCE else "unresolved"
    )
    rows["candidate_source"] = rows.type.map(
        lambda x: f"{EXPLORER}/{x}.html" if x in TYPE_EVIDENCE else None
    )
    rows["fanc_body_id"] = None
    rows["morphology_match"] = None
    rows["direct_physiology_reference"] = None
    rows["confirmed_cell_subtype"] = None
    rows["confirmed_sensory_modality"] = None
    rows["measured_tuning_function"] = None
    rows["preferred_direction"] = None
    rows["baseline_rate_hz"] = None
    rows["maximum_rate_hz"] = None
    rows["adaptation_time_ms"] = None
    rows["encoder_eligible"] = False
    responses = []
    for name in ("snpp39", "snpp50", "snpp51", "all_but_snpp51"):
        table = pq.read_table(subsets / name / "motor_matrix.parquet").to_pandas()
        table["sensory_subset"] = name
        table["interpretation"] = "type-level LIF model response; not measured sensory tuning"
        responses.append(table)
    responses = pd.concat(responses, ignore_index=True)
    evidence = {
        typ: {
            "candidate_subtype": subtype,
            "level": "supported_type_only",
            "scope": (
                "MANC type analogy; no LF MaleCNS cell-level morphology or physiology verified"
            ),
            "sources": [PAPER, PHYSIOLOGY, f"{EXPLORER}/{typ}.html"],
            "encoder_eligible": False,
        }
        for typ, (subtype, _) in TYPE_EVIDENCE.items()
    }
    report = {
        "cells": len(rows),
        "type_counts": {str(k): int(v) for k, v in rows.type.value_counts().items()},
        "manc_body_id_present": int(rows.mancBodyid.notna().sum()),
        "cell_subtype_confirmed": 0,
        "measured_tuning_count": 0,
        "direct_mapped_motor_pairs": int(rows.direct_mapped_motor_pairs.sum()),
        "two_hop_mapped_motor_paths": int(rows.two_hop_mapped_motor_paths.sum()),
        "next_experiments": [
            "Compare the 12 explicit MANC body matches with morphology and downstream partners",
            "Test single-cell and leave-one-out input where type sweeps cannot resolve effects",
            "Obtain direct LF cell physiology before assigning position or direction tuning",
        ],
    }
    with stage_output(output) as stage:
        rows.to_parquet(stage / "sensory_catalogue.parquet", index=False)
        responses.to_parquet(stage / "functional_responses.parquet", index=False)
        write_json(stage / "subtype_evidence.json", evidence)
        write_json(
            stage / "unresolved_mappings.json",
            {
                "body_ids": [int(x) for x in rows.body_id],
                "reason": "No reviewed cell-level LF morphology plus direct tuning measurement",
            },
        )
        (stage / "mapping_candidates.yaml").write_text(
            yaml.safe_dump(
                {
                    "status": "research_only_not_an_encoder_profile",
                    "candidates": [{"type": typ, **value} for typ, value in evidence.items()],
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        hashes = {
            key: file_hashes(path)
            for key, path in {
                "catalogue": Path(catalogue),
                "profile": Path(profile),
                "motor_profile": Path("configs/bridge/lf_tibia_v1.yaml"),
                "pathway_edges": Path(pathway) / "edges.parquet",
                "pathway_paths": Path(pathway) / "paths.parquet",
                **{
                    f"{name}_motor_matrix": Path(subsets) / name / "motor_matrix.parquet"
                    for name in ("snpp39", "snpp50", "snpp51", "all_but_snpp51")
                },
            }.items()
        }
        write_json(
            stage / "provenance.json",
            {
                "schema": 1,
                "input_hashes": hashes,
                "source_urls": [PAPER, PHYSIOLOGY, EXPLORER],
                "catalogue_sha256": hashlib.sha256(
                    (stage / "sensory_catalogue.parquet").read_bytes()
                ).hexdigest(),
            },
        )
        write_json(stage / "report.json", report)
        (stage / "report.md").write_text(
            "# LF tibia sensory characterization\n\n"
            f"Reviewed cells: {report['cells']}; explicit MANC body IDs: "
            f"{report['manc_body_id_present']}; confirmed cell subtypes: 0.\n\n"
            f"Direct mapped-motor pairs: {report['direct_mapped_motor_pairs']}; "
            f"enumerated two-hop motor paths: {report['two_hop_mapped_motor_paths']}.\n\n"
            "SNpp39 (hook), SNpp50 (claw), and SNpp51 (claw) have type-level "
            "anatomical support only. No individual LF cell has a verified tuning "
            "function or a new encoder assignment. Prior motor responses are LIF "
            "model results, not sensory physiology. See docs/sensory-characterization.md "
            "and docs/sensory-subtype-mapping.md.\n",
            encoding="utf-8",
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
