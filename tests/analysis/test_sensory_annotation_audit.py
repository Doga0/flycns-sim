"""The research catalogue must not turn type analogies into encoder assignments."""

import json

import pandas as pd
import pytest

from malecns_sim.analysis.sensory_annotation_audit import build


@pytest.mark.io_catalogue
def test_real_sensory_catalogue_keeps_cell_properties_unknown(tmp_path):
    output = tmp_path / "characterization"
    report = build(output)
    cells = pd.read_parquet(output / "sensory_catalogue.parquet")
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))

    assert report["cells"] == 23
    assert report["manc_body_id_present"] == 12
    assert len(set(cells.body_id)) == 23
    assert set(cells.candidate_evidence_level) == {"supported_type_only", "unresolved"}
    assert cells.confirmed_cell_subtype.isna().all()
    assert cells.measured_tuning_function.isna().all()
    assert cells.fanc_body_id.isna().all()
    assert not cells.encoder_eligible.any()
    assert "pathway_edges" in provenance["input_hashes"]
    assert "snpp51_motor_matrix" in provenance["input_hashes"]

    with pytest.raises(FileExistsError):
        build(output)
