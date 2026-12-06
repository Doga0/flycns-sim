"""Neural locomotion research must preserve exact IDs and reject weak rhythms."""

import numpy as np
import pyarrow as pa
import pytest

from malecns_sim.analysis.neural_locomotion_audit import resolve_populations
from malecns_sim.analysis.neural_locomotion_experiment import source_ids
from malecns_sim.analysis.neural_locomotion_rhythm import bh_q_values, rhythm_metrics
from malecns_sim.io.catalogue import IOCatalog


def _fixture():
    profile = {
        "descending": {"DNg100": {"L": [1], "R": [2]}},
        "core_t1_left_crosswalk": {
            "E1": {"manc_body_id": 110, "malecns_body_id": 10},
            "E2": {"manc_body_id": 111, "malecns_body_id": 11},
            "I1": {"manc_body_id": 112, "malecns_body_id": 12},
        },
        "core_type_candidates": {"E1": "a", "E2": "b", "I1": "c"},
        "leg_motor_observation": {"role": "motor", "subclass": ["fl"]},
    }
    data = {
        "body_id": [1, 2, 10, 11, 12, 20],
        "node_index": [0, 1, 2, 3, 4, 5],
        "role": ["descending", "descending", "interneuron", "interneuron", "interneuron", "motor"],
        "type": ["DNg100", "DNg100", "a", "b", "c", "Ti flexor MN"],
        "side": ["L", "R", "L", "L", "L", "L"],
        "subclass": ["xl", "xl", "IR", "IR", "IR", "fl"],
        "somaNeuromere": ["T1"] * 6,
        "mancBodyid": [None, None, 110.0, 111.0, 112.0, None],
        "mancType": [None] * 6,
        "consensus_nt": ["acetylcholine"] * 6,
    }
    return profile, IOCatalog(None, {}, pa.table(data))


def test_exact_crosswalk_and_descending_selection():
    profile, catalog = _fixture()
    selected = resolve_populations(profile, catalog)
    assert set(selected.body_id) == {1, 2, 10, 11, 12, 20}
    assert source_ids(profile, "DNg100_L") == (1,)
    assert source_ids(profile, "DNg100_bilateral") == (1, 2)
    assert source_ids(profile, "no_input") == ()
    profile["core_t1_left_crosswalk"]["E2"]["manc_body_id"] = 999
    with pytest.raises(ValueError, match="crosswalk"):
        resolve_populations(profile, catalog)


def test_periodic_signal_and_silence_are_separated():
    counts = np.zeros(200)
    counts[::10] = 2
    result = rhythm_metrics(counts, 10)
    assert result["classification"] == "rhythmicity_candidate"
    assert result["dominant_hz"] == pytest.approx(10, abs=0.5)
    assert rhythm_metrics(np.zeros(200), 10)["classification"] == "insufficient_activity"


def test_multiple_population_correction():
    assert bh_q_values(np.array([0.1, 0.003, 0.3])).tolist() == pytest.approx([0.15, 0.009, 0.3])
    with pytest.raises(ValueError, match="finite"):
        bh_q_values(np.array([0.1, np.nan]))
