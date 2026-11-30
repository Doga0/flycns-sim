"""Observation must preserve an active, delayed, persistent reference network."""

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from malecns_sim.bridge.closed_loop.runtime_profile import RuntimeProfile
from malecns_sim.bridge.closed_loop.runtime_report import compare_state
from malecns_sim.cns.graph.store import file_hashes, write_json
from malecns_sim.neural.backends.brian2_lif import Brian2LIFBackend


def test_profile_preserves_active_events_and_final_state(graph_factory, tmp_path):
    results = []
    for enabled in (False, True):
        directory = tmp_path / str(enabled)
        directory.mkdir()
        with RuntimeProfile(enabled=enabled) as profile:
            backend = profile.call("network_construction", Brian2LIFBackend, graph_factory())
            backend.configure_event_input([0], [68.75])
            original = backend.network.run
            profile.bind_network(backend)

            def execute():
                for tick in range(20):
                    backend.inject_events(
                        [{"node_index": 0, "t_ms": tick}] if tick in (0, 4, 10) else []
                    )
                    backend.advance(1)

            profile.call("neural_execution", execute)
            report = profile.finish(directory, duration_ms=20)
            results.append((backend.get_spikes(), np.load(directory / "final_neural_state.npz")))
            assert backend.total_spikes > 0
            assert report["queued_recurrent_edge_events"] > 0
            if enabled:
                assert len(report["network_run_windows"]) == 20
                assert report["network_run_windows"][-1]["stop_ms"] == pytest.approx(20)
                assert report["brian_category_seconds"]["StateUpdater"] > 0
            else:
                assert not report["network_run_windows"]
        assert backend.network.run == original
        assert json.loads((directory / "runtime_profile.json").read_text())["duration_ms"] == 20
    for a, b in zip(results[0][0], results[1][0]):
        np.testing.assert_array_equal(a, b)
    for key in ("v", "g"):
        np.testing.assert_array_equal(results[0][1][key], results[1][1][key])


def test_profile_restores_wrappers_on_failure():
    class Target:
        def fail(self):
            raise ValueError("expected")

    target = Target()
    original = target.fail
    with pytest.raises(ValueError, match="expected"), RuntimeProfile() as profile:
        profile.wrap(target, "fail", "failure")
        target.fail()
    assert target.fail == original
    assert profile.calls["failure"] == 1


def test_comparison_checks_identity_and_state_integrity(tmp_path):
    directories = [tmp_path / name for name in ("a", "b")]
    identity = {
        "config": {},
        "duration_ms": 20,
        "seed": 42,
        "graph_provenance": {},
        "stimuli": [],
        "silence_events": [],
    }
    for directory in directories:
        directory.mkdir()
        np.savez_compressed(directory / "final_neural_state.npz", v=[-0.052], g=[0.0])
        write_json(
            directory / "runtime_profile.json",
            {"final_neural_state": file_hashes(directory / "final_neural_state.npz")},
        )
        write_json(directory / "experiment.json", identity)
        pq.write_table(pa.table({"t_ms": [1.0], "node_index": [0]}), directory / "spikes.parquet")
    assert compare_state(*directories)["passed"]
    write_json(directories[1] / "experiment.json", {**identity, "seed": 43})
    assert not compare_state(*directories)["passed"]
    np.savez_compressed(directories[1] / "final_neural_state.npz", v=[0.0], g=[0.0])
    with pytest.raises(ValueError, match="hash mismatch"):
        compare_state(*directories)


def test_aborted_interval_does_not_count_requested_time_as_completed(tmp_path):
    with RuntimeProfile(enabled=False) as profile:
        profile.neural = SimpleNamespace(
            neurons=SimpleNamespace(v_=np.array([-0.052]), g_=np.zeros(1)),
            spike_monitor=SimpleNamespace(count=np.zeros(1, dtype=np.int64)),
            time_ms=11.0,
            config=SimpleNamespace(dt_ms=0.1),
        )
        profile.graph = SimpleNamespace(src=np.array([], dtype=np.int32), body_ids=[1])
        # Neural window finished but physics aborted before the next causal boundary.
        profile.scheduler = SimpleNamespace(time_ms=10.0, perf_ms={})
        profile.phases["scheduler_execution"] = 1.0
        report = profile.finish(tmp_path, duration_ms=200)
    assert report["duration_ms"] == 200
    assert report["completed_duration_ms"] == 10
    assert report["execution_rtf"] == 0.01
