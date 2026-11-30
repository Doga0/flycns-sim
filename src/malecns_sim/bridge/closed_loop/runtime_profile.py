"""Observational timings around the existing backend; no dynamics or routing policy."""

import cProfile
import os
import platform
import pstats
import threading
from collections import defaultdict
from time import perf_counter

import numpy as np
import psutil
from brian2 import second

from malecns_sim.cns.graph.store import file_hashes, write_json


class RuntimeProfile:
    """Coarse phases in both modes; detailed method/Brian2 timing only when enabled.

    Brian2 runner timings and Python cumulative times overlap with outer phases.
    They must not be added together. Fresh process does not imply cold OS cache.
    """

    def __init__(self, enabled=True, python_windows=3):
        if python_windows < 0:
            raise ValueError("Python profiling window count must be nonnegative")
        self.enabled = enabled
        self.python_windows = python_windows
        self.phases = defaultdict(float)
        self.calls = defaultdict(int)
        self.runners = defaultdict(float)
        self.runner_kinds = {}
        self.windows = []
        self.python = cProfile.Profile()
        self.restorations = []
        self.process = psutil.Process()
        self.peak_rss = self.process.memory_info().rss
        self.stop = threading.Event()
        self.started = None
        self.stack = []

    def __enter__(self):
        self.started = perf_counter()

        def sample():
            while not self.stop.wait(0.02):
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

        self.sampler = threading.Thread(target=sample, daemon=True)
        self.sampler.start()
        return self

    def __exit__(self, *_exc):
        for obj, name, original in reversed(self.restorations):
            setattr(obj, name, original)
        self.stop.set()
        self.sampler.join()
        return False

    def call(self, label, function, *args, **kwargs):
        if label == "body_read_inclusive":
            label = (
                "physics_guard_reads" if "physics_inclusive" in self.stack else "body_snapshot_read"
            )
        self.stack.append(label)
        trace = self.enabled and label in {"network_construction", "input_construction"}
        if trace:
            self.python.enable()
        began = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            if trace:
                self.python.disable()
            self.stack.pop()
            self.phases[label] += perf_counter() - began
            self.calls[label] += 1

    def wrap(self, obj, name, label):
        original = getattr(obj, name)
        self.restorations.append((obj, name, original))

        def timed(*args, **kwargs):
            return self.call(label, original, *args, **kwargs)

        setattr(obj, name, timed)

    def bind(self, scheduler, graph):
        self.scheduler = scheduler
        self.neural = scheduler.neural
        self.graph = graph
        if not self.enabled:
            return
        for obj, method, label in (
            (scheduler.body, "read", "body_read_inclusive"),
            (scheduler.body, "advance", "physics_inclusive"),
            (scheduler.body, "apply", "command_application"),
            (scheduler.encoder, "encode", "sensory_encoding"),
            (scheduler.decoder, "decode", "motor_decoding"),
            (scheduler.neural, "inject_events", "event_injection"),
            (scheduler.neural, "advance", "neural_advance_inclusive"),
            (scheduler.neural, "spikes_since", "spike_retrieval"),
        ):
            self.wrap(obj, method, label)
        self.bind_network(scheduler.neural)
        if scheduler.on_sample is not None:
            self.wrap(scheduler, "on_sample", "sampling_callback")

    def bind_network(self, neural):
        self.neural, self.graph = neural, neural.graph
        if not self.enabled:
            return
        network = neural.network
        original = network.run
        self.restorations.append((network, "run", original))

        def measured(*args, **kwargs):
            start = float(network.t / second) * 1000
            began = perf_counter()
            trace = len(self.windows) < self.python_windows
            if trace:
                self.python.enable()
            try:
                result = original(*args, **{**kwargs, "profile": True})
            finally:
                if trace:
                    self.python.disable()
            elapsed = perf_counter() - began
            self.windows.append(
                {
                    "start_ms": start,
                    "stop_ms": float(network.t / second) * 1000,
                    "wall_seconds": elapsed,
                }
            )
            for name, value in network.profiling_info:
                self.runners[name] += float(value / second)
            for obj in network.sorted_objects:
                kind = type(obj).__name__
                if obj is neural.state_guard:
                    kind = "finite_state_guard"
                elif kind == "NetworkOperation":
                    kind = "selected_spike_monitoring"
                self.runner_kinds[obj.name] = kind
            return result

        network.run = measured

    def finish(self, directory, *, duration_ms):
        """Store final-state diagnostics and attributable, explicitly nested timings."""
        stats = pstats.Stats(self.python).stats if self.enabled else {}
        functions = [
            {
                "file": filename,
                "line": line,
                "function": name,
                "calls": entry[1],
                "self_seconds": entry[2],
                "cumulative_seconds": entry[3],
            }
            for (filename, line, name), entry in stats.items()
        ]
        functions.sort(key=lambda row: (-row["cumulative_seconds"], row["file"], row["line"]))
        if self.enabled:
            self.python.dump_stats(str(directory / "python_profile.pstats"))
        state = {
            name: np.asarray(getattr(self.neural.neurons, name + "_")[:]).copy()
            for name in ("v", "g")
        }
        np.savez_compressed(directory / "final_neural_state.npz", **state)
        counts = np.asarray(self.neural.spike_monitor.count[:], dtype=np.int64)
        degree = np.bincount(self.graph.src, minlength=len(self.graph.body_ids))
        queued = int(np.dot(degree, counts))
        categories = defaultdict(float)
        for name, seconds in self.runners.items():
            categories[self.runner_kinds.get(name, "unclassified")] += seconds
        execution = self.phases.get("scheduler_execution", self.phases.get("neural_execution", 0))
        completed = self.scheduler.time_ms if hasattr(self, "scheduler") else self.neural.time_ms
        report = {
            "schema": 1,
            "detailed_profiling": self.enabled,
            "python_network_windows_profiled": min(self.python_windows, len(self.windows)),
            "python_profiling_scope": (
                "construction plus first configured Network.run windows only; "
                "Python times are sampled, Brian runner times cover all windows"
            ),
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "logical_cpus": psutil.cpu_count(),
                "physical_cpus": psutil.cpu_count(False),
                "ram_bytes": psutil.virtual_memory().total,
                "processor": platform.processor(),
                "thread_environment": {
                    key: os.environ.get(key)
                    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
                },
            },
            "phase_seconds_inclusive": dict(self.phases),
            "phase_calls": dict(self.calls),
            "existing_scheduler_phase_ms": dict(self.scheduler.perf_ms)
            if hasattr(self, "scheduler")
            else None,
            "brian_runner_seconds": dict(self.runners),
            "brian_runner_kinds": self.runner_kinds,
            "brian_category_seconds": dict(categories),
            "network_run_windows": self.windows,
            "python_functions_by_cumulative_time": functions[:80],
            "python_compilation_functions": [
                r
                for r in functions
                if r["function"] in {"compile", "create_code_objects", "before_run"}
            ],
            "first_network_run_seconds": self.windows[0]["wall_seconds"] if self.windows else None,
            "subsequent_network_run_seconds": sum(r["wall_seconds"] for r in self.windows[1:]),
            "peak_rss_bytes_sampled": self.peak_rss,
            "memory_sampling_interval_ms": 20,
            "duration_ms": duration_ms,
            "completed_duration_ms": completed,
            "execution_seconds": execution,
            "scheduler_residual_seconds": max(
                0.0,
                execution
                - sum(
                    self.phases.get(label, 0.0)
                    for label in (
                        "body_snapshot_read",
                        "physics_inclusive",
                        "command_application",
                        "sensory_encoding",
                        "motor_decoding",
                        "event_injection",
                        "neural_advance_inclusive",
                        "spike_retrieval",
                        "sampling_callback",
                    )
                ),
            )
            if "scheduler_execution" in self.phases and self.enabled
            else None,
            "execution_rtf": completed / 1000 / execution if execution else None,
            "neural_steps_per_second": self.neural.time_ms / self.neural.config.dt_ms / execution
            if execution
            else None,
            "queued_recurrent_edge_events": queued,
            "queued_recurrent_edge_events_per_second": queued / execution if execution else None,
            "delivered_synaptic_events": None,
            "synaptic_event_definition": (
                "out-degree times emitted spike counts, including zero-weight edges and pending "
                "delay tail; not contact counts or delivered voltage updates"
            ),
            "timing_definition": (
                "inclusive nested phases; Brian runner/Python timings overlap; do not sum levels; "
                "scheduler residual includes observation overhead; NumPy reference engine, "
                "not runtime C++/GPU kernel compilation"
            ),
            "final_neural_state": file_hashes(directory / "final_neural_state.npz"),
        }
        write_json(directory / "runtime_profile.json", report)
        return report
