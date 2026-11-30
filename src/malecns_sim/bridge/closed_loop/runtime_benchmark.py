"""Measure the reference runtime without changing its scientific configuration."""

import argparse
import gc
import importlib.metadata
import json
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

import yaml

from malecns_sim.bridge.closed_loop.clocks import steps
from malecns_sim.bridge.closed_loop.multi_runner import run_experiment
from malecns_sim.bridge.closed_loop.runtime_profile import RuntimeProfile
from malecns_sim.bridge.store import stage_output
from malecns_sim.cns.graph.store import CNSGraph, file_hashes, write_json
from malecns_sim.cns.graph.validate import validate_graph
from malecns_sim.neural.backends.base import NeuralGraph
from malecns_sim.neural.backends.brian2_lif import Brian2LIFBackend
from malecns_sim.neural.config import load_config
from malecns_sim.neural.result import save_result

PROTOCOL = Path("configs/profiling/runtime_v1.yaml")


def no_input(protocol, duration, advance_ms, output, profile):
    """One full network; bulk calls are a no-feedback diagnostic only."""
    lif = load_config(protocol["lif_config"])
    ticks = steps(duration, advance_ms)
    lif.steps(advance_ms)
    with (
        profile.call("graph_loading", CNSGraph.load, protocol["graph"]) as stored,
        stage_output(output) as stage,
    ):
        profile.call("graph_validation", validate_graph, stored)
        graph = profile.call("neural_graph_materialization", NeuralGraph.from_graph, stored)
        neural = profile.call(
            "network_construction",
            Brian2LIFBackend,
            graph,
            lif,
            seed=protocol["seed"],
            spike_record_nodes=[],
        )
        profile.bind_network(neural)

        def execute():
            for _ in range(ticks):
                neural.advance(advance_ms)

        profile.call("neural_execution", execute)
        summary = profile.call(
            "serialization",
            save_result,
            neural,
            stage / "run",
            experiment="runtime_no_input",
            extra={"advance_ms": advance_ms},
        )
        profile.finish(stage / "run", duration_ms=duration)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--workload", choices=("no_input", "lf", "bilateral"), required=True)
    parser.add_argument("--duration-ms", type=float, required=True)
    parser.add_argument(
        "--advance-ms",
        type=float,
        default=1,
        help="No-input diagnostic only; never batches feedback",
    )
    parser.add_argument("--detail", choices=("on", "off"), default="on")
    parser.add_argument(
        "--python-windows",
        type=int,
        default=3,
        help="Python call profiling samples first N windows; Brian timers cover all",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Fresh network each time, same process; first OS cache uncontrolled",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    if protocol["version"] != "runtime-baseline-v1":
        parser.error("Unknown protocol")
    if args.duration_ms not in protocol["allowed_durations_ms"] or args.repeat < 1:
        parser.error("Duration must be in protocol and repeat must be positive")
    if args.python_windows < 0:
        parser.error("Python profiling windows must be nonnegative")
    if args.workload != "no_input":
        if args.advance_ms != 1:
            parser.error("Closed-loop windows must remain 1 ms")
        config = yaml.safe_load(Path(protocol["workloads"][args.workload]).read_text("utf-8"))
        if args.duration_ms != config["duration_ms"]:
            parser.error("Use the unchanged physical load profile duration")
        if config["seed"] != protocol["seed"]:
            parser.error("Protocol and workload seeds differ")
    if args.output.exists():
        parser.error("Output exists; choose a new directory")
    # Refuse the entire existing parent, including partial previous attempts.
    args.output.mkdir(parents=True)
    revision = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if shutil.which("git")
        else None
    )
    metadata = {
        "protocol": protocol,
        "protocol_hash": file_hashes(args.protocol),
        "workload": args.workload,
        "duration_ms": args.duration_ms,
        "advance_ms": args.advance_ms,
        "detail": args.detail,
        "python_windows": args.python_windows,
        "source_revision": revision or None,
        "instrumentation_hashes": {
            name: file_hashes(Path(__file__).with_name(name))
            for name in ("runtime_benchmark.py", "runtime_profile.py", "multi_runner.py")
        },
        "source_tree": "may contain uncommitted instrumentation; archive diff with report",
        "lock_hash": file_hashes(Path("uv.lock")),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("brian2", "numpy", "mujoco", "flygym", "pyarrow", "psutil")
        },
        "cache_definition": "No cache flush. Validation reads all artifacts before construction.",
        "trials": [],
    }
    for repeat in range(args.repeat):
        gc.collect()
        output = args.output / f"trial_{repeat:02d}"
        began = perf_counter()
        with RuntimeProfile(
            enabled=args.detail == "on", python_windows=args.python_windows
        ) as profile:
            if args.workload == "no_input":
                no_input(protocol, args.duration_ms, args.advance_ms, output, profile)
            else:
                run_experiment(config, output, runtime_profile=profile)
        elapsed = perf_counter() - began
        metadata["trials"].append(
            {
                "output": output.name,
                "cache": "fresh_process_os_cache_uncontrolled"
                if repeat == 0
                else "same_process_repeat",
                "total_seconds_excluding_imports": elapsed,
                "total_rtf_excluding_imports": args.duration_ms / 1000 / elapsed,
                "artifacts": {
                    path.name: file_hashes(path)
                    for path in sorted((output / "run").iterdir())
                    if path.is_file()
                },
            }
        )
        write_json(args.output / "benchmark.json", metadata)
        print(json.dumps(metadata["trials"][-1]), flush=True)
        del profile


if __name__ == "__main__":
    main()
