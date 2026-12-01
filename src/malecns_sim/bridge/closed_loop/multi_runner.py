"""Run reviewed channels in one full-CNS Brian2 network and one MuJoCo body."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import yaml

from malecns_sim.bridge.closed_loop.channels import Channel, ChannelRegistry, MultiJointMuJoCoBody
from malecns_sim.bridge.closed_loop.clocks import Clocks, steps
from malecns_sim.bridge.closed_loop.multi_recorder import save_multichannel
from malecns_sim.bridge.closed_loop.perturbation import JointTorque
from malecns_sim.bridge.closed_loop.runner import body_fingerprint, digest
from malecns_sim.bridge.closed_loop.scheduler import ClosedLoopScheduler
from malecns_sim.bridge.decoder import MotorDecoder
from malecns_sim.bridge.mapping import MotorMapping
from malecns_sim.bridge.sensory.validate import validate_mapping as validate_sensory
from malecns_sim.bridge.store import stage_output
from malecns_sim.bridge.validate import validate_mapping as validate_motor
from malecns_sim.cns.graph.store import CNSGraph, file_hashes, write_json
from malecns_sim.cns.graph.validate import validate_graph
from malecns_sim.io.catalogue import IOCatalog
from malecns_sim.io.validate import validate_catalogue
from malecns_sim.neural.backends.base import NeuralGraph
from malecns_sim.neural.backends.brian2_lif import Brian2LIFBackend
from malecns_sim.neural.config import load_config
from malecns_sim.simulation.fly import build_fly


def resolve_channels(config, catalogue, sim, graph_hash, catalogue_hash, observe):
    """Legacy paired profiles or independently declared, explicitly resolved endpoints."""
    independent = config["version"] == "independent-io-v1"
    if independent and "channels" in config:
        raise ValueError("Independent configuration must not contain paired channels")
    if independent and any(
        not isinstance(config.get(k, []), list) for k in ("motor_channels", "sensory_channels")
    ):
        raise ValueError("Independent endpoints must be lists")
    endpoints, hashes, cache = {}, {}, {}
    sources = (
        [
            (kind, item)
            for kind in ("motor", "sensory")
            for item in config.get(kind + "_channels", ())
        ]
        if independent
        else [(None, item) for item in config["channels"]]
    )
    seen = set()
    for kind, item in sources:
        name = item["id"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Endpoint ID must be a nonempty string")
        if (kind, name) in seen:
            raise ValueError("Duplicate endpoint ID")
        seen.add((kind, name))
        fields = (
            {kind: item.get("mapping")}
            if independent
            else {k: item.get(k + "_mapping") for k in ("motor", "sensory")}
        )
        if not item.get("enabled", True):
            if any(fields.values()):
                raise ValueError("Disabled channel must not carry active mappings")
            continue
        if not all(fields.values()):
            raise ValueError(
                "Active channel needs explicit sensory and motor mappings"
                if not independent
                else "Active endpoint needs an explicit mapping"
            )
        endpoint = endpoints.setdefault(name, {})
        recorded = hashes.setdefault(name, {"evidence_level": item["evidence_level"]})
        for direction, path in fields.items():
            key = (direction, str(path))
            if key not in cache:
                validator = validate_motor if direction == "motor" else validate_sensory
                mapping = observe("mapping_validation", validator, path, catalogue, sim)
                manifest_path = Path(path) / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    manifest["graph_manifest"] != graph_hash
                    or manifest["catalogue_manifest"] != catalogue_hash
                ):
                    raise ValueError("Cross-channel graph/catalogue provenance mismatch")
                cache[key] = (mapping, file_hashes(manifest_path))
            mapping, fingerprint = cache[key]
            if independent and direction == "motor":
                selected = tuple(c for c in mapping.channels if c["name"] == name)
                if len(selected) != 1:
                    raise ValueError("Motor endpoint ID is absent from mapping artifact")
                mapping = MotorMapping(
                    mapping.policy,
                    selected,
                    tuple(r for r in mapping.rows if r["channel"] == name),
                    mapping.motor_identity,
                )
            endpoint[direction] = mapping
            recorded[direction] = fingerprint
            if independent:
                recorded.setdefault("evidence_by_direction", {})[direction] = item["evidence_level"]
    channels = [
        Channel(name, values.get("sensory"), values.get("motor"))
        for name, values in endpoints.items()
    ]
    return channels, hashes


def run_experiment(config, output, *, runtime_profile=None):
    """Resolve every active mapping before creating one shared persistent CNS."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)

    def observe(label, function, *args, **kwargs):
        if runtime_profile is None:
            return function(*args, **kwargs)
        return runtime_profile.call(label, function, *args, **kwargs)

    if config.get("version") not in {
        "closed-loop-multichannel-v1",
        "closed-loop-multichannel-load-v2",
        "independent-io-v1",
    }:
        raise ValueError("Unknown multi-channel configuration")
    clocks = Clocks(**config["clocks"])
    duration = float(config["duration_ms"])
    steps(duration, clocks.motor_dt_ms)
    safety = config["safety"]
    if duration > safety["max_duration_ms"]:
        raise ValueError("Duration exceeds engineering safety guard")
    lif = load_config(config["lif_config"])
    if digest(lif.to_dict()) != config["expected_lif_config_sha256"]:
        raise ValueError("LIF config differs from reviewed expected hash")
    if lif.dt_ms != clocks.neural_dt_ms:
        raise ValueError("LIF and scheduler clocks differ")
    graph_path, catalogue_path = Path(config["graph"]), Path(config["catalogue"])
    observe("catalogue_validation", validate_catalogue, catalogue_path, graph_path)
    catalogue = observe("catalogue_loading", IOCatalog.load, catalogue_path)
    sim = observe("body_construction", build_fly)
    if sim.model.opt.timestep * 1000 != clocks.physics_dt_ms:
        raise ValueError("Body and scheduler clocks differ")
    graph_hash = file_hashes(graph_path / "manifest.json")
    catalogue_hash = file_hashes(catalogue_path / "manifest.json")
    channels, mapping_hashes = resolve_channels(
        config, catalogue, sim, graph_hash, catalogue_hash, observe
    )
    registry = ChannelRegistry(
        channels, sensory_dt_ms=clocks.sensory_dt_ms, motor_dt_ms=clocks.motor_dt_ms
    )
    if config["encoder_mode"] not in {"poisson", "explicit_spikes"}:
        raise ValueError("Unknown sensory event mode")
    mode = config.get("mode", "feedback_on")
    if mode not in {"feedback_on", "feedback_off", "sensory_clamp", "motor_clamp"}:
        raise ValueError("Unknown closed-loop mode")
    body_hash = body_fingerprint(sim.model)
    perturbations = []
    for source in config.get("perturbations", ()):
        if source["channel"] not in registry.joints:
            raise ValueError("External load refers to inactive channel")
        fields = {k: v for k, v in source.items() if k != "channel"}
        if "joint" in fields and fields["joint"] != registry.joints[source["channel"]]:
            raise ValueError("External load joint differs from explicit channel")
        fields["joint"] = registry.joints[source["channel"]]
        torque = JointTorque.from_config(fields, sim.model)
        if torque.stop_ms > duration:
            raise ValueError("External load exceeds experiment duration")
        perturbations.append(torque)
    if perturbations and config["version"] == "closed-loop-multichannel-v1":
        raise ValueError("External loads require the v2 multi-channel profile")
    body = MultiJointMuJoCoBody(sim, registry, clocks, safety, perturbations)
    for name, offset in config.get("initial_offsets_rad", {}).items():
        if name not in registry.joints or not np.isfinite(offset):
            raise ValueError("Unknown/nonfinite initial channel offset")
        reader = body.readers[registry.joints[name]]
        sim.data.qpos[reader.qpos_address] += offset
    mujoco.mj_forward(sim.model, sim.data)
    body.read()
    provenance = {
        "schema": 1,
        "config": config,
        "config_sha256": digest(config),
        "graph_manifest": graph_hash,
        "catalogue_manifest": catalogue_hash,
        "lif_config_sha256": digest(lif.to_dict()),
        "body_model_sha256": body_hash,
        "mapping_manifests": mapping_hashes,
        "shared_neural_networks": 1,
        "shared_physics_bodies": 1,
        "activity_source": "CONNECTOME_DRIVEN",
        "cns_simulated": True,
        "external_perturbations": [vars(p) for p in perturbations],
        "causal_order": (
            "read/encode at t; advance neural and old-target physics; decode/apply at boundary"
        ),
    }
    with (
        observe("graph_loading", CNSGraph.load, graph_path) as stored,
        stage_output(output) as stage,
    ):
        observe("graph_validation", validate_graph, stored)
        graph = observe("neural_graph_materialization", NeuralGraph.from_graph, stored)
        if not np.array_equal(graph.node_indices, np.arange(len(graph.body_ids))):
            raise ValueError("Closed loop requires full graph node identity")
        motor_mapping = registry.motor_mapping()
        provenance["motor_population"] = list(motor_mapping.rows)
        monitored = sorted(
            set(registry.input_gains) | {r["node_index"] for r in motor_mapping.rows}
        )
        neural = observe(
            "network_construction",
            Brian2LIFBackend,
            graph,
            lif,
            seed=config["seed"],
            spike_record_nodes=monitored,
        )
        if registry.input_gains:
            observe(
                "input_construction",
                neural.configure_event_input,
                list(registry.input_gains),
                list(registry.input_gains.values()),
            )
        identity = {int(n): int(b) for n, b in zip(graph.node_indices, graph.body_ids)}
        try:
            import psutil
        except ImportError:
            psutil = None
        process = None if psutil is None else psutil.Process()
        peak = [None if process is None else process.memory_info().rss]
        snapshots = []

        def sample(t):
            if config.get("log_progress", False) and abs(t % 100.0) < 1e-8:
                print(f"{mode}: simulated {t:g}/{duration:g} ms", flush=True)
            if process is not None:
                peak[0] = max(peak[0], process.memory_info().rss)
            if (
                config.get("record_replay", False)
                and abs(t / clocks.motor_dt_ms - round(t / clocks.motor_dt_ms)) < 1e-8
            ):
                snapshots.append(
                    observe(
                        "replay_snapshot",
                        lambda: {
                            "time_ms": t,
                            **{
                                name: getattr(sim.data, name).copy()
                                for name in ("qpos", "qvel", "ctrl")
                            },
                        },
                    )
                )

        scheduler = ClosedLoopScheduler(
            body=body,
            neural=neural,
            encoder=registry.encoder(mode=config["encoder_mode"], seed=config["seed"]),
            decoder=MotorDecoder(motor_mapping),
            clocks=clocks,
            safety=safety,
            node_identity=identity,
            input_gains=registry.input_gains,
            mode=mode,
            sensory_clamped_channels=config.get("sensory_clamped_channels", ()),
            motor_clamped_channels=config.get("motor_clamped_channels", ()),
            on_sample=sample,
            measure_performance=True,
        )
        if runtime_profile is not None:
            runtime_profile.bind(scheduler, graph)
        began = perf_counter()
        observe("scheduler_execution", scheduler.run, duration)
        elapsed = perf_counter() - began
        report = observe(
            "serialization",
            save_multichannel,
            stage / "run",
            scheduler,
            provenance,
            wall_seconds=elapsed,
            peak_rss_bytes=peak[0],
        )
        if snapshots:
            observe(
                "replay_compression",
                np.savez_compressed,
                stage / "run/replay.npz",
                **{name: np.asarray([s[name] for s in snapshots]) for name in snapshots[0]},
            )
            report["artifacts"]["replay.npz"] = file_hashes(stage / "run/replay.npz")
            write_json(stage / "run/report.json", report)
        if runtime_profile is not None:
            runtime_profile.finish(stage / "run", duration_ms=duration)
            for name in ("runtime_profile.json", "final_neural_state.npz", "python_profile.pstats"):
                if (stage / "run" / name).exists():
                    report["artifacts"][name] = file_hashes(stage / "run" / name)
            write_json(stage / "run/report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("feedback_on", "feedback_off", "sensory_clamp", "motor_clamp"),
        help="Override the recorded experiment condition without editing its profile",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.mode is not None:
        config["mode"] = args.mode
    print(json.dumps(run_experiment(config, args.output), indent=2))


if __name__ == "__main__":
    main()
