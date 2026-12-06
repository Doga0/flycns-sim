# Architecture

Package: `src/malecns_sim/` (about 9,100 lines of Python including tests). Every runnable
tool is a module with a `main()` invoked as `python -m malecns_sim.<module>`; there is no
console-script entry point. Paths below are relative to `src/malecns_sim/` unless noted.

## Layering

```text
            raw Feather tables (data/malecns-v1.0/, unchanged)
                               │
  cns/ ── census, node policy ─┴─> graph build ──> data/processed/malecns-v1.0/published-v1/
                                                     (COO + CSR .npy memmaps, nodes.parquet)
                 ┌───────────────────────────────────────┼───────────────────────┐
                 v                                       v                       │
  neural/  NeuralGraph + signs + Brian2 LIF        io/  role catalogue (io-v1)   │
                 │                                       │                       │
                 │          bridge/ (motor mapping, sensory mapping) <───────────┤
                 │                    │                                          │
                 └──────> bridge/closed_loop/ scheduler <──── simulation/ (FlyGym/MuJoCo body)
```

Dependency rules (verified from imports): `cns` depends on nothing internal; `neural`
depends on `cns.graph.store`; `io` depends on `cns`; `analysis` uses `cns`, `neural` and `bridge.store` only; `simulation` imports nothing from
`cns` except `cns.graph.store.write_json` in `body_io.py`; `bridge` depends on all of them.
Neural-derived commands reach the body only through `bridge/controller.py`;
the separate physics-only `simulation/free_body.py` can apply labeled small
reference probes without CNS data.

## Layer by layer

### `simulation/`: independent physical body and free-body probes (v0.10.2)

`fly.py:build_fly()` remains the shared FlyGym builder. `FlatGroundWorld`
already compiles a free root; earlier "fixed-root" descriptions were inaccurate.
`physical_units.py` audits the compiled model and the 42 hinge correspondences.
`ground_contact.py` reads ground-only contact pairs and distal-leg state.
`free_body.py` runs physics-only passive drop, neutral pose, individual and
simultaneous actuator probes under `configs/physics/free_body_validation_v1.yaml`.
`free_body_replay.py` renders saved MuJoCo states; `free_body_compare.py`
checks Windows/Docker telemetry and full saved poses within tolerance. These physical modules
import neither neural nor CNS data. See [free-body-physics.md](free-body-physics.md).
`standing.py` uses the same body with a versioned 42-target reference pose,
contact-frame force, support polygon and final-window standing gate; no CNS
data is read. See [standing-posture.md](standing-posture.md).
`locomotion.py` builds a separate FlyGym 2.1 demo fly (42 position plus six
adhesion actuators) and runs the upstream tripod CPG. `locomotion_report.py`
compares measured forward motion and six-leg foot contact against a same-body
static control. `locomotion_replay.py` renders saved states and contact gait
diagram. No CNS or bridge object is imported; existing body fingerprints are
unchanged. See [reference-locomotion.md](reference-locomotion.md).

### Observational runtime baseline (v0.9.4)

`bridge/closed_loop/runtime_profile.py` optionally observes the existing
`multi_runner.run_experiment` phases and restores method wrappers afterward.
Detailed mode accumulates Brian2 runner timings across calls and samples Python
call profiling during construction/first windows. It does not modify neural
equations, routing, clocks or scientific provenance. `runtime_benchmark.py`
selects no-input, unchanged LF or bilateral workloads under a versioned protocol;
`runtime_report.py` reads trials and checks final state/spike equivalence.
See [runtime-profiling.md](runtime-profiling.md) for nested timing and cache limits.

### `cns/`: raw data and anatomical graph (v0.1–v0.2)

| File | Responsibility |
| --- | --- |
| `cns/download.py` | Download the three MaleCNS v1.0 Feather files from GCS with size + MD5 checks, atomic `.part` rename |
| `cns/dataset.py` | `CNSDataset.load()`: read tables unchanged into pandas |
| `cns/inspect.py`, `cns/census.py` | Print schemas/labels; audit membership under each node policy |
| `cns/graph/policy.py` | Declarative node selection from `configs/graph/{published,all-annotated,traced}.yaml` (no Python expressions) |
| `cns/graph/build.py` | Stream connections in batches, external sort/merge into unique directed edges; write COO (`src/dst/contacts.npy`), outgoing CSR, `body_ids.npy`, `nodes.parquet`, `manifest.json`, `audit.json` |
| `cns/graph/store.py` | `CNSGraph.load()`: read-only memory-mapped access; `file_hashes`, `write_json` helpers used everywhere |
| `cns/graph/validate.py` | Structural, contact-conservation and hash validation |
| `cns/graph/query.py` | Neighborhood inspection and plotting CLI |

Node index = rank of body ID (ascending). Edges are sorted `(src, dst)`; self edges kept
(101 in published-v1).

### `neural/`: LIF dynamics (v0.3, extended in v0.7)

| File | Responsibility |
| --- | --- |
| `neural/config.py` | `LIFConfig` (frozen dataclass, validated) loaded from `configs/neural/shiu_lif_v1.yaml` |
| `neural/signs.py` | Transmitter → ±1 sign; unknown labels → 0 by default (`unknown_nt_policy`) |
| `neural/backends/base.py` | `NeuralGraph` (backend-neutral arrays + provenance) and `NeuralBackend` ABC |
| `neural/backends/brian2_lif.py` | `Brian2LIFBackend`, the only backend |
| `neural/stimulus.py` | `Stimulus` schedules; deterministic per-step Poisson events |
| `neural/result.py` | Save/validate sparse spikes, rates, node mapping, provenance |
| `neural/experiments/*` | CLIs: `toy` (3 cells, no data), `subgraph`, `full_cns`, `spontaneous`, `stimulate` |
| `neural/visualize.py` | Raster/rate/trace plots |

Model (per neuron): `dv/dt = (v_rest − v + g)/τ_m`, `dg/dt = −g/τ_s`, threshold −45 mV,
reset/rest −52 mV, refractory 2.2 ms, delay 1.8 ms, dt 0.1 ms. Recurrent synapses add
`w = contacts × sign × 0.275 mV` to `g`. External inputs (stimuli and closed-loop events)
add a fixed gain directly to `v` (68.75 mV by default, enough to force a spike from rest).
Everything uses Brian2 `NumpyCodeObject` (no compiled code generation).

Backend contract (`NeuralBackend`): `reset`, `schedule`, `stimulate`, `silence`, `run`,
`get_spikes` (abstract, v0.3), plus the v0.7 incremental API:
`time_ms`, `total_spikes`, `configure_event_input(nodes, gains_mv)`,
`inject_events(events)`, `advance(duration_ms)`, `spikes_since(cursor)`. The Brian2
implementation keeps one persistent `SpikeGeneratorGroup` for event input, refuses past,
unknown, duplicate or out-of-window events, and supports a selective spike monitor
(`spike_record_nodes`) while still counting all spikes.

### `io/`: functional role catalogue (v0.4)

`io/selectors.py` applies exact-value rules from `configs/io/malecns_io_v1.yaml` to the
released `superclass` (and preserved metadata) to give each node one primary role
(`io/roles.py:NeuronRole`). `io/build.py` writes `published-v1/io-v1/neurons.parquet`.
`io/catalogue.py:IOCatalog` gives exact-match queries (`sensory()`, `motor()`, `by_type()`
…). `io/experiment.py` stimulates an annotated population in the full LIF graph and
classifies activity by role. Role counts in io-v1: sensory 17,937, motor 815, descending
1,316, ascending 1,846, interneuron 144,494, endocrine 94, other 198.

### `simulation/`: body (v0.1)

`simulation/fly.py:build_fly()` composes FlyGym's NeuroMechFly (all biological joints,
position actuators on active leg DOFs with `kp=50`, neutral pose keyframe) on
`FlatGroundWorld` and returns a `FlySimulation(model, data, camera)`. MuJoCo timestep is
0.1 ms. `smoke_test.py` runs it headless (PNG frames + report) or in a viewer and provides
`check_state()` (finite state, no warnings), which the bridges reuse. `body_io.py`
inventories actuators/joints/sensors.

### `bridge/`: one-way bridges (v0.5, v0.6)

Motor direction (CNS → body):

| File | Responsibility |
| --- | --- |
| `bridge/motor_catalogue.py` | Audit motor annotations and the compiled body's actuators |
| `bridge/mapping.py` | `resolve_mapping()`: check explicit body IDs in `configs/bridge/lf_tibia_v1.yaml` (or `six_leg_tibia_v1.yaml`) against catalogue annotations and real actuators → `MotorMapping` |
| `bridge/build.py` | Write `published-v1/bridge-v1/` (or `bridge-six-leg-v1/`) |
| `bridge/decoder.py` | `MotorDecoder.decode(spikes, start, end)`: per-window flexor/extensor population rates → first-order low-pass (τ 20 ms, exact `Decimal` alpha for cross-platform equality) → normalized antagonistic activity → position target, clamped to range and slew |
| `bridge/controller.py` | `BodyController.apply()`: writes `data.ctrl` only on the exact clock boundary; sets engineering `ctrlrange` |
| `bridge/replay.py` | Offline: saved neural run → `decode_trace` → `replay_physics` (+ matched neutral replay) → artifacts |
| `bridge/viewer.py` | Paced local MuJoCo viewer of a replay |
| `bridge/validate.py` | Mapping provenance and replay artifact checks |
| `bridge/store.py` | `stage_output()`: atomic staging directory, refuses existing outputs |

Sensory direction (body → CNS), `bridge/sensory/`:

| File | Responsibility |
| --- | --- |
| `sensory/body_state.py` | `JointStateReader` → `BodyState(t_ms, joint q, qdot, actuator target)`; hides MuJoCo addresses |
| `sensory/catalogue.py` | Audit sensory annotations (`bridge/sensory_catalogue.py` is a compatibility alias) |
| `sensory/mapping.py`, `sensory/build.py` | Resolve `configs/bridge/sensory_lf_tibia_v1.yaml` (23 LF/ProLN chordotonal cells) → `sensory-bridge-v1/` |
| `sensory/encoder.py` | `SensoryEncoder.encode(state, start, end)`: linear position (or directional velocity) → rate → events (`explicit_spikes` phase accumulator or seeded per-node `poisson`) |
| `sensory/replay.py` | Offline: drive the body through a keyframed trajectory, encode, run full-CNS LIF |
| `sensory/validate.py` | Mapping/run validation, Windows/Docker comparison |

### `bridge/closed_loop/`: causal orchestration (v0.7–v0.9)

v0.10.1 extends `ChannelRegistry` with optional independent directions while keeping
the scheduler's order. `motor_channels` / `sensory_channels` are sorted subsets;
the body reads their joint union once, and motor commands still apply together on
the existing boundary. Empty directions yield no commands/events. Legacy paired
profiles retain their contract. `multi_runner.resolve_channels` resolves immutable
artifacts and selects explicit motor channels from a shared mapping artifact.
`motor_coverage.py` audits all compiled actuators and every catalogued motor cell;
`controlled_replay.py` runs labeled test traces without a neural engine;
`motor_observation.py` gates real-CNS observations on the full LF regression.
See [six-leg-interface.md](six-leg-interface.md).

| File | Responsibility |
| --- | --- |
| `closed_loop/clocks.py` | `Clocks` with integer-ratio checks; `check()` asserts scheduler/neural/body times agree within 1e-7 ms |
| `closed_loop/scheduler.py` | `MuJoCoBody` (read/advance/apply plus joint offset and velocity guards) and `ClosedLoopScheduler.run()` |
| `closed_loop/runner.py` | `prepare()` (config, LIF hash, catalogue, both mappings, clock consistency, body fingerprint) and `run_experiment()` over conditions |
| `closed_loop/recorder.py` | `save_run()`: parquet tables, provenance, report, optional frames, partial artifacts on abort |
| `closed_loop/validate.py` | `validate_run`, `compare_conditions` (acceptance), `compare_reproductions` (Windows vs Docker) |
| `closed_loop/perturbation.py` | `JointTorque`: named hinge, time-only step or ramp-hold-release torque, applied through MuJoCo `qfrc_applied` each physics step |
| `closed_loop/load_sweep.py` | Physics-only amplitude calibration; records actual joint displacement and nominal v1 encoder rate |
| `closed_loop/seed_report.py` | Aggregate declared seed runs read-only; require matching profiles and refuse missing/repeated seeds |
| `closed_loop/channels.py` | Sorted channel registry, collision checks and joint-state routing around one neural/body state |
| `closed_loop/multi_runner.py` | Resolve active channel artifacts, then run one full CNS and one MuJoCo body |
| `closed_loop/multi_recorder.py` | Shared and per-channel traces, provenance hashes and performance measurements |
| `closed_loop/regression.py` | Exact discrete LF load comparison against the frozen v0.8.1 reference |
| `closed_loop/bilateral.py` | Gated real-data baseline/unilateral/bilateral and per-channel clamp matrix |
| `closed_loop/bilateral_report.py` | Read-only functional report against each channel's own motor clamp; distinguishes neutral targets and mechanical coupling |
| `closed_loop/multi_compare.py` | Artifact/provenance validation and exact discrete Windows/Docker comparison with bounded continuous differences |
| `closed_loop/multi_viewer.py` | Offline full-body recorded-state replay and synchronized telemetry cursor; seek/pause and static export |

Config: `configs/closed_loop/lf_tibia_v1.yaml` (200 ms, seed 42, Poisson encoder,
`control_and_sensory` monitor, +0.20 rad initial tibia offset, safety limits).
The separate `lf_tibia_load_v2.yaml` retains the v1 graph, LIF, encoder and decoder
profiles but adds a 1000 ms external load experiment. `motor_clamp` encodes and injects
sensory events and decodes motor spikes while withholding actuator application.
The separate `multichannel_lf_v1.yaml` is a no-load architecture probe with LF
enabled and RF disabled pending explicit mapping. See [multichannel.md](multichannel.md).

### `analysis/`: read-only diagnostics and neural-only research

| File | Responsibility |
| --- | --- |
| `analysis/sensory_motor_paths.py` | `Connectivity` (COO + CSR views), `hop_distances`, `walk_counts` (walks per hop and sign class), `enumerate_paths`, `direct_drive_estimate`, `psp_peak_per_mv` |
| `analysis/pathway_audit.py` | CLI: populations from bridge profiles → `nodes/edges/paths.parquet`, `pathway_summary.json`, `report.json` |
| `analysis/pathway_report.py` | CLI: joins an audit and a sweep (hash-checked) → delivered drive per motor neuron by sign/NT/layer, active neurons, benchmark JSON and Markdown |
| `analysis/activation_sweep.py` | CLI: drive the sensory population (volleys, Poisson rates) in the full LIF, no body → motor spike/latency matrix, layer activity |
| `analysis/sensory_annotation_audit.py` | v0.8.2 read-only join of 23 reviewed LF cells, pathway and prior subtype sweeps; keeps type analogy separate from cell physiology and writes provenance-hashed research artifacts |
| `analysis/neural_locomotion_audit.py` | v0.11.1 exact DNg/core crosswalk against `io-v1`, selected-edge anatomy and leg-motor observation set |
| `analysis/neural_locomotion_experiment.py` | Full existing Shiu LIF, stationary descending drive, selective 407-cell spike monitoring; no body |
| `analysis/neural_locomotion_rhythm.py` | Post-run spectral, autocorrelation and conditional inter-leg phase diagnostics |

Depends on `cns.graph`, `neural` and `bridge.store`. The audit runs no dynamics; the sweep
runs the LIF only. Neither touches the body or changes a profile. Guides: [pathway-audit.md](pathway-audit.md), [lf-tibia-pathway-report.md](lf-tibia-pathway-report.md).
The sensory audit reads prior artifacts without running the LIF; see
[sensory-characterization.md](sensory-characterization.md).
The v0.11.1 research pipeline writes new, hash-linked artifacts under
`outputs/analysis/` and never writes a mapping or commands a FlyGym actuator;
see [neural-locomotion-research.md](neural-locomotion-research.md).

## Closed-loop data flow (one 1 ms tick)

From `scheduler.py:ClosedLoopScheduler.run`:

1. `body.read()` gives the state at `t` (guards: joint offset, velocity).
2. Unless the condition is `feedback_off`: `encoder.encode(state, t, t+1)` gives events,
   stamped with `body_sample_t_ms`; they are injected in `feedback_on` and `motor_clamp`.
3. `neural.advance(1 ms)` (10 Brian2 steps); `spikes_since(cursor)` returns the new
   recorded spikes; `total_spikes` feeds the storm guard.
4. Mapped motor spikes accumulate.
5. `body.advance(1 ms)` (10 MuJoCo steps) under the target already in effect. If configured,
   each step receives the external joint torque for its current time; the profile never
   reads body or neural state.
6. `clocks.check(t+1)`.
7. Every 10 ms: `decoder.decode(window)`, and `body.apply(command)` only in `feedback_on`
   (and `motor_only`), so spikes in `[t−10, t)` affect physics from `t` onward.

Any `SafetyLimit`, `FloatingPointError` or `RuntimeError` sets
`status = ABORTED_SAFETY_LIMIT` and keeps partial records.

Test-only modes `motor_only` (replay recorded motor spikes) and `sensory_only` (driven
body, no motor application) check equivalence with the v0.5/v0.6 offline paths.

## Artifacts and storage

All under git-ignored `data/` and `outputs/`:

- `data/malecns-v1.0/*.feather`: raw tables.
- `data/processed/malecns-v1.0/published-v1/`: graph, plus `io-v1/`, `bridge-v1/`,
  `bridge-six-leg-v1/`, `sensory-bridge-v1/`. `*-docker` siblings are Docker rebuilds
  used for comparisons.
- `outputs/{neural,io,bridge,sensory_bridge,closed_loop,motor_interface,smoke_test}/<run>/`: experiment
  results; each has `provenance.json` and `report.json` or `summary.json` with artifact
  hashes.
- v0.8.1 calibration traces live under a new `outputs/closed_loop/load_sweep_*/`
  directory; full runs add `external_torque_nm` to `timeline.parquet` and preserve
  four matched condition subdirectories.

Wheel packaging copies `configs/*` into the package as `…/profiles/` fallbacks
(`pyproject.toml` `force-include`); `load_config()` prefers the repo copy.

## External dependencies and environment

- No environment variables are required locally. Docker sets `MUJOCO_GL=osmesa` and
  `PYOPENGL_PLATFORM=osmesa`; do not set these for the Windows viewer.
- Network: only `cns.download` (public GCS bucket) and package installation.
- FlyGym is installed from a git tag (`v2.1.0`), so installs need GitHub access.
- Docker image: `uv` builder stage → `python:3.12.11-slim-bookworm` with OSMesa; mounts
  `data/` and `outputs/`; default command is the headless smoke test.
