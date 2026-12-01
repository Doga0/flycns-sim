# Independent I/O and six-leg motor interface — v0.10.1

This stage extends the existing registry and causal scheduler. It does not change
the graph, Brian2 LIF, dt, decoder, sensory tuning or body specification. Runtime,
RF pathway and sensory-subtype research remain separate. Six-leg **interface**
coverage is different from six-leg CNS activation, standing or walking.

## Measured coverage

The existing `configs/bridge/six_leg_tibia_v1.yaml` resolves **49 motor cells** to
**six of 42 compiled position actuators**. Every leg has one reviewed tibia-pitch
channel and six other actuators without a reviewed correspondence. The 766
unmapped cells are from all 815 catalogued motor neurons, not exclusively legs.

| Leg | Mapped cells | Mapped actuators / compiled actuators |
| --- | ---: | ---: |
| LF | 7 | 1 / 7 |
| LM | 7 | 1 / 7 |
| LH | 11 | 1 / 7 |
| RF | 7 | 1 / 7 |
| RM | 7 | 1 / 7 |
| RH | 10 | 1 / 7 |

The target names are read from the compiled model, for example
`fly/lf_trochanterfemur-lf_tibia-pitch-position`. The audit exports:

- `actuators.parquet`: every compiled actuator, joint, axis, neutral, enabled
  ranges, coverage, reviewed cell IDs, engineering bounds and direction.
- `motor_neurons.parquet`: all raw catalogue motor metadata and nullable mapping.
- `resolved_mapping.json` and `report.json`: exact annotations/mechanical
  assumptions, input hashes, body fingerprint, coverage and unmapped inventory.

No type-name substring matching creates new correspondences. Exact muscle targets
are unavailable in this release. Positive pitch as extensor output and position
target bounds remain inherited **engineering assumptions**, not calibrated muscle
moment arms or physiological polarity. Other joint families remain unmapped.

From the repo root, using a **new** output each time:

```powershell
uv run --frozen python -m malecns_sim.bridge.motor_coverage `
    --output outputs/motor_interface/my_coverage
```

If `bridge-six-leg-v1` is missing, build it once from the existing profile using
`bridge.build --policy configs/bridge/six_leg_tibia_v1.yaml --output
data/processed/malecns-v1.0/published-v1/bridge-six-leg-v1`. Existing directories
are refused. Do not replace an artifact or edit a profile used by saved results.

## Independent channels

`configs/closed_loop/six_leg_io_v1.yaml` uses `version: independent-io-v1` and two
arrays: `motor_channels` and `sensory_channels`. Each entry supplies an `id`, an
explicit `mapping` artifact path and an `evidence_level`. Six motor endpoints
select their names from the one reviewed six-leg artifact; only the existing LF
and RF sensory artifacts are enabled. No sensory mapping is invented for other legs.

Motor IDs must match resolved motor channel names. Sensory IDs can be independent;
matching IDs may combine both directions on the same joint. Each endpoint requires
at least one direction. Duplicate motor cells, drive joints/actuators, sensory
cells or source names are rejected. Shared sensory/motor observation of the same
joint is allowed, without duplicate actuator commands. Direction-specific clamps
address the corresponding endpoint IDs and reject unknown IDs.

The body samples the union of requested joints. Every sensory encoder sees the
same pre-step snapshot, events enter **one** full neural backend, and commands
apply together after the existing motor boundary. Motor-only configurations skip
input-group construction; sensory-only configurations produce no motor commands.
The default monitor covers mapped motor and sensory cells, while global spike
counts cover the full CNS. Unmapped motor cells are not silently assigned targets.

Legacy `closed-loop-multichannel-v1` and `...load-v2` profiles still require their
paired mappings. Their scientific parameters and causal order remain unchanged.

## Controlled replay: no CNS simulation

The versioned engineering protocol is `configs/bridge/six_leg_replay_v1.yaml`.
Test events are 100 Hz per selected mapped cell; the existing decoder and
controller perform normalization, filtering, bounds and slew checks. A clock
stub replaces neural execution; no LIF network or artificial drive into a real
CNS is involved. Files and figures say **CONTROLLED_MOTOR_REPLAY**.

```powershell
uv run --frozen python -m malecns_sim.bridge.controlled_replay `
    --suite --output outputs/motor_interface/my_controlled_suite
```

The twelve cases are neutral baseline; LF, LM, LH, RF, RM and RH individually;
bilateral front legs; all legs; alternating tripod; pulses; and balanced
flexor/extensor coactivation. Standard input windows are flexor 100–300 ms and
extensor 500–800 ms, followed by recovery. Tripods alternate LF/RM/LH and
RF/LM/RH, then reverse command direction. Decoder filter tails are preserved;
this is routing validation, not a gait controller. Balanced coactivation should
yield neutral targets because the population-normalized rates cancel.

Each case's `run/` contains normal body/command/telemetry tables,
`controlled_spikes.parquet`, `replay.npz`, provenance and an explicitly labeled
report. `neural_spikes.parquet` is empty and `total_cns_spikes` is zero.
`suite_report.json` checks prescribed events, source identity, route membership,
bounds/slew, both target directions, measured movement against matched neutral
physics, finite state, clocks and warnings. Unselected joints can still move
through mechanical coupling; their motor targets must remain neutral.

```powershell
uv run --frozen python -m malecns_sim.bridge.controlled_replay `
    --validate-dir outputs/motor_interface/my_controlled_suite `
    --output outputs/motor_interface/my_validation.json
```

## Recorded-state visualization

The existing viewer reads full saved poses and the six-channel telemetry, without
rerunning CNS or physics. Space pauses; clicking the plot seeks. Large motor
populations are displayed by their saved mapping channel, with body IDs retained
in the data. The camera centers on compiled body positions, not the first qpos
entries (which are anatomical DOFs in this fixed-root body).

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_viewer `
    outputs/motor_interface/my_controlled_suite/all_legs/run --speed 0.2
uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_viewer `
    outputs/motor_interface/my_controlled_suite/alternating_tripod/run `
    --gif outputs/motor_interface/my_tripod.gif --speed 0.2
```

GIFs show opposite camera views of the **same** recorded body/time so both sets
of three legs can be inspected. Geometry and physical state are not altered.
The activity source is printed on the frames. Docker uses OSMesa for headless
rendering; no GUI forwarding is required. Native interactive-window operation
requires a graphical desktop; its seek/render logic is also tested headlessly.

## Real CNS observation, separate from test replay

First reproduce the four-condition LF 1000 ms load protocol on the changed
registry. Use the matching platform's saved reference: the strict LF regression
compares sensory activity exactly and is not the cross-platform tolerance tool.
For example, run `multi_runner --config
configs/closed_loop/multichannel_lf_load_v2.yaml --mode <condition> --output
<new-root>/<condition>` for `feedback_off`, `sensory_clamp`, `motor_clamp` and
`feedback_on`, then:

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.regression `
    outputs/motor_interface/my_lf_regression `
    outputs/closed_loop/lf_tibia_load_v2_seed42_2026-11-26 `
    --report outputs/motor_interface/my_lf_gate.json
```

The corresponding Linux reference on this workspace is
`outputs/closed_loop/lf_tibia_load_v2_docker_seed42_2026-11-27`.
Do not run bilateral CNS experiments before this gate passes.

`motor_observation` enforces the gate before starting a real run. It uses one
166,700-cell / 25.6M-edge backend, all 49 mapped motor cells and the two existing
sensory profiles. It has no API to import a controlled motor test trace:

```powershell
uv run --frozen python -m malecns_sim.bridge.motor_observation `
    --case bilateral --regression outputs/motor_interface/my_lf_regression `
    --reference outputs/closed_loop/lf_tibia_load_v2_seed42_2026-11-26 `
    --output outputs/motor_interface/my_observations/bilateral
```

Repeat with `no_input`, `lf_input`, `rf_input` and `motor_clamp`. LF/RF input
conditions use the previously calibrated prescribed load on that side and clamp
the opposite sensory input. They are body-driven sensory experiments, not constant
100 Hz optogenetic drive. `no_input` has motor endpoints only, with no loads or
sensory endpoints. The clamp condition has both loads and sensory inputs but no
CNS-derived actuation. Seeds, LIF and encoder/decoder assumptions remain fixed.

```powershell
uv run --frozen python -m malecns_sim.bridge.motor_observation `
    --summarize outputs/motor_interface/my_observations `
    --output outputs/motor_interface/my_observation_report.json
```

Zero motor activation is a valid research outcome. A displacement relative to a
global clamp can include mechanical coupling; direct attribution to an individual
motor channel needs that channel's own clamp (D24). The old RF negative result
must remain visible, not be repaired by changing weights, populations or gains.

## Windows / Docker checks and results

Actual runs are recorded below. Timings in
these experiments are operational only: independent runs may execute concurrently;
they are not replacements for the v0.9.4 performance baseline.

- Coverage: native `coverage_windows_20261201` and Linux
  `coverage_docker_20261201`, under `outputs/motor_interface/`.
- Controlled suites: `suite_windows_20261201` and `suite_docker_20261201`:
  **12/12 cases passed on each platform**.
- `controlled_windows_docker_20261201.json`: exact test spikes and commands,
  continuous body traces within the existing `1e-9` tolerance; passed. Maximum
  numeric difference across compared traces: `2.8453e-11`.
- All-leg replay peak joint effects versus neutral physics were LF `0.298428`,
  LM `0.303043`, LH `0.306671`, RF `0.298376`, RM `0.303436`, RH `0.306615` rad.
- Native GIF exports from saved all-leg and tripod poses succeeded. The separate
  `all_legs_opposite.gif` displays both camera views; no CNS was rerun.
- The four-condition 1000 ms LF gate passed before bilateral observation:
  `lf_gate_docker_20261201.json`, physical effect `0.04249143999454241` rad.
  All six compared tables match each condition's preserved Linux reference.
- `legacy_bilateral_regression_20261201.json` passed against the saved v0.9.3
  Linux bilateral run, preserving event, motor-command and trajectory results.
- The new six-motor/two-sensory bilateral run completed on Windows and Linux;
  `real_bilateral_windows_docker_20261201.json` passed exact discrete-event and
  bounded continuous-trace comparisons. LF produced 3 mapped motor spikes and
  51 nonneutral commands; all other mapped motor groups produced zero spikes.
  This preserves the RF negative result rather than demonstrating six-leg CNS control.
- All five 1000 ms Docker observations completed under
  `observations_docker_20261201/`; authenticated summary:
  `real_cns_report_20261201.json`. Body-state values are finite, all warning lists
  are empty, and maximum clock drift is `9.4474e-11 ms`.

| Real-CNS condition | Injected sensory events | Full CNS spikes | LF mapped spikes | Other mapped motor spikes | Applied nonneutral commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| No input | 0 | 0 | 0 | 0 | 0 |
| LF input | 1207 | 1460 | 3 | 0 | 51 |
| RF input | 722 | 785 | 0 | 0 | 0 |
| Bilateral | 1948 | 2307 | 3 | 0 | 51 |
| Global motor clamp | 1982 | 2426 | 4 | 0 | 0 |

The bilateral/global-clamp joint differences were LF `0.0442003`, RF
`0.00192482`, LM `0.00292249`, RM `0.00111327`, LH `0.00282600`, RH `0.00776484`
rad. Only LF has nonneutral neural-derived targets in this comparison. The other
differences must not be reported as their own motor control. These observations
use six motor endpoints; they are not exact replications of every older two-motor
unilateral count. The separate legacy paired regression is the compatibility gate.

Final software checks (2026-12-01):

- Final native command `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
  -o log_cli=false`: **161 passed, 0 failed, 0 skipped**, 20 upstream warnings,
  396.82 s. Independent-I/O/viewer checks also passed separately (6 tests),
  including the shared-joint motor-neutral guard regression.
- `docker compose build` passed. In that rebuilt standard image, without extra
  source/test mounts: `docker compose run --rm sim pytest
  tests/bridge/test_independent_io.py tests/bridge/test_multichannel.py
  tests/bridge/test_multi_viewer.py -q -p no:cacheprovider`: **13 passed**, 18
  upstream warnings, 118.76 s. The toy motor-only test uses its own explicit
  external stimuli; real observation runs have no artificial motor trace.
- Changed Python files pass `ruff check` and `ruff format --check` (11 files).
  Global lint retains the pre-existing I001 in `cns/graph/query.py`. Global format
  retains four unrelated failures: `docs/io-catalogue.md`,
  `docs/neural-reference.md`, `bridge/sensory/validate.py`, `cns/graph/query.py`.
  These were not modified as part of this interface change.

Controlled movement does not prove that all six populations activate under the
current CNS model. This release does not enable all 42 actuator correspondences,
change the root to a free body, calibrate physical units, stand or walk.
