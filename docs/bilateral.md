# v0.9.3 bilateral tibia experiment

Status on 2026-11-29: engineering validation complete; RF functional motor target not met.
The existing v1 graph, LIF, sensory transfer function and motor decoder are
retained. The external load uses the existing `JointTorque` ramp/hold/release
implementation once per mapped joint. Duplicate loaded joints are rejected.

## Required first gate

`configs/closed_loop/multichannel_lf_load_v2.yaml` reproduces the 1000 ms,
seed-42, LF-only 20 engineering torque experiment through the new runner.
Run it in all four modes and compare against the saved v0.8.1 reference:

```powershell
foreach ($condition in @("feedback_off", "sensory_clamp", "motor_clamp", "feedback_on")) {
    uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_runner `
        --config configs/closed_loop/multichannel_lf_load_v2.yaml `
        --mode $condition --output outputs/closed_loop/my_lf_gate/$condition
}
uv run --frozen python -m malecns_sim.bridge.closed_loop.regression outputs/closed_loop/my_lf_gate outputs/closed_loop/lf_tibia_load_v2_seed42_2026-11-26 --report outputs/closed_loop/my_lf_gate_comparison.json
```

Discrete events and commands must match exactly; physical state tolerance is
`1e-9`. A 20 ms silent-motor run does not satisfy this physical gate.
The Windows four-condition regression passed on 2026-11-29: all six compared
tables matched; peak effect was 0.0424914399945413 rad. The saved gate report
is `outputs/closed_loop/multichannel_lf_physical_gate_2026-11-29.json`.
All four new Windows/Docker runs passed `multi_compare` with exact discrete
events/commands and continuous tolerance `1e-9`; the report is
`multichannel_lf_load_platform_compare_2026-11-29.json`. Applying the stricter
same-platform regression command to Linux versus the Windows reference failed
only on continuous sensory float equality. That strict failure is retained in
`multichannel_lf_docker_physical_gate_2026-11-29.json`; its events, spikes,
commands and physical effect matched. It was not relabelled as an exact pass.

## RF mapping evidence

The released I/O catalogue contains 13 rows with exact class
`mechanosensory_proprioceptive`, subclass `chordotonal organ`, side `R`, and
entryNerve `ProLN`. Their explicit body IDs are in
`configs/bridge/sensory_rf_tibia_v1.yaml`. This supports an RF chordotonal
population probe; it does not establish cell-specific angle tuning.

RF motor annotations identify five `Ti flexor MN` and two `Ti extensor MN`
cells with side R, subclass fl, exitNerve ProLN, somaNeuromere T1. They match
the existing six-leg profile and are isolated in `configs/bridge/rf_tibia_v1.yaml`.
The compiled RF actuator is a direct hinge position actuator, index 26,
joint index 99, axis `(0,1,0)`, neutral `1.3089969389957472` rad. Positive
pitch for extensor drive remains an engineering convention; anatomical
muscle moment arms have not been measured in this project.
A direct RF target step of +0.05 rad produced +0.02921 rad measured pitch
after 10 ms (`rf_actuator_direction_2026-11-29.json` under the closed-loop
outputs), confirming the compiled target direction independently.

New artifacts: `bridge-rf-v1` and `sensory-bridge-rf-v1` under the published
graph directory. Both builders validated exact annotations and provenance.
Create these artifacts once if they are missing:

```powershell
uv run --frozen python -m malecns_sim.bridge.build --policy configs/bridge/rf_tibia_v1.yaml --output data/processed/malecns-v1.0/published-v1/bridge-rf-v1
uv run --frozen python -m malecns_sim.bridge.sensory.build --policy configs/bridge/sensory_rf_tibia_v1.yaml --output data/processed/malecns-v1.0/published-v1/sensory-bridge-rf-v1
```

## Independent RF physics calibration

`outputs/closed_loop/rf_tibia_load_calibration_2026-11-29/` records signed
amplitudes -10, -15, -20, +10, +15, +20. Mean hold offsets were respectively
-0.16771, -0.24899, -0.33217, +0.15496, +0.23881, +0.32361 rad. No MuJoCo
warnings occurred and every run stayed within 0.40 rad. The selected +20
engineering input is based on this RF sweep, not on an assumed bilateral
physiological equality. MuJoCo force/length/mass unit calibration is pending.

## Experiment and replay

`bilateral_tibia_load_v2.yaml` declares two explicit active channels and two
loads. Only run it after the LF regression gate passes. Baseline removes both
loads; unilateral conditions retain one; bilateral retains both. Global and
per-channel sensory/motor clamps retain the same applied external loads.
Preserve every unsuccessful functional result.

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.bilateral `
    --config configs/closed_loop/bilateral_tibia_load_v2.yaml `
    --lf-regression outputs/closed_loop/my_lf_gate `
    --reference outputs/closed_loop/lf_tibia_load_v2_seed42_2026-11-26 `
    --output outputs/closed_loop/my_bilateral_matrix
```

The matrix has eleven 1000 ms trials and takes minutes per trial on CPU.
Use a fresh directory. `progress.json` records completed trials; a partial
matrix is not an acceptance result.

Set `record_replay: true` to save body snapshots every motor interval. The
viewer uses saved snapshots and prints rates, spike counts, targets and loads
on their recorded timeline:

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_viewer outputs/closed_loop/my_bilateral_matrix/bilateral/run --speed 0.1
uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_viewer outputs/closed_loop/my_bilateral_matrix/bilateral/run --plot outputs/closed_loop/my_bilateral_timeline.png
```

The plot exports recorded angle, sensory rate, motor spikes, target and load.
Interactive replay opens MuJoCo plus a synchronized telemetry figure. A red
cursor shows the recorded body time; click the figure to seek and pause,
and press Space in either window to pause/resume. The saved snapshots are
10 ms apart. This adds no CNS or physics simulation during viewing. The
planning image layout remains conceptual. Native GUI interaction has not
been manually verified; recorded-state rendering, telemetry drawing and a
seek/pause test against real MuJoCo state arrays passed headlessly. No walking
or physiological reflex is claimed.

## Measured results

The complete Linux matrix is
`outputs/closed_loop/bilateral_matrix_docker_seed42_2026-11-29/`; the native
Windows reproduction is `outputs/closed_loop/bilateral_windows_seed42_retry_2026-11-29/`.
All 11 declared trials completed, with no MuJoCo warnings and maximum clock
drift `9.45e-11` ms. The Windows/Docker bilateral comparison passed all input
identity, exact discrete trace and continuous state checks. Its report is
`outputs/closed_loop/bilateral_windows_docker_compare_2026-11-29.json`.

| Condition | LF sensory events | LF motor spikes | RF sensory events | RF motor spikes |
| --- | ---: | ---: | ---: | ---: |
| Baseline, no load | 0 | 0 | 0 | 0 |
| Unilateral LF | 1,207 | 3 | 0 | 0 |
| Unilateral RF | 3 | 0 | 722 | 0 |
| Bilateral | 1,216 | 3 | 732 | 0 |

In the bilateral trial 366 sensory windows contain injected events from both
sources. LF had 51 applied nonneutral commands. Relative to the **same channel's
motor clamp**, LF's peak physical effect was **0.0442003 rad**, while RF's was
**0 rad** with zero nonneutral commands. RF-only input did generate 788 total
CNS spikes, but none in the selected tibia motor cells. The RF functional
target therefore failed under this fixed encoder/LIF/mapping experiment.

Relative to global matched-load feedback-off, RF moved differently by
0.00192482 rad. This is a mechanical effect of LF actuation: RF had no motor
spikes or nonneutral targets, and RF motor clamp left the trajectory unchanged.
Do not report that difference as successful direct RF CNS motor control.
Both global clamps and LF sensory/motor clamps returned the body trajectories
to matched-load feedback-off exactly. RF sensory clamp left the mapped motor
spike train unchanged; no cross-channel motor coordination was demonstrated.

Recompute the functional interpretation without rerunning the CNS:

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.bilateral_report outputs/closed_loop/my_bilateral_matrix --output outputs/closed_loop/my_bilateral_functional_report.json
uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_compare outputs/closed_loop/my_windows_run/run outputs/closed_loop/my_docker_run/run --report outputs/closed_loop/my_platform_comparison.json
```

The measured functional report is
`outputs/closed_loop/bilateral_functional_report_2026-11-29.json`. The original
Windows run reached 1000 ms but lost its staged data on a publication access
error; D23 documents the durability fix and unchanged-seed repeat. The repeat
used the command runner's elevated-access mode. Runtime figures from these
runs are not a controlled profiling benchmark. v0.9.4 should separate model
construction, first advance, sustained integration and serialization costs.

## Verification

Windows full suite: **150 passed, 0 failed, 0 skipped**, 20 upstream Brian2
warnings in 312.86 s. Final Docker focused suite: **10 passed**, 18 upstream
warnings in 35.60 s. Commands:

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -o log_cli=false
docker compose build
docker compose run --rm sim pytest tests/bridge/test_multichannel.py tests/bridge/test_bilateral_mapping.py tests/bridge/test_load_regression.py tests/bridge/test_store_publication.py tests/bridge/test_multi_viewer.py -q -p no:cacheprovider -o log_cli=false
```

Changed files pass Ruff check/format checks. Repository-wide Ruff still
reports the pre-existing I001 in `cns/graph/query.py`; formatting still reports
the same four pre-existing files. No v1 graph, LIF, LF mapping, sensory transfer
function or motor decoder was changed. Work is finished on
`feat/v0.9.3-bilateral`.

Measured visual artifacts: `outputs/closed_loop/bilateral_seed42_timeline_2026-11-29.png`
and `bilateral_recorded_overview_360ms_2026-11-29.png` in that same directory.
Their source data, image hashes and camera parameters are recorded in
`outputs/closed_loop/bilateral_visuals_provenance_2026-11-30.json`.
