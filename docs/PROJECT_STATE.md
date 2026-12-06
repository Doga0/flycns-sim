# Project state

Last verified: **2026-12-05**, branch `feat/v0.11.1-neural-locomotion`,
working tree contains uncommitted v0.11.1 research code, profile, tests and
documentation. v0.10.4 was committed as `9429de5`; the older statement below
that it was uncommitted is historical. No data or existing output was overwritten.
The audit, experiment, analysis and documentation changes are finished and
tested; the broader v0.11.1 **scientific research gate remains open** because
the full Nature supplement, an unrelated matched DN control and an upstream
rate-model reproduction have not been completed. The functional rhythm target
was not met robustly under the current LIF protocol.

## Current stage: v0.11.1 neural-only locomotion research

The Pugliese et al. 2026 DOI and released code commit were checked by CLI.
The source mini-circuit and local `mancBodyid` fields identify exact MaleCNS
v1.0 DNg100/DNb08 and T1L E1/E2/I1 body IDs. The new research profile and
audit select 407 observation cells (381 leg motor, 18 core-type candidates,
eight descending), with 696 selected directed edges and 17,373 contacts.
Only the three T1L core cells have an exact MANC-to-MaleCNS crosswalk; the
other 15 are type-level candidates. Neither the graph nor v1 LIF/mapping
profiles changed. See [neural-locomotion-research.md](neural-locomotion-research.md).

Windows pilot: full 166,700-node, 25,582,938-edge LIF, DNg100-L seed 42,
300 ms duration / 50–250 ms stationary Poisson drive: 12 source spikes,
91,675 total CNS spikes, 259 observed leg motor spikes, 37 in the reviewed
49-cell tibia subset. The 300 ms rhythm diagnostic found **no qualified
population**. A 2 s no-input control produced zero spikes. The 2 s DNg100-L,
-R and bilateral runs produced respectively 1,539,573 / 157,559 / 1,556,835
CNS spikes and 2,671 / 1,493 / 2,745 leg-motor spikes. None passed the
across-population rhythm gate except one DNg100-L middle-leg right subgroup
candidate at 15.56 Hz (999-permutation p=0.003, BH q=0.048 over 16 tested
populations). The whole motor population and reviewed mapped cells do not
qualify. Identically timed
seed-43/44 DNg100-L runs had 2,709/2,572 leg-motor spikes and no candidate.
The single seed-42 subgroup hit did **not** replicate (1/3 seeds); there is
no seed-robust motor rhythm in this tested protocol.
DNb08- and DNg97-bilateral 2 s comparisons produced 1,016 and 2,564 observed
leg-motor spikes respectively, with no qualified rhythm population.
These are neural activity results, not a walking or CPG claim.

Focused test: `.venv/Scripts/python.exe -m pytest
tests/analysis/test_neural_locomotion.py -q`: **3 passed** on Windows and
`docker compose run --rm sim pytest tests/analysis/test_neural_locomotion.py -q`:
**3 passed** after the final image build. New analysis files pass Ruff check.
The 300 ms DNg100-L full-CNS Windows/Docker run matched exactly: 294 observed
spikes with identical times and IDs, population activity, count fields,
provenance and 29-population rhythm diagnostics. Windows full regression,
`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -o log_cli=false`:
**177 passed, 20 upstream Brian2 warnings** in 210.15 s. Repo-wide Ruff
still finds the pre-existing I001 in `cns/graph/query.py`; repo-wide format
flags four pre-existing files, while touched Python files pass both checks.
`git diff --check` passed. The full paper/supplement and large Zenodo data
were not independently reviewed. Next: reproduce the upstream rate model in
its own environment, review an unrelated descending control, and audit the
locomotion-body mapping before any hybrid experiment.

Last verified: **2026-12-05**, v0.10.4 physics-only FlyGym reference
locomotion on `feat/v0.10.4-reference-locomotion` (committed as `9429de5`).
No scientific v1 profile was edited.

## Prior stage: v0.10.4 reference locomotion

The locally installed FlyGym 2.1 `flygym_demo.complex_terrain` CPG and
preprogrammed step data run on a separately fingerprinted free-root locomotion
body (42 leg position plus six tarsal adhesion actuators). The old 42-actuator
body, MaleCNS/LIF and bridge profiles remain unchanged. A 2-second Windows
seed-42 CPG run advanced **28.177612 mm** in the initial anatomical forward
direction (12.55 rostrum–abdomen center-length proxies), while same-body static
control drifted **0.093603 mm**. All six feet had repeated measured stance/
swing transitions, no non-foot ground contact, minimum root height 0.781716 mm
and no MuJoCo warnings. Adhesion-off control still advanced 22.219565 mm;
adhesion changed the measured outcome but was not necessary for motion in this
pilot. Five/ten-second runs advanced 71.560935/143.423012 mm with no warnings.
These are **external-controller physical walking** results, not CNS gait.

Acceptance comparison and a 24-frame tracking-camera saved-state GIF plus
measured ground-contact diagram are in `outputs/locomotion/` (ignored).
The 2-second comparison command passed. Docker image build, 2-second CPG and
static controls, three focused tests and OSMesa saved-state replay passed. All
48 control traces and sampled ground-contact flags match Windows exactly;
maximum saved-state numeric difference is `1.12e-6` and telemetry difference
`2.24e-7`. See
[reference-locomotion.md](reference-locomotion.md) for commands, assumptions and
limits. Windows full regression command,
`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -o log_cli=false`,
passed **174/174** with 20 upstream warnings in 205.55 s. Touched Python
files pass Ruff check and format.
Global Ruff check retains the pre-existing I001 in `cns/graph/query.py`;
global format check flags four pre-existing unrelated files. `git diff --check`
passed.
Historical v0.10.2 COM columns remain invalid.

Next: v0.11 descending pathway and hybrid-control research. Standing unloading
and perturbation recovery remain optional; SI mass conversion is unresolved.

Last verified: **2026-12-04**, v0.10.3 reference standing on
`feat/v0.10.3-standing`. The previous v0.10.2 section is retained below.

## Prior stage: v0.10.3 standing and model-unit weight support

FlyGym's existing free-root neutral keyframe is now an explicit, 42-target
versioned reference pose. No new controller or body builder was required.
Windows physics-only experiments: passive 500 ms **failed** the frozen
standing gate; neutral 1000 ms and reference 2000/5000 ms **passed**.
The 5000 ms final-window mean support ratio is `1.001223`, minimum foot
count 5, minimum COM margin `1.092632 mm`, root-height span `4.28e-5 mm`,
and non-foot ground contacts 0. The model weight is `10.0484811` in model
force units. A ten-frame recorded-state GIF is saved under
`outputs/standing/v0103_reference_5s_replay_20261204/`.

Important correction: historical v0.10.2 COM columns are invalid because
they indexed an unknown `fly` body name. The root trajectories and contacts
are unaffected. The new reader uses `model.jnt_bodyid[0]`; do not analyze
the old COM values. See [standing-posture.md](standing-posture.md).

Focused tests: `pytest tests/test_standing.py tests/test_free_body.py
tests/test_simulation.py -q -p no:cacheprovider -o log_cli=false` **14/14 on
Windows and Docker**; Docker image built. The 501-row, 5-second standing
timeline matched across platforms with maximum finite difference `4.35e-12`
and identical missing-value masks. Windows full suite,
`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -o log_cli=false`:
**171 passed**, 20 upstream warnings, 397.76 s. The final 1000 ms neutral
and reference state tables match exactly (101 rows). This work was committed
as `f90b221`; existing scientific profiles and ignored data/output artifacts
were preserved. Unloading and perturbation recovery remain optional v0.10.3 work.
After the full suite, a focused COM-regression assertion was added and passed
separately (`tests/test_free_body.py::test_passive_drop_records_gravity_contacts_and_replays`,
**1 passed**). The touched Python files pass Ruff; global lint still reports
the pre-existing import-order finding in `cns/graph/query.py`.

Previous milestone verified: **2026-12-02**, v0.10.2 Windows physics validation on
`feat/v0.10.2-free-body`. The earlier v0.10.1 results remain
historical and its scientific/mapping profiles are unchanged.

## Current stage: v0.10.2 free-body physics validation

The existing FlyGym body was **already free**, contrary to the proposed
fixed-root premise: first joint `fly` is `mjJNT_FREE`, with gravity
`[0, 0, -9810]` mm/s² and a compiled `ground_plane`. The model SHA-256
`d59b29c7…cbe4d09f3` matches saved v0.10.1 six-leg artifacts. The shared
builder was not changed. A new physics-only validation profile audits units,
ground contacts, initial clearance, passive drop, 42 individual actuators,
six simultaneous tibia targets and recorded-state replay. No CNS runs or
new neural/body mappings are part of this stage.

**Windows results, 2026-12-02:** passive, actuation-disabled root drop was
1.455417 mm over 100 ms; each of six legs had a recorded ground contact.
Neutral initial distal-foot clearance had a conservative 0.576947 mm lower
bound. All 42 individual actuator probes differed from matched neutral
physics by 0.000657–0.004416 rad; six simultaneous tibia targets also had
measurable effects. No warning or nonfinite state occurred. Saved-state GIF
rendered from the final multi-actuator run. These are controlled physical
tests, not CNS-driven walking or stable standing. FlyGym source establishes
mm and seconds; SI mass/force/torque conversion remains unresolved.

**Verification:** Windows full suite, `.venv/Scripts/python.exe -m pytest -q
-p no:cacheprovider -o log_cli=false`: **167 passed**, 20 upstream warnings,
422.97 s, before the final read-only platform-comparison test was added.
The subsequent comparison and safety tests passed in the final physical +
prior simulation focused suite: **12/12 Windows and 12/12 Docker**. The final
Docker image built successfully.
Four Docker physics runs matched Windows: exact row counts/discrete metadata,
42/42 and 6/6 actuator coverage, and maximum continuous difference
`4.82956e-11` across saved poses and all telemetry. Docker and Windows
compiled binary hashes differ by platform; actuator/joint correspondence and
profile hash match. Comparison artifact:
`outputs/free_body/v0102_platform_compare_final_20261202.json`.
All six touched Python files pass Ruff lint and format. Repository-wide Ruff
still finds the pre-existing import-order issue in `cns/graph/query.py` and
four pre-existing format findings; none is in v0.10.2 code.
Outputs are under `outputs/free_body/v0102_windows_*_20261202/` and
`outputs/free_body/v0102_docker_*_20261202/`;
they are ignored by Git and must be preserved. See
[free-body-physics.md](free-body-physics.md) for exact commands and limits.

Next: v0.10.3 posture/weight support. This change contains no MCP settings
or data/output artifacts.

Previous milestone verified: **2026-12-01**, after v0.10.1 independent-I/O verification. Earlier
v0.7.x evidence below is retained as historical context; verify git and artifacts before
relying on it.

Legend: **[verified]** checked during this audit; **[recorded]** stated in repo docs or
saved artifacts but not re-run; **[inferred]** reasoned from evidence; **[unknown]**.

## Current stage: v0.10.1 independent I/O and six-leg motor interface complete

Completed work on `feat/v0.10.1-independent-io`: optional sensory/motor endpoints
in the existing registry, an independent configuration schema, compiled-actuator
coverage audit, separately labeled controlled replay and real-CNS observation
tools, plus recorded-state GIF/telemetry support. Existing graph, LIF, encoder,
decoder and reviewed v1 mappings remain unchanged.

Verified: audit resolves **49 motor cells to 6/42 actuators**, one tibia pitch
per leg; 36 actuators and 766 motor cells remain unmapped. All **12 controlled
protocols passed on both Windows and Docker**, including individual legs,
bilateral/all-leg, tripod, pulses and balanced coactivation. Test spikes/commands
match exactly across platforms; maximum continuous difference is `2.8453e-11`.
All-leg physical effects are `0.298–0.307 rad` versus matched neutral physics.
These runs simulate **no CNS** and are not walking results. Opposite-view saved-state
GIFs are available under `outputs/motor_interface/suite_windows_20261201/`.

The four-condition 1000 ms LF regression passed **before** bilateral runs:
`lf_gate_docker_20261201.json` preserves the `0.04249143999454241 rad` effect.
The old paired LF/RF bilateral run also passes its preserved Linux reference.
The new six-motor/two-sensory bilateral observation passes Windows/Docker
comparison: LF has 3 motor spikes / 51 nonneutral commands; the other five groups
have zero mapped spikes. All five 1000 ms Linux cases completed: no-input has
zero CNS spikes/nonneutral targets; RF-only has 785 CNS spikes but zero mapped
motor spikes; global motor clamp has 4 LF motor spikes but no applied commands.
No warnings or nonfinite body states occurred; maximum drift is `9.4474e-11 ms`.
The authenticated summary is `outputs/motor_interface/real_cns_report_20261201.json`.
See [six-leg-interface.md](six-leg-interface.md) for commands and artifact locations.

**Final checks, 2026-12-01:** `.venv/Scripts/python.exe -m pytest -q -p
no:cacheprovider -o log_cli=false`: **161 passed, 0 failed, 0 skipped**, 20 upstream
warnings, 396.82 s. `docker compose build` passed; the rebuilt standard image's
independent-I/O/multichannel/viewer tests passed **13 tests**, 18 upstream warnings,
118.76 s, without extra mounts. The final shared-joint neutral guard also passed
the separate native six-test I/O/viewer check. All 11 touched Python files pass
Ruff lint/format; global pre-existing lint/format debt is listed in the guide.

Work is finished on `feat/v0.10.1-independent-io` (base `03ca620`). New outputs are
under `outputs/motor_interface/`; existing artifacts were preserved. Next main
stage is **v0.10.2 free-body, ground-contact and physical-units validation**.
Standing and walking have not been demonstrated; only six tibia actuators are mapped.

One new test initially failed with `Compiled body or resolved mapping differs from
provenance`: its controller had already installed bounds on a reused model before
the next artifact resolution. The test now uses a fresh compiled model; the strict
validator was preserved. No scientific profile was adjusted.

## v0.9.4 selected runtime baseline complete

Completed work on `feat/v0.9.4-runtime-profiling`: optional observational phases
in the multi-channel runner, accumulated Brian2 timings, sampled Python call
profiling, sampled RSS, final-state diagnostics, a versioned benchmark protocol
and read-only summary/comparison commands. `psutil` is now a direct dependency
at the already locked version. Scientific profiles and the neural backend are
unchanged. See [runtime-profiling.md](runtime-profiling.md).
The implementation and selected baseline are finished. Native Windows
and Docker measurements produced **17 primary trials** across no-input, LF and
bilateral workloads. One overlapping 500 ms timing is retained but excluded from
the primary summary; the separately measured confirmation was slower. Early pilots
are preserved. The versioned protocol permits 5000 ms, but that duration and a
controlled cold-OS-cache experiment were not run. Fresh-process/OS-cache-uncontrolled
and same-process repeats are labeled separately.

**Measured:** native 100 ms no-input execution took 65.145 s in 1 ms calls versus
12.280 s in a bulk diagnostic at unchanged neural dt. The physical LF/bilateral
1000 ms workloads took 263.974 / 231.982 s execution in Docker. Neural advance
dominates; encoding, decoding, physics and scheduler residual are small. Detailed
phase/runner evidence and optimization proposals are in the feature guide.
No neural engine, graph, v1 scientific profile or timestep was changed.

**Integrity:** all eleven comparison groups passed. Detail-on/off and repeat
states/spikes match exactly; native/Linux no-input numeric state differences are
zero. Bilateral's eight scientific tables exactly match the preserved Linux run;
LF and bilateral also pass the preserved Windows comparison. RF still has zero
mapped motor spikes/nonneutral commands. Both physical runs completed without
MuJoCo warnings, with maximum clock drift `9.4474e-11 ms`.
Evidence: `outputs/runtime/baseline_summary_20261130.json`,
`baseline_parity_20261130.json`, and the hash-authenticated source archive
`baseline_sources_20261130.zip` (all under `outputs/runtime/`).

**Final checks, 2026-11-30:** `.venv/Scripts/python.exe -m pytest -q -p
no:cacheprovider -o log_cli=false`: **155 passed, 0 failed, 0 skipped**, 20
upstream warnings, 238.30 s. Focused Docker profiling/active-routing tests:
**5 passed**, 18 upstream warnings, 23.65 s with mounted source/tests, and
**5 passed**, 18 warnings, 16.12 s in the final rebuilt standard image without
extra mounts. `docker compose build` and `uv sync --locked --offline` passed;
only the editable project was reinstalled, with no dependency-version changes.
Commands are in the feature guide. Touched Python files pass Ruff. Global Ruff still
has the pre-existing I001 in `cns/graph/query.py`; global format check still flags
the same four unrelated files, listed in the feature guide.

At that milestone, the next main task was **v0.10.1 independent sensory/motor
channels and six-leg motor interface**, reported above, with controlled replay
separate from real CNS activation.
RF pathway and sensory-subtype research remain independent. The owner requested
a commit and PR for this completed v0.9.4 work.

## v0.9.3 engineering validation complete; RF motor target not met

**v0.9.3 work (finished on `feat/v0.9.3-bilateral`):** reused `JointTorque`
for multi-joint loads, added LF physical regression comparison, RF explicit
profiles (7 motor / 13 sensory cells), an independent signed RF physics load
sweep, a gated bilateral experiment matrix, and recorded-state offline replay.
The LF-only four-condition 1000 ms regression completed under
`outputs/closed_loop/multichannel_lf_load_regression_2026-11-29/`.
All six compared tables in all four conditions match the old reference;
peak physical effect is 0.0424914399945413 rad. The gate report is
`outputs/closed_loop/multichannel_lf_physical_gate_2026-11-29.json`.
The first bilateral Windows seed-42 run reached 1000 ms but failed its final
directory rename with WinError 5; old staging cleanup removed that run's data.
No physical result is claimed from it. A tested writer fix now retries
publication and retains completed staging on persistent failure (D23).
The unchanged-seed repeat completed successfully under
`outputs/closed_loop/bilateral_windows_seed42_retry_2026-11-29/`.
The Docker matrix is under
`outputs/closed_loop/bilateral_matrix_docker_seed42_2026-11-29/`.
All 11 declared Linux trials completed with zero MuJoCo warnings and maximum
clock drift 9.45e-11 ms. The bilateral trial injected events from both sources
in 366 windows: LF had 1216 sensory events, 3 mapped motor spikes and 51
applied nonneutral commands; RF had 732 sensory events, zero mapped motor
spikes and zero nonneutral commands. LF's effect against its own motor clamp
was 0.0442003 rad; RF's was zero. RF's 0.00192482 rad difference against global
feedback-off is mechanical coupling from LF actuation, not direct RF motor
control. Both global clamps and LF sensory/motor clamps restore matched-load
feedback-off trajectories exactly. RF sensory clamp preserves the mapped motor
spike train. Cross-channel motor coordination was not demonstrated.
The Windows/Docker bilateral comparison passed exact discrete traces and
continuous state tolerances. Reports:
`outputs/closed_loop/bilateral_functional_report_2026-11-29.json` and
`outputs/closed_loop/bilateral_windows_docker_compare_2026-11-29.json`.
RF calibration is in `outputs/closed_loop/rf_tibia_load_calibration_2026-11-29/`.
See [bilateral.md](bilateral.md). The engineering milestone is complete;
the direct RF CNS motor response remains an unsuccessful functional target.
The final v0.9.3 full Windows suite returned **150 passed, 0 failed, 0 skipped,
20 third-party warnings** in 312.86 s (`python -m pytest -q -p
no:cacheprovider -o log_cli=false`), including the publication durability fix.
The final focused Docker tests returned **10 passed**, 18 warnings in 35.60 s
(multi-channel, RF mapping, regression gate, publication durability and
replay seek tests; exact command in [bilateral.md](bilateral.md)). The RF mapping and regression negative
tests also passed. The changes are on `feat/v0.9.3-bilateral` for review.
The offline viewer has synchronized body/telemetry playback and seek/pause;
saved-state rendering and its headless interaction test passed. Native GUI
interaction was not manually verified. The then-next step was v0.9.4 runtime profiling;
retain the RF negative result and frozen scientific profiles.

## Previous stage: v0.9.1–v0.9.2 architecture

The owner moved multi-channel engineering ahead of subtype sensory modelling.
v0.8.3 remains a separate evidence-gathering branch. The v0.9 work is on
`feat/v0.9-multichannel`: a sorted channel registry, multi-joint
body-state adapter, shared-CNS runner, per-channel recording and clamps, a
versioned LF-only example, and synthetic cross-channel tests. The existing
v0.8.1 20 N·m runner and every v1 biological/bridge profile remain unchanged.

**Verified so far:** synthetic two-channel CNS cross-routing and clamp tests
pass; a 20 ms full-CNS single-LF run through the new runner matched the old
runner exactly for body states, sensory activity/events, recorded neural spikes,
motor activity and commands. New output directories are
`outputs/closed_loop/multichannel_lf_regression_2026-11-28/` and
`outputs/closed_loop/lf_tibia_legacy_regression_2026-11-28/` (ignored,
preserved). The first 20 ms multi-run measured 21.85 s wall time, real-time
factor 0.000915 and sampled peak process RSS 1.75 GB on this Windows host.
These are engineering measurements. RF is disabled because no reviewed RF
mapping exists. See [multichannel.md](multichannel.md).

The final Windows and Docker LF outputs are
`outputs/closed_loop/multichannel_lf_final_2026-11-28/` and
`outputs/closed_loop/multichannel_lf_docker_2026-11-28/`. Their discrete
sensory events, monitored spikes and commands match exactly; maximum
continuous body-state difference is `4.09e-14`. The final warmed Windows
run took 7.43 s and Docker 5.16 s for 20 ms simulated; these measurements
are host-specific and do not imply real-time operation.

**Verification (2026-11-28, Windows):**
`.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -o log_cli=false`
returned **145 passed, 0 failed, 0 skipped, 20 third-party warnings** in
100.17 s after the final tests were added. The focused
`tests/bridge/test_multichannel.py` run returned **5 passed** and 18
third-party warnings.
The earlier focused multi/closed-loop run returned **17 passed**. Targeted
Ruff check and format check passed. `docker compose build` passed; Docker
`pytest tests/bridge/test_multichannel.py -q -p no:cacheprovider -o
log_cli=false`: **5 passed**, 18 third-party warnings. Repository-wide
`ruff check .` still fails on the pre-existing I001 in `cns/graph/query.py`;
`ruff format --check .` still lists four unrelated pre-existing files.
v0.9.3 requires reviewed RF mapping before a bilateral real-CNS run.

## Previous stage: v0.8.2 sensory characterization complete; v0.8.3 research branch

The v0.8.1 work is committed in `798e55e` on
`codex/v0.8.1-physical-feedback` and was merged in PR #1. The v0.8.2
analysis, test and documentation were merged in PR #2 from
`feat/v0.8.2-sensory-characterization`;
the ignored output `outputs/analysis/sensory_characterization_v3_2026-11-28/`
is a new immutable research artifact. No v1 graph, LIF, bridge, encoder,
decoder, scheduler or 20 N·m benchmark file was changed.

The read-only audit catalogues all 23 reviewed LF chordotonal cells: 11 types,
12 explicit `mancBodyid` annotations, 11 direct mapped-motor pairs and 1,052
enumerated two-hop mapped-motor paths in the saved pathway audit. SNpp39/50/51
have sourced hook/claw **type-level** labels, covering 7 cells. No individual
LF cell has a verified morphology match or measured tuning here; all 23 remain
ineligible for a new encoder assignment. Existing SNpp51 subset sweeps yielded
12 and 36 mapped-motor spikes at 200 and 1000 Hz; these are artificial-input
LIF results, not physiology. See [sensory-characterization.md](sensory-characterization.md),
[sensory-literature-review.md](sensory-literature-review.md), and
[sensory-subtype-mapping.md](sensory-subtype-mapping.md).

Next: review the 12 MANC-linked cell skeletons and downstream partners; seek
individual LF physiology before assigning subtype transfer functions. v0.8.3
encoder implementation is deferred on the available evidence.

**Verification (2026-11-28):** the audit CLI completed and wrote the artifact
above. `.venv\Scripts\python.exe -m pytest tests/analysis/test_sensory_annotation_audit.py
-q -p no:cacheprovider`: **1 passed**. `.venv\Scripts\python.exe -m pytest -q
-p no:cacheprovider -o log_cli=false`: **140 passed, 0 failed, 0 skipped,
20 third-party warnings** in 212.52 s. Targeted Ruff check and format check
pass. Repository-wide Ruff still reports the pre-existing I001 in
`cns/graph/query.py`; the repository-wide format check reports four unrelated
pre-existing files. Docker was not run for v0.8.2; v0.8.1 Docker results remain
recorded below.

## Previous stage: v0.8.1 physical feedback validation complete

The owner set the v0.8.1 scope on 2026-11-26: retain all v1 graph, LIF and bridge
profiles; add a time-only step/ramp external joint torque, a fourth `motor_clamp`
condition, physics calibration, four-condition full-CNS validation and seed 42–46
replication. v0.8.2 is sensory subtype characterization, with no new tuning until
anatomy and literature support it. See [ROADMAP.md](ROADMAP.md) and
[closed-loop.md](closed-loop.md#v081-external-load-physical-feedback-probe).

The previously uncommitted v0.7.x analysis package, tests and AGENTS update were
committed in `f0ed454`; its reports were committed in `56be07e`. The current v0.8.1
changes are on `codex/v0.8.1-physical-feedback` for review. No v1 profile or prior
output was overwritten; the measured output directories remain git-ignored.

**Verified v0.8.1 work so far:** named-joint step and ramp-hold-release external
torque; `motor_clamp` decodes without applying; load traces and hashes; seed override;
four-condition validator and physical effect metrics. Physics-only load sweep
(`outputs/closed_loop/load_sweep_trace_2026-11-27`) gave mean hold offsets 0.1547,
0.2385, 0.3236 rad at 10, 15, 20 N·m, with no warnings. 25 N·m was rejected by
the 0.40 rad engineering guard. The v2 profile uses 20 N·m, an engineering load,
not a physiological force. A diagnostic `motor_clamp` seed-42 run produced 1,228
sensory events, 5 mapped motor spikes (body IDs 807165 and 809912) and 68 decoded
nonneutral commands. Its first artifact failed schema validation because
`external_torque_nm` was placed in the motor command schema; that invalid diagnostic run remains
under `outputs/closed_loop/lf_tibia_load_v2_motor_clamp_seed42_recheck_2026-11-26/`
for diagnosis. This is not a validated acceptance artifact. The corrected four-condition
seed-42 run is under `outputs/closed_loop/lf_tibia_load_v2_seed42_2026-11-26/`.
`closed_loop.validate --require-effect` **passes**: maximum physical trajectory
difference 0.04249 rad (RMS 0.00821), first sensory event 118 ms, first mapped
motor spike 325.7 ms, first applied nonneutral command 330 ms, first body effect
331 ms. Both clamps exactly match baseline physics. Subsequent sensory rate
differs by up to 12.14 Hz. This is one-seed engineering validation, not a
biological reflex claim. All declared seeds 42–46 passed the four-condition
engineering gate (`outputs/closed_loop/lf_tibia_load_v2_seed_report_2026-11-27/`),
with peak physical effects 0.03462–0.04830 rad. The provisional 0.01 rad target
was met in each seed. The Docker seed-42 four-condition run is complete and
`closed_loop.validate <Windows seed42> --compare <Docker seed42>` returned
`reproduction_passed: true` (exact discrete events/commands, `1e-9` body tolerance).

**Checks (2026-11-27):** Windows `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -o log_cli=false`:
**139 passed, 0 failed, 0 skipped,
20 third-party warnings** in 268.87 s. Docker focused closed-loop suite:
14 passed, 18 warnings. Docker `docker compose run --rm sim pytest -q -p no:cacheprovider`:
**139 passed, 0 failed, 0 skipped, 20 third-party
warnings** in 241.65 s. Focused Ruff check and
format check pass. Repository-wide Ruff still has the pre-existing I001 in
`cns/graph/query.py`; repository-wide format check reports four unrelated
pre-existing files after formatting the new seed-report test. The old v0.7
`lf_tibia_seed42` artifact validates with `acceptance_passed: false` under the
new validator. Next: v0.8.2 sensory interface characterization, beginning with
the 23 mapped cells' annotation and literature evidence; no tuning or new
biological subtype mapping is claimed by v0.8.1.

## Historical v0.7 state

At the 2026-10-11 snapshot, v0.7 (closed loop) was committed on `main` after
`4a49f3c`; **its scientific acceptance gate failed.** The package version in the
working tree is `0.7.0.dev0`.

**Owner decision (Berke, 2026-10-11):** v0.7 is closed as a *successful infrastructure
release with a failed biological/functional acceptance*. It stays `0.7.0.dev0` and must
**not** be tagged `0.7.0`. Do not keep debugging v0.7 to force motor spikes, and do not add
new simulator features in v0.7.x. The then-current phase was **v0.7.x pathway
investigation** (ROADMAP §2): pathway audit, a MuJoCo-free sensory rate sweep,
and a latency/connectivity report. It informed the later v0.8 scope (DECISIONS.md D17).

v0.7 boundary as stated by the owner: done are the persistent LIF, incremental spikes,
causal scheduler, body→CNS, the CNS→body mechanism, clock sync, safety guards, provenance,
Docker reproducibility, v0.5/v0.6 regressions, the synthetic closed loop and the real
MaleCNS experiment. Not done: real MaleCNS physical feedback.

## Implemented and verified

| Capability | Status | Evidence |
| --- | --- | --- |
| Raw MaleCNS download/inspect (v0.1) | done | tests `test_cns.py` pass with local data [verified] |
| Standalone NeuroMechFly body, headless + viewer (v0.1) | done | `test_simulation.py` pass [verified]; viewer launch needs a display, see Unknowns |
| Graph build, policies, validation, queries (v0.2) | done | `test_graph.py` incl. `test_real_graph_acceptance` pass [verified]; 166,700 nodes, 25,582,938 edges, 124,177,617 contacts in `published-v1/manifest.json` [verified] |
| Brian2 LIF engine, signs, stimuli, results (v0.3) | done | `tests/neural/*` pass [verified]; full-CNS numbers in `docs/neural-reference.md` §9 [recorded] |
| I/O catalogue + anatomy-aware experiments (v0.4) | done | `tests/io/*` pass [verified]; role counts in `io-v1/role_counts.json` [verified] |
| One-way motor bridge + replay + viewer (v0.5) | done | `tests/bridge/test_motor_bridge.py`, `test_viewer.py` pass [verified]; LF profile maps 7 cells, six-leg profile 49 [verified from manifests] |
| One-way sensory bridge + replay (v0.6) | done | `tests/bridge/sensory/test_encoder.py` pass [verified]; 23 mapped cells [verified from manifest] |
| Incremental neural API (v0.7) | done | `tests/neural/test_incremental.py` 3 tests pass [verified] |
| Closed-loop scheduler, runner, recorder, validator (v0.7) | software done | `tests/bridge/test_closed_loop.py` pass, including a synthetic 3-neuron graph where feedback changes the trajectory [verified] |
| Windows ↔ Docker reproduction of the v0.7 run | passes on saved artifacts | `closed_loop.validate outputs/closed_loop/lf_tibia_seed42 --compare outputs/closed_loop/lf_tibia_docker_seed42` → `reproduction_passed: true` [verified, 2026-10-11] |

## Historical v0.7 acceptance failure

**v0.7 real-data physical-feedback acceptance: FAILING.**
The run (full MaleCNS, LF tibia +0.20 rad perturb-and-release, 200 ms, seed 42) gives
[recorded in `outputs/closed_loop/lf_tibia_seed42/`, `docs/closed-loop.md`]:
8 sensory events injected, 9 total CNS spikes, **0 spikes in the 7 mapped LF tibia motor
neurons**, 0 non-neutral motor commands, and identical trajectories across feedback_on,
feedback_off and sensory_clamp. `comparison.json`: `acceptance_passed: false`.
`validate --require-effect` exits 1 by design.

Re-run on the current working-tree code (2026-10-11): identical result (see "Recheck" below).

Observations from the saved timeline [verified from `timeline.parquet`]: the joint starts
0.20 rad from neutral and the position actuator pulls it back quickly (q falls from 1.509 to
1.369 rad in 10 ms; per-cell sensory rate drops from 57 Hz to 17 Hz), so sensory drive lasts
only a few milliseconds. Every injected event produces about one spike in the target sensory cell and
almost nothing downstream.

[inferred] Likely contributors, none tested: (a) brief stimulus because `kp=50` actuators
restore the joint quickly; (b) sparse input (8 events over 7 cells) versus the 7 mV
threshold gap, given direct sensory→motor contact sums of at most 39 contacts
(×0.275 mV ≈ 10.7 mV if *all* 23 sources fired together, and `g` decays with τ 5 ms);
(c) indirect paths muted by the unknown-NT zero policy or by inhibition. The closed-loop guide
already notes that all 23 sensory cells are cholinergic and that 11 direct sensory→mapped-motor
pairs exist.

## Known bugs, limitations and risks

- **Recorded Windows v0.7 result predates the final code.** `outputs/closed_loop/lf_tibia_seed42/`
  was written at 21:02 on 2026-09-22; `brian2_lif.py`, `runner.py`, `recorder.py` and
  `validate.py` were modified afterwards (21:05–21:20) [verified from file mtimes]. The
  2026-10-11 recheck below reproduced it exactly with the current code, so this is resolved.
- Scheduler treats any `RuntimeError` as `ABORTED_SAFETY_LIMIT` (DECISIONS.md D15).
- The legacy `runner.py:prepare` still rejects multi-channel profiles; use
  `multi_runner` for shared-CNS channels. LF direct motor feedback is verified;
  RF sensory injection works but direct RF motor activation failed in v0.9.3.
- The closed-loop runner requires the full graph (identity node mapping); subgraphs are
  rejected.
- No contact/load sensing; no muscle model; decoder and encoder are engineering hypotheses
  (DECISIONS.md D7, D8).
- `published-v1` has a +9 node discrepancy versus the publication (D2).
- `MUJOCO_LOG.TXT` (git-ignored, 2026-09-13) records one historical "Nan, Inf or huge value
  in QACC" warning at t = 65.3 s; its source run is unknown.
- Lint: 1 ruff I001 error and 5 files not ruff-formatted (ROADMAP 3.2) [verified].

## Test and build status (2026-10-11, Windows, local data present)

| Command | Result |
| --- | --- |
| `uv run --frozen pytest -q -rA -p no:cacheprovider` | **116 passed, 0 failed, 0 skipped, 20 warnings** in 246 s [verified]. Warnings: Brian2 `PyparsingDeprecationWarning` only. Slowest: synthetic closed-loop test 92 s, real graph acceptance 33 s |
| `uv run --frozen ruff check .` | 1 error (I001, `cns/graph/query.py`) [verified] |
| `uv run --frozen ruff format --check .` | 5 files would be reformatted [verified] |
| Docker build / Docker tests | not run in this audit; Docker outputs from 2026-09-22 exist [recorded] |
| `uv sync --locked` | not run (the environment already existed; `--frozen` was used to avoid touching the modified `uv.lock`) |

## Recheck of the v0.7 experiment on current code

Command: `uv run --frozen python -m malecns_sim.bridge.closed_loop.runner --output outputs/closed_loop/lf_tibia_seed42_recheck_2026-10-11`

Result [verified, 2026-10-11, 8 min 16 s wall time on Windows]: all three conditions
`COMPLETED`. feedback_off: 0 events, 0 spikes. sensory_clamp: 8 generated, 0 injected,
0 spikes. feedback_on: 8 injected, 9 total CNS spikes (8 recorded), 7 active sensory cells,
**0 mapped motor spikes, 0 non-neutral commands**. `acceptance_passed: false`.
`closed_loop.validate <recheck> --compare outputs/closed_loop/lf_tibia_seed42` gives
`reproduction_passed: true` (exact events/commands, 1e-9 body tolerance). So the current
working-tree code reproduces the recorded 2026-09-22 result.

## Historical Git state (2026-10-12 snapshot; superseded by current stage above)

- Branch `main`, in sync with `origin/main` (`https://github.com/Doga0/flycns-sim`).
  HEAD `4a49f3c` "project docs for agents".
- The owner committed the v0.7 work directly to `main` and pushed it on 2026-10-11
  (`73f9f8c`..`4230a40`: closed-loop package, config, guide, incremental neural API,
  tests, version `0.7.0.dev0`), plus the bootstrap docs in `4a49f3c`. No tag.
- All earlier `feat/*` branches and `init` are merged. No stashes.
- **Uncommitted (v0.7.x pathway audit, preserve):**
  - Modified: `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`,
    `docs/PROJECT_STATE.md`, `docs/ROADMAP.md`.
  - Untracked: `src/malecns_sim/analysis/` (pathway audit, activation sweep, pathway
    report), `tests/analysis/`, `docs/pathway-audit.md`, `docs/lf-tibia-pathway-report.md`.
- Git-ignored outputs from this work: `outputs/closed_loop/lf_tibia_seed42_recheck_2026-10-11/`,
  `outputs/analysis/lf_tibia_pathway/`, `outputs/analysis/lf_tibia_activation_sweep/`,
  `outputs/analysis/lf_tibia_pathway_report/`, `outputs/analysis/lf_tibia_sweep_robustness/`,
  `outputs/analysis/lf_tibia_subset_sweep/` (2026-11-09).
- 2026-11-09: `tests/analysis` 18 passed (`uv run --frozen pytest tests/analysis -q`);
  `ruff check` / `ruff format --check` clean on `src/malecns_sim/analysis` and
  `tests/analysis`. Full suite not re-run.

## Historical task: v0.7.x pathway investigation (completed)

The owner set this sequence. It is diagnostic work: report what the current graph and LIF
policy do, do not add biological assumptions, do not change v1 profiles, and do not read the
sweep results as biological fact.

1. **Pathway audit** (`malecns_sim.analysis.pathway_audit`): anatomical paths of 1 to 5
   synapses from the 23 LF/ProLN chordotonal cells to the 7 mapped LF tibia motor neurons.
   For each path: source, target, hop count, contacts, transmitter and model sign per
   neuron, type, side, intermediate population, multiplicity and synaptic-delay latency.
   Done; see "Pathway audit status" below.
2. **Functional activation sweep** without MuJoCo: drive the 23 sensory cells directly
   (single spikes, volleys, and 10–1000 Hz rates) in the full LIF model and record the
   spikes, first-spike latency and spike count of each mapped motor neuron. Done.
3. **Latency and connectivity report** combining 1 and 2: path depth, transmitter mix,
   latency and minimum input for motor activation. Done.
4. Only then design v0.8: "physical sensory-motor validation" if the pathway works under the
   current model, otherwise "reviewed interface/model calibration".

Acceptance for steps 1–3 (owner's question): *given this sensory population and this motor
population, under the current MaleCNS graph and LIF model, what input is required to
activate the motor population?* Outputs: minimum input rate, motor activation latency,
active motor neurons, spike count, path depth, path connectivity. All runs go to new output
directories with provenance; no tracked v1 config, weight, sign policy or mapping changes;
the existing tests keep passing.

### Pathway audit status

Step 1 done (2026-10-11), uncommitted. Tool: `src/malecns_sim/analysis/` (new package),
tests `tests/analysis/` (16 passed; full suite 132 passed on 2026-10-12). Guide and full numbers:
[pathway-audit.md](pathway-audit.md). Output: `outputs/analysis/lf_tibia_pathway/`.

Headline facts: all 7 motor neurons are reachable, 6 by a direct synapse (11 excitatory
ACh pairs, at most 39 contacts onto one neuron) and 819384 at 2 hops. 2-hop paths: 538
excitatory, 494 net inhibitory, 20 muted. Only 3% of on-path intermediates are muted by the
zero-sign policy. A linear direct-drive estimate puts the best-connected motor neuron
(807165) at threshold only when its 3 direct sources fire at about 131 Hz together.
Inference to test in step 2: the pathway exists anatomically, and the v0.7 input (8 events
in 200 ms) was far too weak for it.

Step 2 done (2026-10-12), uncommitted: `python -m malecns_sim.analysis.activation_sweep`,
output `outputs/analysis/lf_tibia_activation_sweep/`, details in
[pathway-audit.md](pathway-audit.md#step-2-functional-activation-sweep-2026-10-12).
Facts: with no input nothing fires. Poisson 10–50 Hz to all 23 sensory cells drives no
mapped motor neuron. 100 Hz nominal (87 Hz actual) and above, or a 10-volley burst, drives
**only flexors 807165 and 809912**; the other 3 flexors and both extensors never fire up to
1000 Hz. Activity never passes beyond 2 synapses from the sensory cells. First motor latency
ranges from 51 ms (100 Hz) to about 14 ms.

Step 3 done (2026-10-12), uncommitted: `python -m malecns_sim.analysis.pathway_report`,
output `outputs/analysis/lf_tibia_pathway_report/`, written up in
[lf-tibia-pathway-report.md](lf-tibia-pathway-report.md). New fact: at the strongest input
**both extensors receive net inhibition** (mostly from GABA-labeled 1-hop interneurons), and
the two active flexors get more excitation via 1-hop interneurons than directly from the
sensory cells.

**The owner decided the v0.8 scope on 2026-11-26 (ROADMAP §3).** The evidence supports
"physical sensory-motor validation" (the pathway works without weight or sign changes)
but raises three interface questions: how to reach about 87 Hz per sensory cell, whether a
flexor-only response is acceptable, and how the decoder should normalize when 2 of 5
flexors fire. See the report's last section and the proposal in
[v0.8-proposal.md](v0.8-proposal.md). A robustness sweep (seeds 42–46, rates 50–200 Hz, 500 ms
drive, `outputs/analysis/lf_tibia_sweep_robustness/`) showed a soft threshold: sporadic motor
spikes at 50–90 Hz, 5–14 spikes at 100 Hz (latency 51–208 ms), 25–38 at 200 Hz (22–39 ms);
extensors silent in all 35 runs. The v1 encoder saturates at 100 Hz, which bounds what a
v1-based v0.8 protocol can reach.

**Silent motor neurons explained (2026-11-09, uncommitted):** `activation_sweep` gained
`--sensory-subset` (explicit profile body IDs). A full-CNS input census and a subset sweep
(`outputs/analysis/lf_tibia_subset_sweep/{snpp51,snpp50,snpp39,all_but_snpp51}`) show:
the whole flexor response comes from the 3 SNpp51 cells (alone they give 20/14 spikes in
807165/809912 and 1 spike each in 818057 and 909831 at 1000 Hz); the other 20 cells are net
inhibitory and drive nothing; no subset excites the extensors meaningfully; and 75–89% of
each motor neuron's excitatory input comes from premotor partners this input never
activates. This is not a pipeline bug. Details in
[pathway-audit.md](pathway-audit.md#why-5-of-7-motor-neurons-stay-silent-2026-11-09). It adds
to the v0.8 decision: the one-population encoder mixes opposing sensory channels.

## Unknowns that need human input

1. (Resolved 2026-10-11: the owner committed v0.7 to `main`.)
2. (Resolved 2026-11-26: physical validation first, sensory characterization second;
   flexor-only activity can satisfy the engineering gate.)
3. Has the Windows MuJoCo viewer been verified manually? README says no, but
   `outputs/bridge/lf_viewer_live` and `six_leg_viewer_live` exist.
4. Were the 2026-09-22 Docker outputs produced from the final code?
5. Priority among long-term goals (six-leg loop, locomotion, visualization, learning).
6. Identity of the 9 extra nodes in `published-v1` (data-provider question).
