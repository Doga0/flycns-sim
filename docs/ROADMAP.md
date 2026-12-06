# Roadmap

Ordered by priority and dependency. The v0.8 scope was set by the owner on
2026-11-26 after the v0.7.x pathway investigation. Keep this file in sync with
[PROJECT_STATE.md](PROJECT_STATE.md).

```text
v0.7    closed-loop infrastructure        (closed; stays 0.7.0.dev0, never tagged 0.7.0)
v0.7.x  functional pathway investigation  (complete; findings in pathway-audit.md)
v0.8.1  physical feedback validation       (complete; five seeds, Docker, full tests)
v0.8.2  sensory interface characterization (research catalogue complete)
v0.8.3  subtype-aware sensory interface     (deferred pending cell-level evidence)
v0.9.1  multi-channel scheduler            (engineering architecture)
v0.9.2  synthetic cross-channel validation  (before bilateral MaleCNS)
v0.9.3  bilateral MaleCNS loop              (engineering complete; RF motor target unmet)
v0.9.4  runtime profiling                   (selected baseline complete; 17 trials)
v0.10.1 independent I/O and six-leg motor interface (engineering complete)
v0.10.2 free-body, ground contact and units audit (physics-only complete)
v0.10.3 standing and weight-bearing posture (reference hold verified)
v0.10.4 external reference locomotion        (complete; 10 s physical walk)
v0.11.1 descending neural locomotion research (current; neural-only)
v0.11.2 hybrid CNS contribution to reference locomotion
v0.11.3 neural rhythm-driven locomotion, if neural rhythm is validated
v0.12   direct motor locomotion research (mapping and feedback dependent)
v1.0    general experimental platform
v1.x    learning and performance work
```

## 1. v0.7: closed

Infrastructure is done and the real-data physical-feedback acceptance failed (see
PROJECT_STATE). Owner rules: keep `0.7.0.dev0`, do not tag `0.7.0`, and do not keep
debugging v0.7 to produce motor spikes.

**1.1 Persist the v0.7 work:** done. The owner committed it to `main` on 2026-10-11 (no tag).

## 2. v0.7.x: functional pathway investigation (complete)

The question: *given the 23 LF/ProLN chordotonal cells and the 7 mapped LF tibia motor
neurons, under the current MaleCNS graph and shiu-lif-v1 model, what input is required to
activate the motor population?* This must keep anatomical connectivity (does a path exist)
separate from functional connectivity (does it fire in this LIF model). No new biological
assumptions, no v1 profile edits, and results are diagnostics, not biology.

**2.1 Pathway audit** (done 2026-10-11, committed in `f0ed454`; results in [pathway-audit.md](pathway-audit.md)). `python -m malecns_sim.analysis.pathway_audit`.
- Paths of 1 to 5 synapses from the sensory to the motor population, with source, target,
  hops, contacts, transmitter and model sign per neuron, type, side, intermediate
  population, multiplicity and synaptic-delay latency.
- Outputs: `pathway_summary.json`, `nodes.parquet`, `edges.parquet`, `paths.parquet`,
  `report.json`, in a new output directory with provenance.
- Acceptance: reproducible from the CLI; tested on a synthetic graph; it reports what the
  current sign policy does to each path class without changing it.

**2.2 Functional activation sweep** (done 2026-10-12, committed in `f0ed454`; `analysis.activation_sweep`, results in pathway-audit.md).
Full LIF model, no MuJoCo. Drive the sensory cells directly: a single spike, volleys
(for example 10 spikes) and rates such as 10, 25, 50, 100, 200, 500 and 1000 Hz. Record each
mapped motor neuron's spike count and first-spike latency, plus activity per hop layer from
2.1.
- Acceptance: a rate × motor-neuron matrix and a latency table with provenance; one of
  "activates at some tested input" (report the minimum) or "no activation at any tested
  input" is stated explicitly.

**2.3 Latency and connectivity report** (done 2026-10-12, committed in `56be07e`; [lf-tibia-pathway-report.md](lf-tibia-pathway-report.md)). Direct contacts, path
counts per depth, transmitter mix, latency and motor activation in one document, added to
`docs/` and summarized in PROJECT_STATE.

**2.4 Decide v0.8 scope** (done 2026-11-26). The owner chose physical validation under
the existing v1 neural and bridge profiles, followed by sensory characterization.
The robustness sweep is documented in [pathway-audit.md](pathway-audit.md).

## 3. v0.8.1: physical feedback validation (complete 2026-11-27)

- Add time-only step and ramp-hold-release joint torque profiles, resolved against the
  named MuJoCo hinge. Keep the same load across all four conditions.
- Add `motor_clamp`: sensory encode and CNS injection, motor decoding, no actuation.
  `feedback_off` and `sensory_clamp` retain their original meanings.
- Calibrate a safe load with physics-only sweeps. Run the full MaleCNS with seeds 42–46;
  measure mapped motor spikes, decoded commands, causal body effect and recovery.
- Engineering gate requires a numeric effect above validator tolerance and repeatability.
  An effect of 0.01 rad is a provisional functional target, recorded separately.
- Compare Windows and Docker traces. Failure must be reported as a result, never
  repaired with seed selection or a changed v1 encoder, decoder, graph or LIF profile.

The five-seed report is under `outputs/closed_loop/lf_tibia_load_v2_seed_report_2026-11-27/`:
all five engineering gates and provisional 0.01 rad targets passed. Windows/Docker
seed-42 discrete events and commands matched exactly; body tolerance `1e-9` passed.
Windows and Docker full suites each passed 139 tests. See [closed-loop.md](closed-loop.md).

## 4. v0.8.2 and later stages

- **v0.8.2 sensory characterization:** completed research audit of all 23 mapped
  cells, especially SNpp51, SNpp50 and SNpp39. See
  [sensory-characterization.md](sensory-characterization.md) and
  [sensory-subtype-mapping.md](sensory-subtype-mapping.md). Type-level hook/claw
  evidence does not establish individual sensory tuning.
- **v0.8.3 subtype-aware interface:** an independent research branch. A
  literature-informed experimental profile may state explicit assumptions;
  physiological calibration requires measured evidence. It does not block v0.9.
- **v0.9.1–v0.9.2 multi-channel architecture:** shared neural/body state, stable
  routing, per-channel clamps, collision checks, provenance and synthetic
  cross-channel validation. See [multichannel.md](multichannel.md).
- **v0.9.3 bilateral MaleCNS loop:** engineering validation complete: RF 7 motor /
  13 sensory cells, full LF load regression, 11 real-CNS trials, clamps and
  Windows/Docker bilateral reproduction. Direct LF effect passed; direct RF
  motor activation failed under the fixed model. See [bilateral.md](bilateral.md).
- **v0.9.4 runtime profiling:** selected baseline complete: 17 primary native/Linux
  trials, separated startup/execution/recording costs and eleven passing parity
  groups. 5000 ms remains a protocol option, not a measured result; true cold OS
  cache was not controlled. See [runtime-profiling.md](runtime-profiling.md).
  Repeated Brian2 preparation is the first optimization investigation target;
  no runtime optimization or changed scientific profile was implemented.
- **Contact/load sensing:** deferred beyond the first multi-channel scheduler.
- **RF pathway investigation:** independent, bounded research using existing
  pathway/activation tools. RF motor activation remains unsuccessful; no model
  tuning to force a positive result. Does not block the main roadmap.
- **v0.10.1 six-leg motor interface (complete 2026-12-01):** independent sensory/motor
  endpoints; audited 49 cells / 6 of 42 actuators. Twelve controlled replay cases
  passed on both platforms; five real-CNS observations retained the RF negative
  outcome and only LF mapped activation. LF/legacy bilateral regressions and new
  bilateral Windows/Docker parity passed. See [six-leg-interface.md](six-leg-interface.md).
- **v0.10.2 free-body simulation (2026-12-02 physics-only validation):** the
  existing FlyGym body was already free. Preserve it; audit gravity, units,
  ground contacts, initial clearance, all 42 actuators, six simultaneous tibia
  commands and recorded-state replay. Stable stance and SI mass conversion
  remain open. See [free-body-physics.md](free-body-physics.md). Recording
  contact does not imply a CNS contact mapping.
- **v0.10.3 standing/posture (2026-12-04):** FlyGym neutral targets copied to
  a reviewed reference pose. Passive control fails; 1, 2 and 5 second position
  holds support weight over measured foot contacts with positive COM margin.
  Single-leg unloading and perturbation recovery remain secondary, unverified.
  See [standing-posture.md](standing-posture.md).
- **v0.10.4 reference locomotion (2026-12-05):** upstream FlyGym tripod CPG
  walks a separate 48-actuator locomotion body. A two-second pilot and
  same-body standing control establish forward movement and measured stance/
  swing across six legs. See [reference-locomotion.md](reference-locomotion.md).
  This is not connectome-driven locomotion.
- **v0.11 connectome-driven locomotion:** descending/premotor pathways, rhythmic
  activity, coordination and proprioception are research, with no assumed gait.
  v0.11.1 starts with [neural-only DNg100/DNb08 and core-circuit audits](neural-locomotion-research.md)
  under the unchanged Shiu LIF. A qualified neural rhythm and an anatomically
  compatible locomotion-body bridge are separate gates before hybrid walking.
  Motor mapping expansion remains independent research: six reviewed tibia
  actuators of 42 on the CNS body, and no transfer of those artifacts to the
  separately fingerprinted 48-actuator locomotion body without an audit.
- **v1.0 experimental platform:** validated interfaces and benchmark API.
- **v1.x learning/performance:** only after interfaces and behaviors are interpretable.

## 5. Housekeeping (independent of v0.8 acceptance)

- **4.1 README contradictions.** Line ~289 says "The CNS and body are not connected yet";
  §3 says the Windows viewer "has not yet been manually verified", though
  `outputs/bridge/*viewer_live*` runs exist; §5 describes only the v0.1 test set
  ("14 passed"). Acceptance: README matches PROJECT_STATE; owner confirms the viewer status.
- **4.2 Lint.** `ruff check .` reports one I001 in `src/malecns_sim/cns/graph/query.py`;
  `ruff format --check .` would reformat 4 files. Acceptance: both commands clean.
- **4.3 Artifact naming.** v0.6 writes `sensory_spikes.parquet`, v0.7 writes
  `sensory_events.parquet` for the same concept.
- **4.4 Scheduler exception scope.** Any `RuntimeError` becomes `ABORTED_SAFETY_LIMIT`
  (DECISIONS.md D15).
- **4.5 Third-party warning.** Brian2 2.10 triggers `PyparsingDeprecationWarning`.
