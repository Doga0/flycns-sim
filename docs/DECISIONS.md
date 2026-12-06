# Decisions

Architectural and scientific-policy decisions that the repository supports with evidence.
These were reconstructed on 2026-10-11 from code, configs, docs and git history. No
conversation history from the original development exists, so the **rationale is marked
"stated"** only when a file in the repo states it. Otherwise it is "inferred" or "unknown".

New decisions: append an entry with date, evidence, rationale, trade-offs.

---

### D1. Raw data is read unchanged; every selection is a declarative profile
- **Evidence:** `cns/dataset.py` docstring ("No joins, thresholds, or neuron selection");
  `cns/graph/policy.py` ("No Python expressions or implicit scientific filters");
  `configs/graph/*.yaml`.
- **Rationale (stated):** keep scientific choices auditable and separate from data access.
- **Trade-off:** more artifacts and validation code; nothing can be "quickly filtered".

### D2. `published-v1` is a provisional node set (166,700 vs 166,691)
- **Evidence:** `configs/graph/published.yaml` (`reference_membership_verified: false`,
  "Do not remove nine nodes merely to match the publication's count");
  `published-v1/manifest.json` (`difference_from_reference: 9`).
- **Rationale (stated):** no evidence identifies the nine extra nodes; matching the count by
  deletion would be fabrication.
- **Open:** the +9 discrepancy is unresolved.

### D3. Sparse COO + outgoing CSR in memory-mapped `.npy`, built by external sort
- **Evidence:** `cns/graph/build.py` (batch scan, partition sort, run merge),
  `cns/graph/store.py`; `docs/graph-core.md` "Memory and disk behavior".
- **Rationale (stated in guide):** the 151.9 M-row connection table must be aggregated into
  25.6 M edges deterministically, within limited RAM, and byte-identically across chunk
  plans (`tests/test_graph.py::test_same_inputs_byte_identical_across_chunk_plans`).

### D4. Shiu et al. LIF model on Brian2 with NumPy code objects
- **Evidence:** `neural/config.py`, `configs/neural/shiu_lif_v1.yaml`, README references
  to Shiu et al. and their `model.py`; `codeobj_class=NumpyCodeObject` throughout
  `brian2_lif.py`.
- **Rationale:** the model choice follows the published whole-brain model (stated by the
  references). Choosing NumPy over Brian2's C++/Cython codegen is **inferred** to avoid a
  compiler dependency on Windows and to keep results identical between Windows and Docker
  (byte-identical results are reported in `docs/neural-reference.md` §9). Not stated
  explicitly.
- **Trade-off:** slower full-CNS runs (minutes for 100–200 ms).
- **Backend abstraction:** `NeuralBackend` ABC exists so other backends can be added;
  only Brian2 is implemented. GPU backends are explicitly out of scope so far.

### D5. Unknown transmitters get sign 0 by default
- **Evidence:** `neural/signs.py` reason string; `unknown_nt_policy: zero`; alternatives
  `error` and `excitatory` are supported.
- **Rationale (stated):** do not assign a biological sign without evidence; histamine is
  unmapped under the six-transmitter policy. Nodes and contacts stay in the graph.
- **Trade-off:** mutes the outputs of every unlabeled neuron, which can cut paths.

### D6. Sensory and motor mappings use explicit, reviewed body IDs only
- **Evidence:** `configs/bridge/*.yaml` ("no runtime type parsing or auto-mapping");
  `bridge/mapping.py`, `bridge/sensory/mapping.py` validate each ID against annotations
  (type, side, subclass, nerve, neuromere) and the compiled body.
- **Rationale (stated, README):** "It never guesses a mapping from a type-name substring."
- **Scope:** motor-bridge-v1 maps 7 LF tibia motor neurons (5 Ti flexor, 2 Ti extensor) out of
  815 motor cells; the six-leg profile maps 49. sensory-bridge-v1 maps 23 LF/ProLN
  chordotonal cells out of 17,937 sensory cells.

### D7. Motor decoding is a labeled engineering hypothesis
- **Evidence:** `configs/bridge/lf_tibia_v1.yaml` `mechanical_assumption`;
  `bridge/decoder.py`; `bridge/controller.py` comment ("do not label these anatomical
  limits").
- **Decision:** antagonistic population-rate decoder → low-pass (τ 20 ms) → position
  target = neutral ± 0.35 rad × activity; slew ≤ 0.05 rad per 10 ms; positive pitch is
  extensor by convention. MuJoCo `ctrlrange` is set by the controller because the FlyGym
  body has no enabled tibia limits.
- **Rationale (stated):** the release has no muscle-target column and the body has no
  muscle model; bounds keep physics stable.

### D8. Sensory encoding is a labeled engineering probe
- **Evidence:** `configs/bridge/sensory_lf_tibia_v1.yaml` `model_assumption`.
- **Decision:** one shared linear positive-position → rate encoder (0–100 Hz over neutral
  to neutral + 0.35 rad); events added to `v` with 68.75 mV gain; Poisson or deterministic
  phase-accumulator modes.
- **Rationale (stated):** annotations identify the cells as chordotonal but not their
  claw/hook/club subtype, so tuning is not inferred.
- **Gain value:** 68.75 mV equals the LIF stimulus default; it is **inferred** to come from
  Shiu's Poisson input weight (250 × 0.275 mV).

### D9. Build each coupling direction separately, then combine
- **Evidence:** v0.5 (motor replay, `sensory_feedback: false` in manifest), v0.6 (sensory
  replay, `motor_body_coupling: false`), v0.7 scheduler compatibility tests
  (`motor_only`, `sensory_only` modes) proving equivalence with the offline paths.
- **Rationale (stated in guides):** validate each bridge in isolation so closed-loop
  failures can be localized.

### D10. Causal, integer-clock scheduling for the closed loop
- **Evidence:** `bridge/closed_loop/clocks.py`, `scheduler.py`, `docs/closed-loop.md`.
- **Decision:** neural and physics dt 0.1 ms, sensory/orchestration tick 1 ms, motor window
  10 ms. Physics runs under the old target during each interval; spikes in `[t−10, t)`
  take effect at `t`. Clock agreement is asserted every tick.
- **Rationale (stated):** no information may travel backward in time; follows Brian2's
  `set_spikes`-between-runs and MuJoCo's control-before-step models.
- **Trade-off:** one 1 ms sensory delay plus up to 10 ms motor latency, both imposed by the
  scheduler rather than by biology.

### D11. Acceptance gates may fail; versions stay `.dev` until they pass
- **Evidence:** `closed_loop/validate.py --require-effect`; `comparison.json`
  `acceptance_passed: false`; version `0.7.0.dev0`; README and closed-loop guide forbid
  weight changes, seed picking, motor-spike injection or relabeling motor cells.
- **Rationale (stated):** general CNS activity must not count as physical feedback.

### D12. Determinism across Windows and Docker is a requirement
- **Evidence:** `--compare` validators in every layer; `bridge/decoder.py` computes the
  filter coefficient with `Decimal` because libm `exp` can differ by one ulp between
  platforms (stated in a comment).
- **Trade-off:** continuous body values are compared with `1e-9` (closed loop) or `1e-10`
  (sensory activity) tolerance; discrete events must match exactly.

### D13. Outputs are immutable and written atomically
- **Evidence:** `bridge/store.py:stage_output`; `FileExistsError` checks in builders and
  runners; README "Output directories are never overwritten".
- **Rationale (inferred):** recorded hashes and cross-run comparisons depend on artifacts
  never changing in place.
- **Exception:** `simulation.smoke_test --headless` overwrites files in its output directory
  (documented in README §2.4).

### D14. Closed loop retains only mapped-cell spikes by default
- **Evidence:** `monitor: control_and_sensory`; `Brian2LIFBackend(spike_record_nodes=…)`
  with `total_spikes` still counting all spikes.
- **Rationale (stated):** keep memory bounded while the storm guard sees global activity.
  `monitor: full` exists for diagnostics.

### D15. Broad exception capture marks runs as safety aborts
- **Evidence:** `scheduler.py` catches `SafetyLimit`, `FloatingPointError` and **any**
  `RuntimeError` (clock drift, MuJoCo state checks) → `ABORTED_SAFETY_LIMIT` with partial
  artifacts.
- **Rationale (inferred):** keep partial evidence for any runtime failure.
- **Risk:** an unrelated `RuntimeError` (for example from Brian2) would also be reported as a
  safety abort; the `reason` string keeps the original type and message.

### D16. Dual workflow: Windows uv for development/viewer, Docker for headless reproducibility
- **Evidence:** README §2–3, `Dockerfile` (OSMesa), `docker-compose.yml` volume mounts.

### Unknown or undocumented
- Why `kp=50` position actuators and `ActuatedDOFPreset.LEGS_ACTIVE_ONLY` were chosen
  (likely FlyGym's basic example; `simulation/fly.py` docstring says it composes "the FlyGym
  basic example"). The influence of kp=50 on the v0.7 result is not analyzed.
- Why the LF tibia was chosen as the first joint (inferred: it has explicitly annotated
  Ti flexor/extensor populations and FeCO inputs on the same side and nerve).
- Why 200 ms and +0.20 rad for the v0.7 experiment.
- Whether the previous developer intended a v2 encoder/mapping policy to fix the v0.7 gate.

---

### D17. Close v0.7 as infrastructure; investigate the pathway before v0.8 (2026-10-11)
- **Decided by:** the owner (Berke), in the project chat on 2026-10-11.
- **Decision:** v0.7 is a successful closed-loop infrastructure release with a failed
  biological/functional acceptance. Version stays `0.7.0.dev0` and is never tagged `0.7.0`
  for this result. No more debugging of v0.7 to make motor spikes appear, and no new
  simulator features in v0.7.x. Next comes a diagnostic investigation (pathway audit,
  MuJoCo-free rate sweep, latency/connectivity report) whose result decides v0.8:
  physical sensory-motor validation if the pathway works under the current model, otherwise
  reviewed interface/model calibration. Walking and RL come after a validated single-leg
  interface and multi-leg embodiment.
- **Rationale (stated by the owner):** keep "does the software coupling work" (yes) separate
  from "does this sensory population + encoder + LIF parameters + motor population form a
  functional pathway" (not shown). Forcing the 0-spike result away would harm the
  project's scientific credibility; RL on top of unknown mappings would be uninterpretable.
- **Constraints:** diagnostics must not add biological assumptions; report what the current
  sign policy does; do not interpret sweep results as biology.

### D18. Pathway audit counts walks for multiplicity and enumerates short paths explicitly (2026-10-11)
- **Evidence:** `src/malecns_sim/analysis/sensory_motor_paths.py`.
- **Decision:** path multiplicity for 1–5 synapses is computed by propagating counts along
  all graph edges (walks, so a node may repeat), split into sign classes under the current
  LIF sign policy. Individual paths are listed exhaustively only up to a smaller hop count
  (default 3), because the LF tibia case has about 167 thousand walks of ≤3 synapses but
  33 million of 4 and 7.7 billion of 5. Latency is the synaptic-delay lower bound
  (hops × 1.8 ms); measured latency belongs to the activation sweep.
- **Trade-off:** walk counts overstate simple-path counts where cycles exist; the enumerated
  table flags non-simple paths so the difference is visible for short paths.

### D19. v0.8.1 tests physical feedback under unchanged v1 interfaces (2026-11-26)
- **Decided by:** the owner in the project chat; implementation in
  `bridge/closed_loop/perturbation.py`, `scheduler.py`, and `validate.py`.
- **Decision:** add a time-only external torque at a named hinge, with step and
  ramp-hold-release profiles. All conditions receive the same load. `motor_clamp` injects
  sensory input and decodes motor output but does not apply commands. v1 graph, LIF,
  sensory/motor mappings, encoder and decoder remain unchanged.
- **Evidence:** the v0.7.x subset sweep shows heterogeneous sensory effects, while the
  sustained 100 Hz full-CNS sweep can activate two mapped flexors. The v0.7 initial
  displacement decayed before sustained sensory drive developed.
- **Engineering scope:** torque magnitude, time course, safety limits and the 0.01 rad
  provisional functional target are experiment parameters, not biological constants.
  An engineering pass requires sensory and mapped motor spikes, a nonneutral applied
  command, a causal trajectory effect above numeric tolerance, and seed replication.
  Failed effects are reported; v1 scientific parameters and seeds are not tuned to force a pass.

### D20. Type-level sensory names do not establish cell-level tuning (2026-11-28)
- **Evidence:** the MaleCNS type explorer and MANC annotation call SNpp39 hook and
  SNpp50/51 claw; the v0.8.2 audit finds 12 `mancBodyid` fields among 23 mapped LF
  cells, but no locally verified individual morphology match or direct tuning
  measurement. Existing subset sweeps measure LIF motor response to artificial drive.
- **Decision:** store hook/claw as sourced *candidate type-level* identities only.
  Keep cell subtype, preferred direction, rate range and adaptation null, and mark
  every cell ineligible for a new subtype encoder. Defer v0.8.3 implementation until
  individual LF identity and response assumptions can be reviewed. Preserve the v1
  encoder and 20 N·m v0.8.1 benchmark.
- **Trade-off:** this delays subtype-aware coupling, but keeps an anatomical analogy
  and a model motor effect from becoming unsupported biological parameters.

### D21. Multi-channel engineering can proceed without sensory calibration (2026-11-28)
- **Decided by:** the owner in the project chat. v0.8.3 remains an independent
  research branch; v0.9.1–v0.9.2 develop shared-clock orchestration.
- **Decision:** retain one persistent Brian2 network and one MuJoCo body. A
  sorted registry validates explicit joint channels and rejects shared sensory
  nodes, motor nodes, joints and actuators. Per-channel clamps suppress event
  injection or command application. The v0.8.1 runner/profiles stay intact.
- **Evidence:** synthetic cross-channel graph tests and an exact 20 ms single-LF
  regression against the old runner. No RF anatomical mapping is reviewed.
- **Trade-off:** an active channel currently pairs one motor joint with one or
  more sensory channels for that joint. Standalone sensory/motor channels and
  simultaneous multi-joint loads remain future extensions.

### D22. Gate bilateral CNS experiments on the full LF load regression (2026-11-29)
- **Decided by:** owner request. The 20 ms no-motor regression is insufficient;
  use seed 42, 1000 ms, the existing 20 engineering torque and all four controls.
- **Decision:** reuse `JointTorque` per explicit joint; compare discrete traces
  exactly and body states within `1e-9` against the saved v0.8.1 reference.
  Refuse the bilateral matrix if any comparison fails.
- **RF evidence:** exact released R/ProLN chordotonal annotations select 13
  sensory cells; R/fl/ProLN/T1 Ti flexor/extensor annotations select 5+2 motor
  cells. A signed RF physics sweep precedes load selection. Positive pitch and
  the shared linear encoder are engineering hypotheses, not measured tuning.
- **Trade-off:** full reference runs cost minutes per condition. v0.9.4 will
  measure initialization and sustained runtime before changing the neural engine.

### D23. Retain completed staging data when publication fails (2026-11-29)
- **Observed:** the first Windows bilateral run reached 1000 ms, but directory
  rename raised `PermissionError [WinError 5]`. The old writer's unconditional
  cleanup then removed the completed staged artifacts. No physical result from
  that lost run is claimed.
- **Decision:** retry a publication `PermissionError` five times. If it persists,
  retain the completed staging directory and include its path in the error.
  Existing output directories still fail before writing. Errors during the
  context body retain the previous incomplete-staging cleanup behavior.
- **Verification:** tests simulate one transient lock and a persistent lock;
  the latter preserves the completed report rather than deleting it. The Windows
  experiment is repeated with unchanged seed and scientific parameters in a new
  directory. This is an artifact durability fix, not a model adjustment.

### D24. Attribute each leg's motor effect against its own clamp (2026-11-30)
- **Evidence:** in the eleven-trial bilateral matrix, RF moved by 0.00192482
  rad relative to global feedback-off despite zero RF motor spikes and zero
  nonneutral RF targets. RF motor clamp left the full trajectory unchanged;
  LF motor clamp removed both legs' trajectory differences.
- **Decision:** count direct channel motor control only with mapped spikes,
  nonneutral applied targets and an effect against that channel's motor clamp.
  LF passes (0.0442003 rad); RF fails (zero). Do not count RF mechanical
  coupling as direct RF CNS motor control or tune the frozen model to force it.
- **Limit:** RF sensory clamp preserved the mapped motor spike train in this
  one-seed protocol. This does not establish absence of anatomical cross-leg
  connectivity or predict physiology. Runtime profiling can proceed while the
  RF functional limitation remains documented.

### D25. Measure the unchanged runtime before optimizing (2026-11-30)
- **Decided by:** owner request for v0.9.4. RF functional failure does not block
  runtime measurement or the later six-leg motor interface.
- **Decision:** optional observational profiling around the existing runner;
  accumulated Brian2 timings, separately labeled nested phases, first-call vs
  sustained windows, sampled RSS and final-state parity checks. Python call
  profiling samples the first three network windows by default because tracing
  every call itself has substantial overhead. No new runtime or changed timestep.
- **Cache evidence:** processes and repeats are distinguished; no OS cache is
  flushed, and validation itself reads the graph. Do not claim cold-cache data.
- **Protocol:** retain complete 1000 ms LF/bilateral load profiles. A bulk-call
  comparison is permitted only for no-input diagnosis, never future-input batching
  in a physical loop. Report queued edge dispatches separately from unavailable
  delivered synaptic events. Timing levels overlap and must not be summed.
- **Trade-off:** detailed timings perturb runtime. Pair with detail-off measurements
  and exact scientific-output checks; treat profiling as evidence for a later
  optimization decision, not as a speed or biological improvement.

### D26. Independent endpoints extend the existing scheduler (2026-12-01)
- **Decided by:** owner request for v0.10.1. Runtime optimization, RF pathway
  research and subtype physiology do not block the motor interface.
- **Decision:** keep the causal scheduler, neural backend and decoder. A channel
  carries motor, sensory or both; at least one is required. The new
  `independent-io-v1` profile declares motor/sensory arrays separately. Equal IDs
  may form a bidirectional endpoint; separate IDs may read/control the same joint.
  Motor IDs match resolved mapping channel names so routing/clamps cannot alias
  silently. Reject duplicate drive actuators, motor cells and sensory event cells.
- **Compatibility:** old paired config versions still require both mappings and
  retain their clocks, gains, event order and safety policy. Sensory-only readers
  need no motor mapping; motor-only runs need no external input group.
- **Evidence boundary:** the released six-leg profile covers 49 cells and six
  tibia position actuators, not all 42 actuators. Preserve unmapped cells/channels
  and raw annotation evidence rather than inferring identities from type substrings.
- **Controlled tests:** artificial spikes are confined to a labeled replay command
  with a clock stub and zero neural networks. Real-CNS runs always use one full
  Brian2 backend and cannot consume that motor trace. Opposite-camera GIFs read
  saved poses only. Neither output is a locomotion or muscle-model claim.

### D27. Audit the already-free FlyGym body before reference locomotion (2026-12-02)

- **Evidence:** the existing `build_fly()` compiles `fly` as `mjJNT_FREE` with
  three translational and three rotational DOFs, gravity `-9810` mm/s² and a
  `ground_plane`. Its compiled SHA-256 matches saved v0.10.1 motor runs.
  Therefore the prior "fixed-root" premise was incorrect; no root-mode switch
  or new tethered model is needed for v0.10.2.
- **Decision:** preserve the shared builder and all scientific/mapping profiles.
  Add an immutable free-body **validation** profile and physics-only probes.
  Passive drop explicitly disables actuation; neutral-position-hold and
  reference-controlled actuator tests are labeled separately. CNS drive is
  never inferred from these tests.
- **Units:** FlyGym source establishes mm geometry and seconds. The compiled
  numerical mass scale was measured, but its conversion to SI mass was not
  established from inspected sources. Keep forces/torques in model units and
  exclude the legacy 20 N·m external load from free-body probes.
- **Trade-off:** contact duration and slip use 1 ms samples and distal geom
  center motion. They are engineering observables, not calibrated sensory
  physiology or exact contact-point kinematics. Standing and locomotion stay
  unverified.
- **Platform provenance:** compiled MuJoCo binary hashes differ across Windows
  and Linux. Replays demand a matching hash on their own platform; cross-platform
  validation checks the immutable profile, actuator/joint correspondence, exact
  discrete fields and bounded numeric trajectories instead of equating binaries.

### D28. Use FlyGym's neutral pose as the first standing reference (2026-12-04)

- **Evidence:** the installed NeuroMechFly package exposes a neutral preset but
  no distinct standing preset. A one-second neutral position hold settles with
  five or six tarsus contacts and model-unit ground support near body weight.
- **Decision:** copy all 42 compiled neutral actuator targets into a separate
  immutable reference-pose YAML. Keep the body builder, gain, graph, LIF and
  bridge mappings unchanged. Compare passive, original neutral and the copied
  reference; only introduce posture feedback if static hold fails.
- **Gate:** evaluate the last 500 ms using measured support, COM/contact polygon,
  root height/orientation/speed and absence of non-foot ground contact. The
  numerical limits are frozen in `standing_v1.yaml` before endurance acceptance.
- **Correction:** v0.10.2 COM telemetry indexed a nonexistent `fly` body name
  (`mj_name2id` returned -1). Standing and future free-body runs use
  `model.jnt_bodyid[0]`. Historical v0.10.2 COM columns are invalid; other
  recorded root and contact data are unaffected.

### D29. Keep upstream CPG locomotion on a separate body (2026-12-05)

- **Evidence:** installed FlyGym 2.1 demo fly has 42 leg position plus six
  tarsal adhesion actuators, with a different skeleton order and actuator
  tuning from the shared 42-actuator `build_fly()` body. Its 2-second CPG pilot
  advanced 28.177612 mm; same-body static targets advanced 0.093603 mm.
- **Decision:** use the upstream demo fly and CPG via FlyGym `Simulation` in a
  separately fingerprinted physics-only locomotion profile. Preserve all
  CNS/bridge mappings and scientific profiles. Command adhesion explicitly,
  compare an adhesion-off condition, record contacts and replayable states.
- **Limits:** this validates physical reference walking, not CNS-driven gait,
  biological speed or exact contact-point slip. Rostrum–abdomen center distance
  is a body-length proxy. SI mass conversion remains unresolved.

### D30. Investigate neural rhythm without transferring the published model (2026-12-05)

- **Evidence:** the released Pugliese et al. repository contains a MANC T1
  mini-circuit and rate-model DNg100/DNb08 configurations. Local MaleCNS v1.0
  `mancBodyid` metadata supports an exact T1L E1/E2/I1 crosswalk despite two
  changed type labels. The locomotion body differs from the CNS bridge body.
- **Decision:** retain `published-v1` and `shiu-lif-v1`; run neural-only,
  stationary (nonperiodic expectation) descending inputs on the full graph.
  Monitor exact reviewed DNs, core candidates and all curated leg motor cells
  without making new actuator mappings. Use selective spike recording and
  hash-linked outputs. Treat any rhythm classifier as a diagnostic that needs
  control and seed replication before interpretation.
- **Boundary:** MANC input amplitudes/body IDs are not MaleCNS v1.0 LIF
  parameters/IDs. The other core-type cells are candidates, not exact
  publication-verified rhythm cells. No CNS-to-locomotion-body integration
  before a new body compatibility audit. Preserve negative findings.
