# v0.10.4 reference locomotion

The installed FlyGym 2.1.0 `flygym_demo.complex_terrain` package supplies
`PreprogrammedSteps`, `CPGController`, `make_tripod_cpg_network`,
`make_locomotion_fly`, and `apply_locomotion_action`. This experiment uses those
upstream components unchanged. It runs **no MaleCNS graph or LIF network**.

The upstream locomotion fly differs from `simulation.fly.build_fly()` in its
leg-only skeleton, yaw–pitch–roll DOF ordering, joint stiffness/damping,
position-actuator gain/force range, and six tarsal adhesion actuators. It is
therefore a separate `flygym-demo-complex-terrain-v2.1` body; existing CNS
bridge fingerprints and fixed scientific profiles are untouched. All 42
position targets and six adhesion states are routed through FlyGym's own
`Simulation` APIs. The root has six free DOFs, the world has a flat ground
plane and model gravity is -9810 mm/s².

## Run

From the repo root after `uv sync --locked`:

```powershell
uv run --frozen python -m malecns_sim.simulation.locomotion --output outputs/locomotion/my_cpg
uv run --frozen python -m malecns_sim.simulation.locomotion --condition standing --output outputs/locomotion/my_standing
uv run --frozen python -m malecns_sim.simulation.locomotion_report outputs/locomotion/my_cpg outputs/locomotion/my_standing
uv run --frozen python -m malecns_sim.simulation.locomotion_replay outputs/locomotion/my_cpg --output outputs/locomotion/my_replay
```

Use a **new** output path each time. `--condition cpg_no_adhesion` is the
adhesion comparison. `--duration-ms 5000` or `10000` extends the same immutable
profile without changing its CPG or physics settings; the runtime duration is
recorded in provenance. On Windows, native rendering uses WGL. Docker uses
OSMesa and can render saved states headlessly.

Each run saves `telemetry.parquet`, ground `contacts.parquet`, `replay.npz`,
`report.json`, and `provenance.json`. Replay checks profile and compiled body
fingerprints, then writes PNG frames, `walking.gif` and a measured contact
`gait_diagram.png`. The diagram displays actual foot-ground contacts; CPG
phase and adhesion flags are separate telemetry columns. Forward displacement
is projected onto the **initial rostrum–thorax** horizontal direction.
`body_length_proxy_mm` measures the rostrum–abdomen6 center distance; it is a
repeatable engineering length reference, not exact anatomical body length.
The profile's `start_height_mm: 0.7` is the `FlatGroundWorld.add_fly` spawn
offset; FlyGym `Simulation` resets to its neutral keyframe, whose measured
initial root height is 2.0 mm in this experiment. The reported minimum height
is from the subsequent physical trajectory.
The stance foot slip value is a distal geom-center velocity proxy, not contact
point slip. The comparison report derives controller frequency and inter-leg
phase from recorded oscillator phases. Forward travel per oscillator cycle is
a root-displacement proxy, not measured stride length of a foot.

## Windows pilot and acceptance, 2026-12-05

Two-second seed-42 runs on the upstream body:

| Condition | Forward displacement | Minimum root height | Non-foot contacts | MuJoCo warnings |
| --- | ---: | ---: | ---: | ---: |
| CPG + adhesion | 28.177612 mm | 0.781716 mm | 0 | 0 |
| Static targets | 0.093603 mm | 0.807755 mm | 0 | 0 |
| CPG, adhesion off | 22.219565 mm | 0.793930 mm | 0 | 0 |

The measured length proxy is 2.245730 mm. The CPG run advanced 12.55 proxy
lengths and 28.084009 mm more than the same-body static control. All six legs
had stance and swing samples and repeated contact transitions. Peak absolute
roll/pitch was 0.127650 rad. Adhesion was commanded for 60.5–72.5% of sampled
ticks depending on leg. Disabling adhesion reduced forward progress by 5.958 mm
in this pilot but did **not** prevent progress. This is an engineering reference
walk, not a biological speed or CNS-driven gait claim.
The recorded controller ran at 12 Hz, with the LF–RM–LH tripod near 0 phase
and RF–LM–RH near π relative to LF in the latter half. The forward travel
proxy was 1.180 mm per controller cycle.

After the pilot, the acceptance command was fixed to require at least one
length proxy of forward progress and progress beyond static control; stance
and swing on all six feet with at least two transitions each; root height at
least 0.5 mm; peak absolute roll/pitch at most 0.5 rad; no non-foot ground
contact and no MuJoCo warnings. These are engineering gates for this
body/profile. Saved-state rendering was
checked with a 24-frame tracking-camera GIF. The old v0.10.2 COM columns are
not used in this analysis.

Extended 5/10-second outcomes and cross-platform comparison are recorded in
`PROJECT_STATE.md` once verified. On Windows, the 5-second run advanced
71.560935 mm and the 10-second run 143.423012 mm; both had no non-foot ground
contact or MuJoCo warning. The standing, graph, neural, bridge and mapping
profiles remain unchanged.

The rebuilt Docker image repeated the 2-second CPG and static conditions.
All 42 joint plus six adhesion control traces were exactly equal across
Windows/Linux (`ctrl` max difference 0), as were the sampled foot-ground
flags. Maximum saved-state difference was `1.12e-6` (velocity); maximum
numeric telemetry difference was `2.24e-7`. Docker's three focused tests passed
and OSMesa produced a four-frame saved-state replay. Compiled body binary
fingerprints are platform-specific and are only compared within a platform.
