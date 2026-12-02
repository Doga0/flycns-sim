# Free-body physics and physical-units validation — v0.10.2

This is a **physics-only** probe. It does not run MaleCNS, change the six-leg
anatomical mapping, or claim standing or walking. The existing FlyGym 2.1
`FlatGroundWorld` builder already attaches the fly with a MuJoCo free joint;
its root is **not fixed**. The validation profile names and measures that compiled
body without changing the builder used by LF/RF and v0.10.1 regressions.

## Run

From the repository root, use a new output directory for every command:

```powershell
uv run --frozen python -m malecns_sim.simulation.free_body `
    --case passive_drop --output outputs/free_body/my_drop
uv run --frozen python -m malecns_sim.simulation.free_body `
    --case initial_pose --output outputs/free_body/my_pose
uv run --frozen python -m malecns_sim.simulation.free_body `
    --case individual_actuators --output outputs/free_body/my_individual
uv run --frozen python -m malecns_sim.simulation.free_body `
    --case multi_actuator --output outputs/free_body/my_multi
uv run --frozen python -m malecns_sim.simulation.free_body_replay `
    outputs/free_body/my_multi --episode 1 `
    --output outputs/free_body/my_multi_replay
```

`passive_drop` disables MuJoCo actuation at runtime and starts 0.2 mm above
the compiled neutral spawn. `initial_pose` retains the 42 neutral position
targets. The individual test resets the same body for a neutral baseline and
each of 42 actuators. `multi_actuator` compares neutral with simultaneous small
targets on six tibia pitch joints. The 0.03 rad target and 20–70 ms pulse are
**engineering probes**, not CNS spikes, muscle force or a gait controller.

The immutable profile for this result is
[`configs/physics/free_body_validation_v1.yaml`](../configs/physics/free_body_validation_v1.yaml).
The profile hash and complete compiled model SHA-256 are saved in `provenance.json`.
The model hash `d59b29c7…cbe4d09f3` agrees with the saved v0.10.1 six-leg body
hash, so the physical body specification was preserved. Every actuator name,
hinge joint, neutral target and range is audited in `physical_units.json`.
An existing output directory is refused.

## Recorded measurements

Each run writes `report.json`, `physical_units.json`, `provenance.json`,
`body_states.parquet`, `contacts_states.parquet`, `feet_states.parquet`,
`actuators_states.parquet`, and `replay.npz`. The replay command validates the
body hash, restores recorded qpos/qvel/ctrl/time without neural simulation,
and writes PNG frames plus `replay.gif`.

`body_states` includes root position, quaternion, velocity, fly-subtree COM and
ground-contact count. Contacts are selected only when one collision geom is
`ground_plane`; self-contacts never count. Each contact retains the fly geom,
position, oriented contact normal, normal-force magnitude and tangential-force
magnitude in **model units**. The six distal `tarsus5` geom centers supply height
and velocity. `foot_ground_contact` requires a tarsus geom; `leg_ground_contact`
also includes other leg segments. Contact duration is sampled at 1 ms. Slip is
the integrated horizontal **distal-geom-center velocity proxy** during tarsus
contact, not exact motion of a material contact point.
In the measured passive drop, all 597 recorded leg/ground pairs had
`geom1=ground_plane`, contact normal z `+1`, and nonnegative signed force on
the fly-side `geom2`. This checks the direction convention used in that run;
force magnitudes remain in model units.

The unit audit confirms length in mm from FlyGym source, time in seconds,
gravity `[0, 0, -9810]` mm/s², timestep 0.0001 s, compiled total body mass
`0.00102431` in model mass units, 42 position actuators with gain 50, and 55
explicit contact pairs. The source inspection did **not** establish a defensible
mass-to-SI conversion. Consequently force and torque are reported in model
units, with no claimed SI conversion. In particular, the legacy fixed-load
20 N·m benchmark is never applied to this free-body validation profile.
FlyGym's `flybody/parse_flybody.py` explicitly scales source length from cm
to mm and leaves mass and time unchanged; it does not identify the source
mass unit. `adhesion_mechanism_audited=false` avoids treating the absence of
site-transmission actuators as proof that no adhesive contact exists.

## Windows measurements, 2026-12-02

All cases ran for 100 ms per episode, without a MuJoCo warning or nonfinite
state. Full records are in `outputs/free_body/v0102_windows_*_20261202/`.

| Case | Result |
| --- | --- |
| Passive drop | Root z 2.2 → 0.74458 mm (drop 1.45542 mm); contacts on all six legs |
| Neutral initial pose | Conservative distal-foot clearance lower bound 0.57695 mm at t=0; first contact occurs after release |
| Individual actuator probes | 42/42 joints differ from matched neutral physics; absolute final differences 0.000657–0.004416 rad |
| Simultaneous six-tibia probe | 6/6 driven joints differ from neutral; root z difference 0.001230 mm |

The neutral fly falls toward the ground; **stable weight-bearing has not been
demonstrated**. Contact-force output still needs a mass-unit interpretation
before reporting SI loads. No contact-to-CNS sensory encoding is present.

## Windows–Docker validation, 2026-12-02

The same four cases ran in the rebuilt OSMesa Docker image. All four had
identical telemetry row counts and discrete fields. The largest absolute
numeric difference over the body, foot, ground-contact, actuator and saved
qpos/qvel/ctrl traces was **4.82956 × 10⁻¹¹** (tolerance `1e-9`). Both platforms
found 42/42 individual actuator effects and 6/6 simultaneous tibia effects.
The compiled MuJoCo binary SHA-256 is platform-specific; the checked profile
hash and all 42 actuator/joint names match. Full comparison results are saved
in `outputs/free_body/v0102_platform_compare_final_20261202.json`.

To compare any two matching cases:

```powershell
uv run --frozen python -m malecns_sim.simulation.free_body_compare `
    outputs/free_body/my_drop outputs/free_body/docker_drop `
    --output outputs/free_body/my_platform_comparison.json
```

Run focused checks with:

```powershell
uv run --frozen pytest tests/test_free_body.py tests/test_simulation.py -q
```

For Docker, build the updated image and use distinct output paths:

```powershell
docker compose build sim
docker compose run --rm sim python -m malecns_sim.simulation.free_body `
    --case passive_drop --output outputs/free_body/docker_drop
docker compose run --rm sim pytest tests/test_free_body.py -q
```

Windows full suite: **167 passed**, 20 upstream warnings, before the final
read-only comparison and safety tests were added. Final focused physical +
legacy simulation suites: **12 passed on Windows and 12 on Docker**. The
saved-state replay rendered eight PNGs
and one GIF from the simultaneous six-tibia case.
