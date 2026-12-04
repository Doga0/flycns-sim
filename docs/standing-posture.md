# Standing and weight support — v0.10.3

This is a physics-only reference behavior. It uses the unchanged FlyGym
NeuroMechFly body and its 42 position actuators. `standing_pose_v1.yaml`
records all 42 targets copied exactly from the installed FlyGym 2.1 neutral
keyframe. It is an **engineering reference pose**, not a MaleCNS motor mapping.
No neural engine or sensory encoder runs.

The compiled root is free. The FlyGym neutral pose is the only built-in
NeuroMechFly pose found in the installed package. A separate immutable
standing profile freezes the evaluation limits and permits experiments up to
5000 ms; the v0.10.2 500 ms safety limit is unchanged.

## Run

Use a new output path for every run:

```powershell
uv run --frozen python -m malecns_sim.simulation.standing `
    --case passive --duration-ms 500 --output outputs/standing/my_passive
uv run --frozen python -m malecns_sim.simulation.standing `
    --case neutral --duration-ms 1000 --output outputs/standing/my_neutral
uv run --frozen python -m malecns_sim.simulation.standing `
    --case reference --duration-ms 2000 --output outputs/standing/my_reference
uv run --frozen python -m malecns_sim.simulation.standing `
    --case reference --duration-ms 5000 --output outputs/standing/my_endurance
uv run --frozen python -m malecns_sim.simulation.free_body_replay `
    outputs/standing/my_endurance --episode 0 --frames 10 `
    --output outputs/standing/my_endurance_replay
```

`passive` disables all actuator forces. `neutral` uses the original keyframe
targets. `reference` reads the separately versioned copy and verifies exact
actuator names, count and bounds against the compiled body. The last two
conditions intentionally produce the same physics; this verifies that the
reviewed pose is faithful to FlyGym's neutral reference.

## Physical measurement

The tool samples every 10 ms. It records free-root position, roll/pitch,
linear/angular speed, actual fly-subtree COM, foot contact points, force and
support polygon, non-foot ground contact, distal-foot slip-speed proxy and
actuator-target saturation. The COM is read using `model.jnt_bodyid[0]`.
**The earlier v0.10.2 `body_states.parquet` COM columns used a nonexistent
`fly` body name and are invalid**; the v0.10.2 root trajectory and contact
results are unaffected. Do not use those historical COM columns for analysis.

The support polygon is the convex hull of measured tarsus ground contacts.
Its signed margin is the minimum XY distance of COM projection to its edges;
positive means inside. Vertical ground reaction force is resolved through
MuJoCo's contact frame and divided by compiled fly mass times gravity.
The denominator is `0.00102431 × 9810 = 10.0484811` **model force units**,
not Newton. The ratio is dimensionless. The final 500 ms are evaluated after
the initial settling period. These are engineering gates, not biological
stability or sensory physiology claims.

The fixed acceptance thresholds are in
[`standing_v1.yaml`](../configs/physics/standing_v1.yaml): at least three
supporting feet, no non-foot ground contacts, positive COM margin, root
height span ≤0.1 mm, absolute roll/pitch ≤0.2 rad, mean root speed ≤1 mm/s,
and mean support ratio in [0.8, 1.2]. All sampled states must be finite and
free of MuJoCo warnings.

## Windows observations, 2026-12-04

| Case | Standing gate | Mean support ratio | Minimum feet | Non-foot contacts |
| --- | --- | ---: | ---: | ---: |
| Passive 500 ms | Fail | 0.6128 | 0 | 3 |
| Neutral 1000 ms | Pass | 0.9998 | 5 | 0 |
| Reference 2000 ms | Pass | 0.9999 | 5 | 0 |
| Reference 5000 ms | Pass | 1.0012 | 5 | 0 |

The final 1000 ms neutral and reference state tables are **exactly equal**
(101 sampled rows), confirming that the versioned pose copies the original
FlyGym targets without changing the body dynamics.

For 5000 ms, the final-window root-height span was `4.28e-5` mm, peak
absolute roll/pitch `0.0616` rad and minimum COM margin `1.0926` mm.
No standing controller beyond the existing position actuators was needed.
The saved 5000 ms states produced a ten-frame GIF at
`outputs/standing/v0103_reference_5s_replay_20261204/replay.gif`.

The same 5000 ms reference case passed in Docker. All 501 sampled timeline
rows had identical missing-value masks; the maximum finite Windows–Docker
difference was `4.35e-12`. Focused standing/free-body/simulation tests passed
**14/14 on both platforms**. The compiled model binary hashes differ between
Windows and Linux, as in v0.10.2; the pose/profile and resolved channels are
the same.

Single-leg unloading and perturbation recovery are secondary goals still
unverified. Stable standing here does not imply locomotion or CNS control.
