"""Physics-only FlyGym 2.1 reference CPG locomotion; no CNS is loaded."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import yaml
from flygym.compose import ActuatorType, FlatGroundWorld
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    CPGController,
    PreprogrammedSteps,
    apply_locomotion_action,
    make_locomotion_fly,
    make_tripod_cpg_network,
)

from malecns_sim.simulation.free_body import _new_output, model_fingerprint
from malecns_sim.simulation.standing import _roll_pitch

PROFILE = Path("configs/physics/reference_locomotion_v1.yaml")
CONDITIONS = ("standing", "cpg", "cpg_no_adhesion")
LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")


def load_profile(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or config.get("version") != "reference-locomotion-v1":
        raise ValueError("Unknown locomotion profile")
    if config.get("body_builder") != "flygym-demo-complex-terrain-v2.1":
        raise ValueError("Unknown locomotion body")
    dt = config["physics_dt_ms"]
    sample = config["sample_dt_ms"]
    duration = config["duration_ms"]
    if not all(np.isfinite(x) and x > 0 for x in (dt, sample, duration)):
        raise ValueError("Invalid locomotion clocks")
    if duration > config["max_duration_ms"]:
        raise ValueError("Duration exceeds safety limit")
    for ratio in (sample / dt, duration / dt):
        if not np.isclose(ratio, round(ratio)):
            raise ValueError("Locomotion clocks must be integer multiples")
    return config, hashlib.sha256(raw).hexdigest()


def build_locomotion_body(config: dict) -> tuple[Simulation, object]:
    fly = make_locomotion_fly(name="walk", add_adhesion=True, colorize=True)
    fly.add_tracking_camera()
    world = FlatGroundWorld()
    world.add_fly(
        fly,
        [0, 0, config["start_height_mm"]],
        Rotation3D(format="quat", values=[1, 0, 0, 0]),
    )
    sim = Simulation(world, timestep=config["physics_dt_ms"] / 1000)
    if sim.mj_model.nu != 48 or len(fly.get_actuated_jointdofs_order(ActuatorType.POSITION)) != 42:
        raise ValueError("Expected 42 joint and six adhesion actuators")
    if sim.mj_model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Locomotion root is not free")
    return sim, fly


def _ground_contacts(sim: Simulation) -> tuple[list[dict], set[str], int]:
    model, data = sim.mj_model, sim.mj_data
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    if ground < 0:
        raise ValueError("Ground plane missing")
    rows, feet, nonfoot = [], set(), 0
    for i in range(data.ncon):
        contact = data.contact[i]
        if ground not in (int(contact.geom1), int(contact.geom2)):
            continue
        other = int(contact.geom2 if contact.geom1 == ground else contact.geom1)
        geom = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other)
        leg = next((leg for leg in LEGS if geom.startswith(f"walk/{leg}_tarsus")), None)
        if leg is None:
            nonfoot += 1
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        feet.add(leg)
        rows.append(
            {
                "t_ms": float(data.time * 1000),
                "leg": leg.upper(),
                "geom": geom,
                "x_mm": float(contact.pos[0]),
                "y_mm": float(contact.pos[1]),
                "normal_force_model": float(abs(force[0])),
            }
        )
    return rows, feet, nonfoot


def run(
    profile: Path, output: Path, *, condition: str = "cpg", duration_ms: float | None = None
) -> dict:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown locomotion condition: {condition}")
    config, config_hash = load_profile(profile)
    if duration_ms is not None:
        if not np.isfinite(duration_ms) or not 0 < duration_ms <= config["max_duration_ms"]:
            raise ValueError("Duration override exceeds locomotion safety limit")
        if not np.isclose(
            duration_ms / config["physics_dt_ms"], round(duration_ms / config["physics_dt_ms"])
        ):
            raise ValueError("Duration must use integer physics steps")
        config["duration_ms"] = duration_ms
    sim, fly = build_locomotion_body(config)
    model, data = sim.mj_model, sim.mj_data
    dt = config["physics_dt_ms"]
    nsteps = round(config["duration_ms"] / dt)
    sample_steps = round(config["sample_dt_ms"] / dt)
    dofs = fly.get_actuated_jointdofs_order(ActuatorType.POSITION)
    steps = PreprogrammedSteps()
    controller = CPGController(
        make_tripod_cpg_network(timestep=dt / 1000, seed=config["seed"]), steps, dofs
    )
    standing_targets = steps.default_pose_by_dof_order(dofs)
    mujoco.mj_forward(model, data)
    forward_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walk/c_rostrum")
    thorax = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walk/c_thorax")
    direction = data.xpos[forward_body, :2] - data.xpos[thorax, :2]
    if np.linalg.norm(direction) < 1e-9:
        raise ValueError("Cannot determine anatomical forward direction")
    direction /= np.linalg.norm(direction)
    abdomen = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "walk/c_abdomen6")
    body_length_mm = float(np.linalg.norm(data.xpos[forward_body] - data.xpos[abdomen]))
    initial_position = data.qpos[:3].copy()
    rows, contacts, states = [], [], []
    warning_before = [int(w.number) for w in data.warning]
    with _new_output(output) as stage:
        for tick in range(nsteps):
            if condition == "standing":
                sim.set_actuator_inputs("walk", ActuatorType.POSITION, standing_targets)
                sim.set_leg_adhesion_states("walk", np.zeros(6))
                phases = np.full(6, np.nan)
                adhesion = np.zeros(6, dtype=bool)
            else:
                action = controller.step()
                if condition == "cpg_no_adhesion":
                    action.adhesion_onoff[:] = False
                apply_locomotion_action(sim, "walk", action)
                phases = controller.cpg_network.curr_phases.copy()
                adhesion = action.adhesion_onoff.copy()
            sim.step()
            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                raise ValueError("Nonfinite locomotion state")
            if (tick + 1) % sample_steps:
                continue
            contact_rows, feet, nonfoot = _ground_contacts(sim)
            contacts.extend(contact_rows)
            displacement = data.qpos[:2] - initial_position[:2]
            row = {
                "t_ms": float(data.time * 1000),
                "root_x_mm": float(data.qpos[0]),
                "root_y_mm": float(data.qpos[1]),
                "root_z_mm": float(data.qpos[2]),
                "forward_mm": float(displacement @ direction),
                "lateral_mm": float(
                    direction[0] * displacement[1] - direction[1] * displacement[0]
                ),
                "supporting_feet": len(feet),
                "nonfoot_contacts": nonfoot,
            }
            roll, pitch = _roll_pitch(data.qpos[3:7])
            row["roll_rad"], row["pitch_rad"] = roll, pitch
            row["yaw_rad"] = math.atan2(
                2 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]),
                1 - 2 * (data.qpos[5] ** 2 + data.qpos[6] ** 2),
            )
            limited = model.actuator_ctrllimited[:42].astype(bool)
            if np.any(limited):
                lo, hi = model.actuator_ctrlrange[:42][limited].T
                ctrl = data.ctrl[:42][limited]
                row["actuator_saturation_fraction"] = float(
                    np.mean((ctrl <= lo + 1e-6) | (ctrl >= hi - 1e-6))
                )
            else:
                row["actuator_saturation_fraction"] = 0.0
            for i, leg in enumerate(LEGS):
                row[f"{leg}_ground"] = leg in feet
                row[f"{leg}_adhesion"] = bool(adhesion[i])
                row[f"{leg}_phase_rad"] = float(phases[i])
                if leg in feet:
                    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"walk/{leg}_tarsus5")
                    velocity = np.zeros(6)
                    mujoco.mj_objectVelocity(
                        model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0
                    )
                    row[f"{leg}_foot_slip_proxy_mm_s"] = float(np.linalg.norm(velocity[3:5]))
                else:
                    row[f"{leg}_foot_slip_proxy_mm_s"] = np.nan
            rows.append(row)
            states.append((data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.time * 1000))
        warnings = [
            int(w.number) - before for w, before in zip(data.warning, warning_before, strict=True)
        ]
        if any(warnings):
            raise RuntimeError(f"MuJoCo warnings during locomotion: {warnings}")
        telemetry = pd.DataFrame(rows)
        telemetry.to_parquet(stage / "telemetry.parquet", index=False)
        pd.DataFrame(contacts).to_parquet(stage / "contacts.parquet", index=False)
        np.savez_compressed(
            stage / "replay.npz",
            qpos=np.array([s[0] for s in states]),
            qvel=np.array([s[1] for s in states]),
            ctrl=np.array([s[2] for s in states]),
            time_ms=np.array([s[3] for s in states]),
        )
        report = {
            "condition": condition,
            "duration_ms": config["duration_ms"],
            "body_length_proxy_mm": body_length_mm,
            "forward_displacement_mm": float(telemetry.forward_mm.iloc[-1]),
            "forward_body_lengths": float(telemetry.forward_mm.iloc[-1] / body_length_mm),
            "lateral_drift_mm": float(telemetry.lateral_mm.iloc[-1]),
            "heading_change_rad": float(telemetry.yaw_rad.iloc[-1] - telemetry.yaw_rad.iloc[0]),
            "peak_abs_roll_pitch_rad": float(
                telemetry[["roll_rad", "pitch_rad"]].abs().max().max()
            ),
            "mean_speed_mm_s": float(
                telemetry.forward_mm.iloc[-1] / (config["duration_ms"] / 1000)
            ),
            "min_root_height_mm": float(telemetry.root_z_mm.min()),
            "max_nonfoot_ground_contacts": int(telemetry.nonfoot_contacts.max()),
            "max_actuator_saturation_fraction": float(telemetry.actuator_saturation_fraction.max()),
            "mean_stance_foot_slip_proxy_mm_s": float(
                telemetry[[f"{leg}_foot_slip_proxy_mm_s" for leg in LEGS]].stack().mean()
            ),
            "ground_duty_fraction": {leg: float(telemetry[f"{leg}_ground"].mean()) for leg in LEGS},
            "contact_transitions": {
                leg: int(telemetry[f"{leg}_ground"].astype(int).diff().abs().fillna(0).sum())
                for leg in LEGS
            },
            "adhesion_duty_fraction": {
                leg: float(telemetry[f"{leg}_adhesion"].mean()) for leg in LEGS
            },
            "mujoco_warning_count": sum(warnings),
        }
        provenance = {
            "profile_sha256": config_hash,
            "body_fingerprint": model_fingerprint(model),
            "body_builder": config["body_builder"],
            "controller": "flygym_demo.complex_terrain.CPGController",
            "seed": config["seed"],
            "duration_ms": config["duration_ms"],
            "condition": condition,
            "control_source": "reference_cpg_no_cns",
            "initial_forward_xy": direction.tolist(),
            "actuator_names": [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)
            ],
        }
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="cpg")
    parser.add_argument("--duration-ms", type=float)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.profile, args.output, condition=args.condition, duration_ms=args.duration_ms),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
