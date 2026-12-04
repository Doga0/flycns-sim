"""Physics-only weight-support experiment with an explicit 42-actuator pose."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
import yaml

from malecns_sim.simulation.fly import build_fly
from malecns_sim.simulation.free_body import _new_output, model_fingerprint
from malecns_sim.simulation.smoke_test import check_state

PROFILE = Path("configs/physics/standing_v1.yaml")
CASES = ("passive", "neutral", "reference")


def _hull(points):
    """Monotone-chain hull of measured XY foot contacts."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) < 3:
        return []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    lower, upper = [], []
    for part, iterable in ((lower, pts), (upper, reversed(pts))):
        for point in iterable:
            while len(part) >= 2 and cross(part[-2], part[-1], point) <= 0:
                part.pop()
            part.append(point)
    return lower[:-1] + upper[:-1]


def support_margin(points, com_xy):
    """Signed minimum distance from COM projection to the contact polygon edges."""
    hull = _hull(points)
    if len(hull) < 3:
        return None
    x, y = com_xy
    margins = []
    for a, b in zip(hull, hull[1:] + hull[:1], strict=True):
        dx, dy = b[0] - a[0], b[1] - a[1]
        margins.append((dx * (y - a[1]) - dy * (x - a[0])) / math.hypot(dx, dy))
    return float(min(margins))


def _roll_pitch(quat):
    w, x, y, z = map(float, quat)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2 * (w * y - z * x), -1, 1)))
    return roll, pitch


def _load_config(profile):
    raw = profile.read_bytes()
    config = yaml.safe_load(raw)
    if config["version"] != "standing-validation-v1":
        raise ValueError("Unknown standing validation profile")
    if config["max_duration_ms"] <= 0 or config["sample_dt_ms"] <= 0:
        raise ValueError("Nonpositive standing duration or sampling clock")
    return config, hashlib.sha256(raw).hexdigest()


def _pose_targets(model, pose_path):
    raw = pose_path.read_bytes()
    pose = yaml.safe_load(raw)
    if pose["version"] != "reference-standing-pose-v1" or len(pose["actuators"]) != model.nu:
        raise ValueError("Reference standing pose does not cover all 42 actuators")
    targets = np.empty(model.nu)
    for index, item in enumerate(pose["actuators"]):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        target = item["target_rad"]
        if item["actuator"] != name or not np.isfinite(target):
            raise ValueError(f"Reference pose actuator mismatch: {index}")
        if model.actuator_ctrllimited[index]:
            low, high = model.actuator_ctrlrange[index]
            if not low <= target <= high:
                raise ValueError(f"Reference pose actuator target outside limits: {name}")
        targets[index] = target
    return targets, hashlib.sha256(raw).hexdigest()


def _contact_snapshot(model, data, ground):
    rows, foot_xy, supporting, nonfoot, force_z = [], [], set(), 0, 0.0
    for index, contact in enumerate(data.contact[: data.ncon]):
        if ground not in (int(contact.geom1), int(contact.geom2)):
            continue
        fly_geom = int(contact.geom2 if contact.geom1 == ground else contact.geom1)
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, fly_geom)
        foot = name.startswith("fly/") and "_tarsus" in name
        leg = name[4:6].upper() if foot else None
        local_force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, local_force)
        world_force = local_force[:3] @ np.asarray(contact.frame).reshape(3, 3)
        if contact.geom2 == ground:
            world_force = -world_force
        if foot:
            foot_xy.append((contact.pos[0], contact.pos[1]))
            if world_force[2] > 0:
                supporting.add(leg)
                force_z += float(world_force[2])
        else:
            nonfoot += 1
        rows.append(
            {
                "t_ms": float(data.time * 1000),
                "geom": name,
                "leg": leg,
                "foot_contact": foot,
                "x_mm": float(contact.pos[0]),
                "y_mm": float(contact.pos[1]),
                "z_mm": float(contact.pos[2]),
                "force_z_model": float(world_force[2]),
            }
        )
    return rows, foot_xy, supporting, nonfoot, force_z


def run(case: str, duration_ms: int, output: Path, profile: Path = PROFILE):
    if case not in CASES or duration_ms <= 0:
        raise ValueError("Unknown standing case or nonpositive duration")
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    config, profile_hash = _load_config(profile)
    if duration_ms > config["max_duration_ms"]:
        raise ValueError("Duration exceeds standing safety profile")
    sim = build_fly()
    model, data = sim.model, sim.data
    fingerprint = model_fingerprint(model)
    if not np.isclose(model.opt.timestep * 1000, config["physics_dt_ms"]):
        raise ValueError("Standing physics clock differs from compiled model")
    every = config["sample_dt_ms"] / config["physics_dt_ms"]
    count = duration_ms / config["physics_dt_ms"]
    if not np.isclose(every, round(every)) or not np.isclose(count, round(count)):
        raise ValueError("Standing clocks need integer physics steps")
    target, pose_hash = _pose_targets(model, Path(config["pose"]))
    neutral = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral)
    if case == "reference":
        data.ctrl[:] = target
    elif case == "passive":
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    mujoco.mj_forward(model, data)
    root = int(model.jnt_bodyid[0])
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    weight = float(model.body_mass.sum() * abs(model.opt.gravity[2]))
    if root <= 0 or ground < 0 or weight <= 0:
        raise ValueError("No free-root fly, ground, or model weight")
    states, contacts = [], []
    replay = {key: [] for key in ("episode", "time_ms", "qpos", "qvel", "ctrl")}
    safety = config["safety"]
    for step in range(round(count) + 1):
        if step % round(every) == 0:
            mujoco.mj_forward(model, data)
            check_state(sim)
            rows, xy, supporting, nonfoot, force_z = _contact_snapshot(model, data, ground)
            contacts.extend(rows)
            slip_speeds = []
            for leg in supporting:
                geom = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_GEOM, f"fly/{leg.lower()}_tarsus5"
                )
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
                slip_speeds.append(float(np.linalg.norm(velocity[3:5])))
            limited = np.asarray(model.actuator_ctrllimited, dtype=bool)
            saturation = np.zeros(model.nu, dtype=bool)
            saturation[limited] = (
                data.ctrl[limited] <= model.actuator_ctrlrange[limited, 0] + 1e-8
            ) | (data.ctrl[limited] >= model.actuator_ctrlrange[limited, 1] - 1e-8)
            com = data.subtree_com[root].copy()
            roll, pitch = _roll_pitch(data.qpos[3:7])
            states.append(
                {
                    "t_ms": float(data.time * 1000),
                    "root_x_mm": float(data.qpos[0]),
                    "root_y_mm": float(data.qpos[1]),
                    "root_z_mm": float(data.qpos[2]),
                    "roll_rad": roll,
                    "pitch_rad": pitch,
                    "root_speed_mm_s": float(np.linalg.norm(data.qvel[:3])),
                    "root_angular_speed_rad_s": float(np.linalg.norm(data.qvel[3:6])),
                    "com_x_mm": float(com[0]),
                    "com_y_mm": float(com[1]),
                    "com_z_mm": float(com[2]),
                    "supporting_feet": len(supporting),
                    "nonfoot_ground_contacts": nonfoot,
                    "support_force_z_model": force_z,
                    "support_ratio": force_z / weight,
                    "com_support_margin_mm": support_margin(xy, com[:2]),
                    "max_foot_slip_speed_proxy_mm_s": max(slip_speeds, default=0.0),
                    "actuator_target_saturation_fraction": float(saturation.mean()),
                }
            )
            replay["episode"].append(0)
            replay["time_ms"].append(float(data.time * 1000))
            replay["qpos"].append(data.qpos.copy())
            replay["qvel"].append(data.qvel.copy())
            replay["ctrl"].append(data.ctrl.copy())
        if step == round(count):
            break
        mujoco.mj_step(model, data)
        check_state(sim)
        if (
            np.max(np.abs(data.qpos[:3])) > safety["max_abs_root_position_mm"]
            or np.max(np.abs(data.qvel[:3])) > safety["max_abs_root_velocity_mm_s"]
            or np.max(np.abs(data.qvel[6:])) > safety["max_abs_joint_velocity_rad_s"]
        ):
            raise RuntimeError("ABORTED_SAFETY_LIMIT: standing body escaped bounds")
    frame = pd.DataFrame(states)
    tail = frame[frame.t_ms >= max(0, duration_ms - config["evaluation_window_ms"])]
    limits = config["acceptance"]
    margin = tail.com_support_margin_mm.dropna()
    metrics = {
        "root_height_span_mm": float(tail.root_z_mm.max() - tail.root_z_mm.min()),
        "max_abs_roll_pitch_rad": float(tail[["roll_rad", "pitch_rad"]].abs().max().max()),
        "mean_root_speed_mm_s": float(tail.root_speed_mm_s.mean()),
        "mean_weight_support_ratio": float(tail.support_ratio.mean()),
        "min_supporting_feet": int(tail.supporting_feet.min()),
        "max_nonfoot_ground_contacts": int(tail.nonfoot_ground_contacts.max()),
        "min_com_support_margin_mm": float(margin.min()) if len(margin) else None,
        "model_weight": weight,
        "max_foot_slip_speed_proxy_mm_s": float(tail.max_foot_slip_speed_proxy_mm_s.max()),
        "max_actuator_target_saturation_fraction": float(
            tail.actuator_target_saturation_fraction.max()
        ),
    }
    standing = (
        case != "passive"
        and metrics["min_supporting_feet"] >= limits["min_supporting_feet"]
        and metrics["max_nonfoot_ground_contacts"] <= limits["max_nonfoot_ground_contacts"]
        and metrics["min_com_support_margin_mm"] is not None
        and metrics["min_com_support_margin_mm"] >= limits["min_com_margin_mm"]
        and metrics["root_height_span_mm"] <= limits["max_root_height_span_mm"]
        and metrics["max_abs_roll_pitch_rad"] <= limits["max_abs_roll_pitch_rad"]
        and metrics["mean_root_speed_mm_s"] <= limits["max_mean_root_speed_mm_s"]
        and limits["min_mean_weight_support_ratio"]
        <= metrics["mean_weight_support_ratio"]
        <= limits["max_mean_weight_support_ratio"]
    )
    report = {
        "schema": 1,
        "case": case,
        "duration_ms": duration_ms,
        "standing_gate_passed": bool(standing),
        "metrics": metrics,
        "model_weight_units": "model force, not Newton",
        "body_fingerprint": fingerprint,
        "warning_count": 0,
        "cns_simulated": False,
        "note": "Reference pose copies FlyGym neutral; position hold is engineering control.",
    }
    with _new_output(output) as stage:
        frame.to_parquet(stage / "standing_states.parquet", index=False)
        pd.DataFrame(contacts).to_parquet(stage / "contacts.parquet", index=False)
        np.savez_compressed(stage / "replay.npz", **{k: np.asarray(v) for k, v in replay.items()})
        provenance = {
            "profile_sha256": profile_hash,
            "pose_sha256": pose_hash,
            "body_fingerprint": report["body_fingerprint"],
            "control_source": "PASSIVE_PHYSICS" if case == "passive" else "REFERENCE_CONTROLLED",
            "neural_model": None,
        }
        for name, value in (("report.json", report), ("provenance.json", provenance)):
            (stage / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--duration-ms", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.case, args.duration_ms, args.output), indent=2))


if __name__ == "__main__":
    main()
