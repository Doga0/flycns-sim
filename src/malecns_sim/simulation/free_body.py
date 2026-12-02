"""Physics-only free-body probes; no MaleCNS input or motor mapping is used."""

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import mujoco
import numpy as np
import pandas as pd
import yaml

from malecns_sim.simulation.fly import build_fly
from malecns_sim.simulation.ground_contact import LEGS, foot_states, ground_contacts
from malecns_sim.simulation.physical_units import audit_units
from malecns_sim.simulation.smoke_test import check_state

DEFAULT_CONFIG = Path("configs/physics/free_body_validation_v1.yaml")
CASES = ("initial_pose", "passive_drop", "individual_actuators", "multi_actuator")


def _json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


@contextmanager
def _new_output(path: Path):
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Output exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.parent / f".{path.name}-{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    except Exception:
        # Retain failed experiments for diagnosis; never replace a prior run.
        stage.rename(path)
        raise
    else:
        for attempt in range(5):
            try:
                stage.rename(path)
                break
            except PermissionError as exc:
                if attempt == 4:
                    raise PermissionError(
                        f"Could not publish output; completed artifacts retained at {stage}"
                    ) from exc
                time.sleep(0.2)


def model_fingerprint(model: mujoco.MjModel) -> str:
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def load_profile(path: Path) -> dict:
    raw = path.read_bytes()
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or (
        config.get("version") != "free-body-validation-v1"
        or config.get("body_builder") != "flygym-basic-v1"
        or config.get("root_mode") != "free"
        or config.get("terrain") != "flat_ground_world"
    ):
        raise ValueError("Unknown free-body validation profile")
    numeric = (
        "physics_dt_ms",
        "sample_dt_ms",
        "duration_ms",
        "drop_height_offset_mm",
        "actuator_target_delta_rad",
        "actuator_start_ms",
        "actuator_stop_ms",
    )
    if any(key not in config or not np.isfinite(config[key]) for key in numeric):
        raise ValueError("Missing or nonfinite physical profile parameter")
    if (
        config["physics_dt_ms"] <= 0
        or config["sample_dt_ms"] <= 0
        or config["duration_ms"] <= 0
        or config["drop_height_offset_mm"] <= 0
        or config["actuator_target_delta_rad"] <= 0
        or config["actuator_start_ms"] < 0
        or not config["actuator_start_ms"] < config["actuator_stop_ms"] <= config["duration_ms"]
    ):
        raise ValueError("Invalid physical probe timing or amplitude")
    ratio = config["sample_dt_ms"] / config["physics_dt_ms"]
    duration_steps = config["duration_ms"] / config["physics_dt_ms"]
    if not np.isclose(ratio, round(ratio)) or not np.isclose(duration_steps, round(duration_steps)):
        raise ValueError("Sampling and duration must use integer physics steps")
    safety = config.get("safety", {})
    required = (
        "max_duration_ms",
        "max_abs_root_position_mm",
        "max_abs_root_velocity_mm_s",
        "max_abs_joint_velocity_rad_s",
    )
    if any(
        key not in safety or not np.isfinite(safety[key]) or safety[key] <= 0 for key in required
    ):
        raise ValueError("Missing/nonpositive physical safety guard")
    if config["duration_ms"] > safety["max_duration_ms"]:
        raise ValueError("Duration exceeds physical safety guard")
    config["profile_sha256"] = hashlib.sha256(raw).hexdigest()
    return config


def _actuator_name(model, index):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)


def _reset(sim, *, drop_mm=0.0):
    model, data = sim.model, sim.data
    neutral = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral)
    data.qpos[2] += drop_mm
    mujoco.mj_forward(model, data)
    check_state(sim)


def _target(model, neutral, actuator, delta):
    target = float(neutral + delta)
    if model.actuator_ctrllimited[actuator]:
        low, high = model.actuator_ctrlrange[actuator]
        target = float(np.clip(target, low, high))
    joint = int(model.actuator_trnid[actuator, 0])
    if model.jnt_limited[joint]:
        low, high = model.jnt_range[joint]
        target = float(np.clip(target, low, high))
    if abs(target - neutral) < 1e-8:
        raise ValueError(f"No safe target change for actuator {actuator}")
    return target


def _check_safety(sim, config):
    check_state(sim)
    data = sim.data
    safety = config["safety"]
    if (
        np.max(np.abs(data.qpos[:3])) > safety["max_abs_root_position_mm"]
        or np.max(np.abs(data.qvel[:3])) > safety["max_abs_root_velocity_mm_s"]
        or np.max(np.abs(data.qvel[6:])) > safety["max_abs_joint_velocity_rad_s"]
    ):
        raise RuntimeError("ABORTED_SAFETY_LIMIT: root or joint state exceeded engineering guard")


def _episode(sim, config, case, episode, drive, tables, replay):
    model, data = sim.model, sim.data
    if case == "passive_drop":
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    else:
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    _reset(sim, drop_mm=config["drop_height_offset_mm"] if case == "passive_drop" else 0)
    initial_z = float(data.qpos[2])
    neutral = data.ctrl.copy()
    targets = {
        index: _target(model, neutral[index], index, config["actuator_target_delta_rad"])
        for index in drive
    }
    steps = round(config["duration_ms"] / config["physics_dt_ms"])
    sample_every = round(config["sample_dt_ms"] / config["physics_dt_ms"])
    start_step = round(config["actuator_start_ms"] / config["physics_dt_ms"])
    stop_step = round(config["actuator_stop_ms"] / config["physics_dt_ms"])
    active_contact_ms = {leg.upper(): 0.0 for leg in LEGS}
    slip_mm = {leg.upper(): 0.0 for leg in LEGS}
    initial_min_distal_clearance_mm = None
    for step in range(steps + 1):
        if step and step % sample_every == 0 or step == 0:
            mujoco.mj_forward(model, data)
            _check_safety(sim, config)
            contacts = ground_contacts(model, data)
            foot = foot_states(model, data)
            if step == 0:
                initial_min_distal_clearance_mm = min(
                    row["distal_geom_center_height_mm"]
                    - float(
                        np.linalg.norm(
                            model.geom_size[
                                mujoco.mj_name2id(
                                    model, mujoco.mjtObj.mjOBJ_GEOM, row["distal_geom"]
                                )
                            ]
                        )
                    )
                    for row in foot
                )
            contacting = {row["leg"] for row in contacts}
            foot_contacting = {row["leg"] for row in contacts if "tarsus" in row["geom"]}
            for row in contacts:
                tables["contacts"].append({"episode": episode, **row})
            for row in foot:
                leg = row["leg"]
                state = leg in foot_contacting
                if step and state:
                    active_contact_ms[leg] += config["sample_dt_ms"]
                    speed = np.hypot(
                        row["distal_geom_center_velocity_x_mm_s"],
                        row["distal_geom_center_velocity_y_mm_s"],
                    )
                    slip_mm[leg] += float(speed * config["sample_dt_ms"] / 1000)
                tables["feet"].append(
                    {
                        "episode": episode,
                        **row,
                        "foot_ground_contact": state,
                        "leg_ground_contact": leg in contacting,
                        "contact_duration_ms": active_contact_ms[leg],
                        "slip_distance_proxy_mm": slip_mm[leg],
                    }
                )
            fly_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fly")
            tables["body"].append(
                {
                    "episode": episode,
                    "t_ms": float(data.time * 1000),
                    "root_x_mm": float(data.qpos[0]),
                    "root_y_mm": float(data.qpos[1]),
                    "root_z_mm": float(data.qpos[2]),
                    "root_qw": float(data.qpos[3]),
                    "root_qx": float(data.qpos[4]),
                    "root_qy": float(data.qpos[5]),
                    "root_qz": float(data.qpos[6]),
                    "root_vx_mm_s": float(data.qvel[0]),
                    "root_vy_mm_s": float(data.qvel[1]),
                    "root_vz_mm_s": float(data.qvel[2]),
                    "com_x_mm": float(data.subtree_com[fly_body, 0]),
                    "com_y_mm": float(data.subtree_com[fly_body, 1]),
                    "com_z_mm": float(data.subtree_com[fly_body, 2]),
                    "ground_contact_count": len(contacts),
                }
            )
            replay["episode"].append(episode)
            replay["time_ms"].append(float(data.time * 1000))
            replay["qpos"].append(data.qpos.copy())
            replay["qvel"].append(data.qvel.copy())
            replay["ctrl"].append(data.ctrl.copy())
            for index in range(model.nu):
                joint = int(model.actuator_trnid[index, 0])
                source = (
                    "PASSIVE_PHYSICS"
                    if case == "passive_drop"
                    else "REFERENCE_CONTROLLED"
                    if index in drive
                    else "NEUTRAL_POSITION_HOLD"
                )
                tables["actuators"].append(
                    {
                        "episode": episode,
                        "t_ms": float(data.time * 1000),
                        "actuator_index": index,
                        "actuator_name": _actuator_name(model, index),
                        "joint_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint),
                        "control_source": source,
                        "target_rad": float(data.ctrl[index]),
                        "joint_position_rad": float(data.qpos[model.jnt_qposadr[joint]]),
                        "joint_velocity_rad_s": float(data.qvel[model.jnt_dofadr[joint]]),
                        "actuator_force_model": float(data.actuator_force[index]),
                    }
                )
        if step == steps:
            break
        data.ctrl[:] = neutral
        if start_step <= step < stop_step:
            for index, target in targets.items():
                data.ctrl[index] = target
        mujoco.mj_step(model, data)
        _check_safety(sim, config)
    return {
        "episode": episode,
        "drive_actuators": list(drive),
        "initial_root_z_mm": initial_z,
        "initial_min_distal_clearance_lower_bound_mm": initial_min_distal_clearance_mm,
        "final_root_z_mm": float(data.qpos[2]),
        "root_drop_mm": initial_z - float(data.qpos[2]),
        "contacted_legs": sorted(leg for leg, time in active_contact_ms.items() if time > 0),
        "contact_duration_ms_by_leg": active_contact_ms,
        "slip_distance_proxy_mm_by_leg": slip_mm,
    }


def run(case: str, output: Path, profile: Path = DEFAULT_CONFIG) -> dict:
    if case not in CASES:
        raise ValueError(f"Unknown physical case: {case}")
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    config = load_profile(profile)
    sim = build_fly()  # Existing FlyGym builder; no changes to legacy experiments.
    model = sim.model
    units = audit_units(model)
    if not np.isclose(model.opt.timestep * 1000, config["physics_dt_ms"]):
        raise ValueError("Compiled timestep differs from profile")
    fingerprint = model_fingerprint(model)
    if case == "individual_actuators":
        drives = [(), *((index,) for index in range(model.nu))]
    elif case == "multi_actuator":
        drives = [(), tuple(range(5, model.nu, 7))]  # Six tibia pitch actuators.
    else:
        drives = [()]
    tables = {name: [] for name in ("body", "contacts", "feet", "actuators")}
    replay = {name: [] for name in ("episode", "time_ms", "qpos", "qvel", "ctrl")}
    episodes = []
    for number, drive in enumerate(drives):
        episodes.append(_episode(sim, config, case, number, drive, tables, replay))
    if case in ("individual_actuators", "multi_actuator"):
        baseline = tables["actuators"]
        final_ms = config["duration_ms"]
        baseline_positions = {
            row["actuator_index"]: row["joint_position_rad"]
            for row in baseline
            if row["episode"] == 0 and np.isclose(row["t_ms"], final_ms)
        }
        for episode in episodes[1:]:
            effects = {}
            for index in episode["drive_actuators"]:
                row = next(
                    row
                    for row in reversed(baseline)
                    if row["episode"] == episode["episode"] and row["actuator_index"] == index
                )
                effects[str(index)] = row["joint_position_rad"] - baseline_positions[index]
            episode["joint_effects_vs_neutral_rad"] = effects
            if len(effects) == 1:
                episode["joint_effect_vs_neutral_rad"] = next(iter(effects.values()))
            episode["root_z_effect_vs_neutral_mm"] = (
                episode["final_root_z_mm"] - episodes[0]["final_root_z_mm"]
            )
    report = {
        "schema": 1,
        "case": case,
        "execution_mode": (
            "PASSIVE_PHYSICS"
            if case == "passive_drop"
            else "REFERENCE_CONTROLLED"
            if any(drives)
            else "NEUTRAL_POSITION_HOLD"
        ),
        "cns_simulated": False,
        "body_fingerprint": fingerprint,
        "actuator_count": int(model.nu),
        "tested_actuator_count": sum(len(drive) for drive in drives),
        "duration_ms_per_episode": config["duration_ms"],
        "episodes": episodes,
        "finite_state": True,
        "mujoco_warning_count": 0,
        "ground_contact_rows": len(tables["contacts"]),
        "measurably_moved_actuators": sum(
            abs(effect) > 1e-6
            for episode in episodes[1:]
            for effect in episode.get("joint_effects_vs_neutral_rad", {}).values()
        ),
        "root_is_free": True,
        "actuation_disabled": case == "passive_drop",
        "note": "Controlled actuator probes are physical tests, not CNS drive or walking.",
    }
    with _new_output(output) as stage:
        _json(stage / "physical_units.json", units)
        _json(stage / "report.json", report)
        _json(
            stage / "provenance.json",
            {
                "schema": 1,
                "profile": {k: v for k, v in config.items() if k != "profile_sha256"},
                "profile_sha256": config["profile_sha256"],
                "body_fingerprint": fingerprint,
                "flygym_builder": "malecns_sim.simulation.fly.build_fly",
                "scientific_mapping": None,
                "neural_model": None,
            },
        )
        for name, rows in tables.items():
            pd.DataFrame(rows).to_parquet(stage / f"{name}_states.parquet", index=False)
        np.savez_compressed(
            stage / "replay.npz", **{key: np.asarray(value) for key, value in replay.items()}
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    report = run(args.case, args.output, args.profile)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "case",
                    "root_is_free",
                    "tested_actuator_count",
                    "ground_contact_rows",
                    "mujoco_warning_count",
                )
            },
            indent=2,
        )
    )
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
