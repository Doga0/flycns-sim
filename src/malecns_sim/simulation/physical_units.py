"""Audit compiled MuJoCo quantities without assigning unsupported SI mass units."""

import mujoco
import numpy as np


def audit_units(model: mujoco.MjModel) -> dict:
    if model.njnt == 0 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a compiled free-root fly")
    if model.nu != 42:
        raise ValueError(f"Expected 42 leg actuators, found {model.nu}")
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    if ground < 0 or model.geom_type[ground] != mujoco.mjtGeom.mjGEOM_PLANE:
        raise ValueError("Compiled FlatGroundWorld plane is missing")
    lengths = np.asarray(model.geom_size, dtype=float)
    masses = np.asarray(model.body_mass, dtype=float)
    inertias = np.asarray(model.body_inertia, dtype=float)
    neutral_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "neutral")
    if neutral_id < 0:
        raise ValueError("Compiled neutral keyframe is missing")
    actuators = []
    for index in range(model.nu):
        joint_id = int(model.actuator_trnid[index, 0])
        if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Actuator {index} has no hinge correspondence")
        actuators.append(
            {
                "index": index,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index),
                "joint_id": joint_id,
                "joint_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id),
                "joint_qpos_address": int(model.jnt_qposadr[joint_id]),
                "joint_dof_address": int(model.jnt_dofadr[joint_id]),
                "neutral_target_rad": float(model.key_ctrl[neutral_id, index]),
                "control_limited": bool(model.actuator_ctrllimited[index]),
                "control_range_rad": model.actuator_ctrlrange[index].tolist(),
                "joint_limited": bool(model.jnt_limited[joint_id]),
                "joint_range_rad": model.jnt_range[joint_id].tolist(),
                "gain_model_units": float(model.actuator_gainprm[index, 0]),
            }
        )
    if len({row["name"] for row in actuators}) != model.nu:
        raise ValueError("Actuator names are not unique")
    return {
        "schema": 1,
        "model_convention": {
            "length": "mm (FlyGym FlyBody source convention)",
            "time": "s (MuJoCo timestep and dynamics)",
            "mass": "model mass units; SI conversion not established by this audit",
            "force": "model mass unit * mm / s^2",
            "torque": "model mass unit * mm^2 / s^2",
            "source": "flygym.compose.fly.flybody.FlyBody.SCALE and compiled MjModel",
            "si_force_conversion": None,
            "si_torque_conversion": None,
        },
        "compiled": {
            "root_joint_type": "free",
            "root_translation_dof": 3,
            "root_rotation_dof": 3,
            "timestep_s": float(model.opt.timestep),
            "gravity_model_mm_s2": model.opt.gravity.tolist(),
            "total_body_mass_model_units": float(masses.sum()),
            "positive_body_mass_count": int(np.count_nonzero(masses > 0)),
            "body_mass_range_model_units": [float(masses.min()), float(masses.max())],
            "body_inertia_range_model_units": [float(inertias.min()), float(inertias.max())],
            "geom_size_range_mm": [float(lengths.min()), float(lengths.max())],
            "actuator_count": int(model.nu),
            "actuator_gain_range_model_units": [
                float(model.actuator_gainprm[:, 0].min()),
                float(model.actuator_gainprm[:, 0].max()),
            ],
            "joint_damping_range_model_units": [
                float(model.dof_damping.min()),
                float(model.dof_damping.max()),
            ],
            "ground_friction": model.geom_friction[ground].tolist(),
            "explicit_pair_friction_range_model": [
                model.pair_friction.min(axis=0).tolist(),
                model.pair_friction.max(axis=0).tolist(),
            ],
            "ground_geom_id": int(ground),
            "contact_pair_count": int(model.npair),
            "site_transmission_actuator_count": int(
                np.count_nonzero(model.actuator_trntype == mujoco.mjtTrn.mjTRN_SITE)
            ),
            "adhesion_mechanism_audited": False,
        },
        "actuator_correspondence": actuators,
        "interpretation": (
            "Length and gravity are consistent with mm/s^2. Mass-to-SI is unresolved; "
            "legacy 20 N.m load values are not transferred to this profile. "
            "Actuator gain, damping and friction are measured model parameters, "
            "not physiological calibration."
        ),
    }
