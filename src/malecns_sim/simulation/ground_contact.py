"""Read ground-only contacts and six distal-leg state channels from MuJoCo."""

import mujoco
import numpy as np

LEGS = ("lf", "lm", "lh", "rf", "rm", "rh")


def ground_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict]:
    ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    if ground < 0:
        raise ValueError("Ground plane geom is missing")
    rows = []
    for index in range(data.ncon):
        contact = data.contact[index]
        if ground not in (int(contact.geom1), int(contact.geom2)):
            continue
        fly_geom = int(contact.geom2 if contact.geom1 == ground else contact.geom1)
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, fly_geom)
        leg = next((leg for leg in LEGS if name.startswith(f"fly/{leg}_")), None)
        if leg is None:
            continue  # Thorax/head/abdomen contact is not foot support.
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        rows.append(
            {
                "t_ms": float(data.time * 1000),
                "leg": leg.upper(),
                "geom": name,
                "geom1": int(contact.geom1),
                "geom2": int(contact.geom2),
                "position_x_mm": float(contact.pos[0]),
                "position_y_mm": float(contact.pos[1]),
                "position_z_mm": float(contact.pos[2]),
                "normal_x": float(contact.frame[0]),
                "normal_y": float(contact.frame[1]),
                "normal_z": float(contact.frame[2]),
                "normal_force_model": float(abs(force[0])),
                "tangent_force_model": float(np.linalg.norm(force[1:3])),
                "force_on_geom2_normal_model": float(force[0]),
            }
        )
    return rows


def foot_states(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict]:
    rows = []
    for leg in LEGS:
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fly/{leg}_tarsus5")
        if geom < 0:
            raise ValueError(f"Distal tarsus geom missing: {leg}")
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
        rows.append(
            {
                "t_ms": float(data.time * 1000),
                "leg": leg.upper(),
                "distal_geom": f"fly/{leg}_tarsus5",
                "distal_geom_center_height_mm": float(data.geom_xpos[geom, 2]),
                "distal_geom_center_velocity_x_mm_s": float(velocity[3]),
                "distal_geom_center_velocity_y_mm_s": float(velocity[4]),
                "distal_geom_center_velocity_z_mm_s": float(velocity[5]),
            }
        )
    return rows
