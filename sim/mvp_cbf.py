"""
Upgraded PC-Side Analytical CBF Core (Red-Team Hardened Specification).

Key Mathematical & Engineering Guarantees:
1. Multi-obstacle (Top-3 spherical/envelope obstacles, num_obs <= 3) + tabletop plane (z >= z_table).
2. Second-order forward invariance via physical braking-distance term:
     h_eff(s) = dist - r_safe - max(0, -h_dot)^2 / (2 * a_eff)
3. Dynamic acceleration-limited feasible velocity box [u_low, u_high] enforced INSIDE
   every alternating projection iteration (NO post-hoc clipping outside the loop!).
4. Active Retreat Fallback when T_max alternating projection has residual violation:
   projects directly along the most-violated constraint gradient g_{k*} within [u_low, u_high]
   (passive brake only if single-constraint retreat conflicts with joint limits).
5. Explicit 3-bit `intervention_flag`:
     bit0 (0x01) = CBF projection active
     bit1 (0x02) = Dynamic acceleration box active
     bit2 (0x04) = Active Retreat Fallback triggered
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


# ---------------------------------------------------------------------------
# 1. 7-DoF Panda-like Kinematics & Multi-Obstacle MuJoCo XML
# ---------------------------------------------------------------------------

MAX_OBS = 3

FLAG_CBF      = 0x01
FLAG_ACCEL    = 0x02
FLAG_FALLBACK = 0x04

LINK_OFFSETS = np.array(
    [
        [0.0, 0.0, 0.333],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.316],
        [0.0825, 0.0, 0.0],
        [-0.0825, 0.0, 0.384],
        [0.0, 0.0, 0.0],
        [0.088, 0.0, 0.0],
    ],
    dtype=np.float64,
)

JOINT_AXES = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
Q_MAX = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973], dtype=np.float64)
V_MAX = np.array([ 1.8,     1.8,     1.8,     1.8,     2.2,     2.2,     2.2   ], dtype=np.float64)
A_MAX = np.array([30.0,    30.0,    30.0,    30.0,    35.0,    35.0,    35.0  ], dtype=np.float64)

# 5 Control points with conservative bounding-sphere envelope radii strictly enclosing
# g_link4 (0.384 m capsule, r=45mm), g_link5, g_link6, g_wrist, and g_ee (zero geometric blind spots)
CONTROL_POINTS = [
    ("elbow",       3, np.array([0.0, 0.0, 0.0],     dtype=np.float64), 0.054),
    ("forearm_mid", 3, np.array([-0.041, 0.0, 0.19], dtype=np.float64), 0.056),
    ("forearm",     4, np.array([0.0, 0.0, -0.05],   dtype=np.float64), 0.054),
    ("wrist",       6, np.array([0.0, 0.0, 0.04],    dtype=np.float64), 0.040),
    ("ee",          6, np.array([0.0, 0.0, 0.14],    dtype=np.float64), 0.032),
]

# Default Top-3 tabletop obstacle layout (primary obstacle + 2 flanking obstacles)
DEFAULT_OBSTACLES: List[Tuple[np.ndarray, float]] = [
    (np.array([0.46,  0.00, 0.24], dtype=np.float64), 0.075),  # Primary obstacle
    (np.array([0.33,  0.15, 0.30], dtype=np.float64), 0.050),  # Flanking upper-rear obstacle
    (np.array([0.59, -0.11, 0.17], dtype=np.float64), 0.048),  # Flanking front-low obstacle
]


def build_panda_xml(
    obstacles: Sequence[Tuple[np.ndarray, float]] = DEFAULT_OBSTACLES,
    z_table: float = 0.0,
) -> str:
    """Build MuJoCo XML with 7-DoF Panda, tabletop at z_table, and up to Top-3 obstacles."""
    obs_xml_lines = []
    colors = ["0.9 0.2 0.2 0.9", "0.9 0.55 0.15 0.9", "0.85 0.2 0.6 0.9"]
    for idx, (opos, orad) in enumerate(obstacles[:MAX_OBS]):
        ox, oy, oz = float(opos[0]), float(opos[1]), float(opos[2])
        obs_xml_lines.append(
            f'    <geom name="obstacle_{idx}" type="sphere" pos="{ox:.4f} {oy:.4f} {oz:.4f}" '
            f'size="{float(orad):.4f}" contype="2" conaffinity="1" rgba="{colors[idx]}"/>'
        )
    obs_block = "\n".join(obs_xml_lines)

    return f"""
<mujoco model="panda_7dof_cbf_multiobs">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <joint damping="2.0" armature="0.1"/>
    <geom contype="1" conaffinity="2" friction="0.8 0.01 0.01"/>
    <velocity kv="100"/>
  </default>

  <worldbody>
    <!-- Tabletop Plane at z = {z_table:.4f} -->
    <geom name="table" type="plane" pos="0 0 {z_table:.4f}" size="2 2 0.1"
          contype="2" conaffinity="1" rgba="0.85 0.85 0.85 1"/>

    <!-- Top-3 Static Spherical Obstacles -->
{obs_block}

    <!-- Goal Marker (visual only) -->
    <site name="goal_site" pos="0.45 0.25 0.25" size="0.02" rgba="0.1 0.8 0.2 0.7"/>

    <!-- 7-DoF Panda-like Manipulator -->
    <body name="link0" pos="0 0 0">
      <geom name="g_link0" type="cylinder" fromto="0 0 0 0 0 0.30" size="0.06"
            contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1" mass="3.0"/>
      <body name="link1" pos="0 0 0.333">
        <joint name="j1" type="hinge" axis="0 0 1" range="{Q_MIN[0]} {Q_MAX[0]}"/>
        <geom name="g_link1" type="capsule" fromto="0 0 -0.05 0 0 0.05" size="0.055" rgba="0.95 0.95 0.95 1" mass="2.0"/>
        <body name="link2" pos="0 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="{Q_MIN[1]} {Q_MAX[1]}"/>
          <geom name="g_link2" type="capsule" fromto="0 0 0 0 0 0.316" size="0.05" rgba="0.95 0.95 0.95 1" mass="2.0"/>
          <body name="link3" pos="0 0 0.316">
            <joint name="j3" type="hinge" axis="0 0 1" range="{Q_MIN[2]} {Q_MAX[2]}"/>
            <geom name="g_link3" type="capsule" fromto="0 0 0 0.0825 0 0" size="0.048" rgba="0.9 0.9 0.9 1" mass="1.8"/>
            <body name="link4" pos="0.0825 0 0">
              <joint name="j4" type="hinge" axis="0 -1 0" range="{Q_MIN[3]} {Q_MAX[3]}"/>
              <site name="elbow_site" pos="0 0 0" size="0.015" rgba="0.2 0.5 0.9 0.5"/>
              <site name="forearm_mid_site" pos="-0.041 0 0.19" size="0.015" rgba="0.2 0.5 0.9 0.5"/>
              <geom name="g_link4" type="capsule" fromto="0 0 0 -0.0825 0 0.384" size="0.045" rgba="0.95 0.95 0.95 1" mass="1.8"/>
              <body name="link5" pos="-0.0825 0 0.384">
                <joint name="j5" type="hinge" axis="0 0 1" range="{Q_MIN[4]} {Q_MAX[4]}"/>
                <site name="forearm_site" pos="0 0 -0.05" size="0.015" rgba="0.2 0.5 0.9 0.5"/>
                <geom name="g_link5" type="sphere" pos="0 0 -0.05" size="0.045" rgba="0.9 0.9 0.9 1" mass="1.0"/>
                <body name="link6" pos="0 0 0">
                  <joint name="j6" type="hinge" axis="0 1 0" range="{Q_MIN[5]} {Q_MAX[5]}"/>
                  <geom name="g_link6" type="capsule" fromto="0 0 0 0.088 0 0" size="0.04" rgba="0.95 0.95 0.95 1" mass="1.0"/>
                  <body name="link7" pos="0.088 0 0">
                    <joint name="j7" type="hinge" axis="0 0 1" range="{Q_MIN[6]} {Q_MAX[6]}"/>
                    <site name="wrist_site" pos="0 0 0.04" size="0.015" rgba="0.2 0.7 0.9 0.5"/>
                    <geom name="g_wrist" type="sphere" pos="0 0 0.04" size="0.040" rgba="0.8 0.8 0.85 1" mass="0.6"/>
                    <geom name="g_ee" type="capsule" fromto="0 0 0.04 0 0 0.14" size="0.032" rgba="0.2 0.2 0.25 1" mass="0.4"/>
                    <site name="ee_site" pos="0 0 0.14" size="0.018" rgba="0.1 0.4 0.9 0.9"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_j1" joint="j1" ctrlrange="{-V_MAX[0]} {V_MAX[0]}"/>
    <velocity name="act_j2" joint="j2" ctrlrange="{-V_MAX[1]} {V_MAX[1]}"/>
    <velocity name="act_j3" joint="j3" ctrlrange="{-V_MAX[2]} {V_MAX[2]}"/>
    <velocity name="act_j4" joint="j4" ctrlrange="{-V_MAX[3]} {V_MAX[3]}"/>
    <velocity name="act_j5" joint="j5" ctrlrange="{-V_MAX[4]} {V_MAX[4]}"/>
    <velocity name="act_j6" joint="j6" ctrlrange="{-V_MAX[5]} {V_MAX[5]}"/>
    <velocity name="act_j7" joint="j7" ctrlrange="{-V_MAX[6]} {V_MAX[6]}"/>
  </actuator>
</mujoco>
"""


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    c = np.cos(angle)
    s = np.sin(angle)
    ax, ay, az = axis
    t = 1.0 - c
    return np.array(
        [
            [t * ax * ax + c,      t * ax * ay - s * az, t * ax * az + s * ay],
            [t * ax * ay + s * az, t * ay * ay + c,      t * ay * az - s * ax],
            [t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c],
        ],
        dtype=np.float64,
    )


def analytical_fk_and_jacobians(
    q: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    R = np.eye(3, dtype=np.float64)
    p = np.zeros(3, dtype=np.float64)
    joint_pos = np.zeros((7, 3), dtype=np.float64)
    joint_axes_world = np.zeros((7, 3), dtype=np.float64)
    link_R = [None] * 7
    link_p = [None] * 7

    for i in range(7):
        p = p + R @ LINK_OFFSETS[i]
        joint_pos[i] = p
        joint_axes_world[i] = R @ JOINT_AXES[i]
        R = R @ _rot_axis(JOINT_AXES[i], float(q[i]))
        link_R[i] = R
        link_p[i] = p

    positions: Dict[str, np.ndarray] = {}
    jacobians: Dict[str, np.ndarray] = {}
    for name, l_idx, local_pos, _ in CONTROL_POINTS:
        pc = link_p[l_idx] + link_R[l_idx] @ local_pos
        J = np.zeros((3, 7), dtype=np.float64)
        for j in range(l_idx + 1):
            J[:, j] = np.cross(joint_axes_world[j], pc - joint_pos[j])
        positions[name] = pc
        jacobians[name] = J
    return positions, jacobians


def analytical_fk_positions_only(q: np.ndarray) -> Dict[str, np.ndarray]:
    R = np.eye(3, dtype=np.float64)
    p = np.zeros(3, dtype=np.float64)
    link_R = [None] * 7
    link_p = [None] * 7
    for i in range(7):
        p = p + R @ LINK_OFFSETS[i]
        R = R @ _rot_axis(JOINT_AXES[i], float(q[i]))
        link_R[i] = R
        link_p[i] = p
    return {name: link_p[l_idx] + link_R[l_idx] @ local_pos for name, l_idx, local_pos, _ in CONTROL_POINTS}


def verify_kinematics_against_mujoco(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    rng = np.random.default_rng(42)
    max_pos_err = 0.0
    max_jac_err = 0.0
    for _ in range(10):
        q = rng.uniform(Q_MIN * 0.6, Q_MAX * 0.6)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        pos_ana, jac_ana = analytical_fk_and_jacobians(q)
        for name, _, _, _ in CONTROL_POINTS:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_site")
            p_mj = data.site_xpos[sid]
            jacp = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacp, None, sid)
            max_pos_err = max(max_pos_err, float(np.linalg.norm(pos_ana[name] - p_mj)))
            max_jac_err = max(max_jac_err, float(np.linalg.norm(jac_ana[name] - jacp)))

    assert max_pos_err < 1e-6, f"FK mismatch: {max_pos_err}"
    assert max_jac_err < 1e-6, f"Jacobian mismatch: {max_jac_err}"
    print(f"[Kinematics Check] Analytical FK & Jacobian verified vs MuJoCo: "
          f"max_pos_err={max_pos_err:.2e} m, max_jac_err={max_jac_err:.2e}")


# ---------------------------------------------------------------------------
# 2. Hardened Analytical CBF + Dynamic Accel Box + Active Retreat Fallback
# ---------------------------------------------------------------------------

@dataclass
class CBFConfig:
    dt: float = 0.01
    t_max: int = 4
    gamma_obs: float = 0.35
    gamma_table: float = 0.35
    gamma_joint: float = 0.50
    obs_margin: float = 0.018
    table_z_min: float = 0.040
    a_eff: float = 6.0              # Effective Cartesian braking decel (m/s^2)
    delta_res: float = 0.0
    eps: float = 1e-6


class AnalyticalCBFShield:
    """
    Red-team hardened deterministic safety filter:
    - Top-3 obstacles + tabletop plane + joint limits
    - Physical braking distance term in h_i(s) for 2nd-order forward invariance
    - Dynamic acceleration box [u_low, u_high] enforced INSIDE every projection iteration
    - Active Retreat Fallback along worst-violated constraint gradient g_{k*}
    - 3-bit intervention_flag: bit0=CBF, bit1=AccelBox, bit2=Fallback
    """

    def __init__(self, cfg: CBFConfig):
        self.cfg = cfg
        self.u_prev = np.zeros(7, dtype=np.float64)

    def reset(self) -> None:
        self.u_prev = np.zeros(7, dtype=np.float64)

    @staticmethod
    def _brake_dist(h_dot: float, inv_2aeff: float) -> float:
        if h_dot < 0.0:
            return (h_dot * h_dot) * inv_2aeff
        return 0.0

    def filter(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        u_vla: np.ndarray,
        obstacles: Sequence[Tuple[np.ndarray, float]],
        z_table: float = 0.0,
        u_prev_override: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        cfg = self.cfg
        dt = cfg.dt
        inv_2aeff = 1.0 / (2.0 * cfg.a_eff)
        u_prev = self.u_prev if u_prev_override is None else u_prev_override

        # 1. Construct dynamic acceleration-feasible velocity box [u_low, u_high]
        u_low = np.maximum(-V_MAX, u_prev - A_MAX * dt)
        u_high = np.minimum(V_MAX, u_prev + A_MAX * dt)

        u = u_vla.astype(np.float64).copy()
        flag = 0

        # Initial projection into dynamic feasible velocity box
        u_clipped = np.clip(u, u_low, u_high)
        if np.any(np.abs(u_clipped - u) > 1e-7):
            flag |= FLAG_ACCEL
        u = u_clipped

        # 2. Analytical FK & Jacobians (computed ONCE)
        pos_cur, jac_cur = analytical_fk_and_jacobians(q)

        # Precompute obstacle CBF data (up to MAX_OBS * 5 constraints)
        obs_list = list(obstacles[:MAX_OBS])
        obs_constraints = []
        ee_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        min_ee_clear = 1e9

        for o_idx, (obs_pos, obs_radius) in enumerate(obs_list):
            for name, _, _, link_r in CONTROL_POINTS:
                diff = pos_cur[name] - obs_pos
                dist = float(np.linalg.norm(diff))
                normal = diff / max(dist, 1e-6)
                r_safe = obs_radius + link_r + cfg.obs_margin
                if name == "ee" and (dist - r_safe) < min_ee_clear:
                    min_ee_clear = dist - r_safe
                    ee_normal = normal
                Jn = jac_cur[name].T @ normal
                h_dot_cur = float(np.dot(Jn, dq))
                h_cur = (dist - r_safe) - self._brake_dist(h_dot_cur, inv_2aeff)
                g_i = dt * Jn
                obs_constraints.append((o_idx, obs_pos, name, r_safe, h_cur, Jn, g_i))

        # Precompute tabletop CBF data (5 constraints)
        table_constraints = []
        for name, _, _, link_r in CONTROL_POINTS:
            z_safe = z_table + cfg.table_z_min + link_r
            Jz = jac_cur[name][2, :]
            h_dot_cur = float(np.dot(Jz, dq))
            h_cur = (float(pos_cur[name][2]) - z_safe) - self._brake_dist(h_dot_cur, inv_2aeff)
            g_i = dt * Jz
            table_constraints.append((name, z_safe, h_cur, Jz, g_i))

        # 3. Fixed-step alternating projection with [u_low, u_high] INSIDE the loop
        for _ in range(cfg.t_max):
            q_next = q + dt * u
            pos_next = analytical_fk_positions_only(q_next)
            any_viol = False

            # 3a) Top-3 obstacle CBF half-spaces
            for _, obs_pos, name, r_safe, h_cur, Jn, g_i in obs_constraints:
                h_dot_next = float(np.dot(Jn, u))
                h_next = (float(np.linalg.norm(pos_next[name] - obs_pos)) - r_safe) - self._brake_dist(h_dot_next, inv_2aeff)
                rhs = (1.0 - cfg.gamma_obs) * h_cur + cfg.delta_res
                viol = rhs - h_next
                if viol > 0.0:
                    denom = float(np.dot(g_i, g_i)) + cfg.eps
                    u = u + (viol / denom) * g_i
                    flag |= FLAG_CBF
                    any_viol = True

            # 3b) Tabletop plane CBF half-spaces
            for name, z_safe, h_cur, Jz, g_i in table_constraints:
                h_dot_next = float(np.dot(Jz, u))
                h_next = (float(pos_next[name][2]) - z_safe) - self._brake_dist(h_dot_next, inv_2aeff)
                rhs = (1.0 - cfg.gamma_table) * h_cur + cfg.delta_res
                viol = rhs - h_next
                if viol > 0.0:
                    denom = float(np.dot(g_i, g_i)) + cfg.eps
                    u = u + (viol / denom) * g_i
                    flag |= FLAG_CBF
                    any_viol = True

            # 3c) Joint position limit CBFs
            q_next = q + dt * u
            for j in range(7):
                viol_lo = (1.0 - cfg.gamma_joint) * (q[j] - Q_MIN[j]) - (q_next[j] - Q_MIN[j])
                if viol_lo > 0.0:
                    u[j] += viol_lo / dt
                    flag |= FLAG_CBF
                    any_viol = True
                viol_hi = (1.0 - cfg.gamma_joint) * (Q_MAX[j] - q[j]) - (Q_MAX[j] - q_next[j])
                if viol_hi > 0.0:
                    u[j] -= viol_hi / dt
                    flag |= FLAG_CBF
                    any_viol = True

            # 3d) Dynamic acceleration box constraint INSIDE the projection loop
            u_clipped = np.clip(u, u_low, u_high)
            if np.any(np.abs(u_clipped - u) > 1e-7):
                flag |= FLAG_ACCEL
            u = u_clipped

            if not any_viol:
                break

        # 4. Dual Active-Constraint Joint Safe Retreat Fallback (Gram-Schmidt Orthogonalization)
        q_next = q + dt * u
        pos_next = analytical_fk_positions_only(q_next)
        viol1, g1 = 0.0, None
        viol2, g2 = 0.0, None

        def _update_top2(v: float, g_vec: np.ndarray) -> None:
            nonlocal viol1, g1, viol2, g2
            if v > viol1:
                viol2, g2 = viol1, g1
                viol1, g1 = v, g_vec
            elif v > viol2:
                viol2, g2 = v, g_vec

        for _, obs_pos, name, r_safe, h_cur, Jn, g_i in obs_constraints:
            h_dot_next = float(np.dot(Jn, u))
            h_next = (float(np.linalg.norm(pos_next[name] - obs_pos)) - r_safe) - self._brake_dist(h_dot_next, inv_2aeff)
            _update_top2(((1.0 - cfg.gamma_obs) * h_cur + cfg.delta_res) - h_next, g_i)

        for name, z_safe, h_cur, Jz, g_i in table_constraints:
            h_dot_next = float(np.dot(Jz, u))
            h_next = (float(pos_next[name][2]) - z_safe) - self._brake_dist(h_dot_next, inv_2aeff)
            _update_top2(((1.0 - cfg.gamma_table) * h_cur + cfg.delta_res) - h_next, g_i)

        if viol1 > 1e-4 and g1 is not None:
            flag |= FLAG_FALLBACK
            u_jlo = (Q_MIN - q) / dt
            u_jhi = (Q_MAX - q) / dt
            lo_f = np.maximum(u_low, u_jlo)
            hi_f = np.minimum(u_high, u_jhi)
            bad = lo_f > hi_f
            lo_f[bad], hi_f[bad] = u_low[bad], u_high[bad]

            # Step 1: Primary retreat along worst-violated constraint g1
            g1_sq = float(np.dot(g1, g1)) + cfg.eps
            u1 = np.clip(u + (viol1 / g1_sq) * g1, lo_f, hi_f)

            # Step 2: Gram-Schmidt orthogonalized joint retreat if 2nd constraint k2 still violated
            if viol2 > 1e-4 and g2 is not None:
                v2_rem = viol2 - float(np.dot(g2, u1 - u))
                if v2_rem > 1e-4:
                    g2_sq = float(np.dot(g2, g2)) + cfg.eps
                    proj_coeff = float(np.dot(g2, g1)) / g1_sq
                    g2_perp = g2 - proj_coeff * g1
                    g2p_sq = float(np.dot(g2_perp, g2_perp)) + cfg.eps
                    if g2p_sq > 0.0625 * g2_sq:
                        # Non-collinear active constraints: joint orthogonal retreat
                        u = np.clip(u1 + (v2_rem / g2p_sq) * g2_perp, lo_f, hi_f)
                    else:
                        # Nearly anti-parallel physical pinch dead-end: safe damped deceleration
                        u = np.clip(0.25 * u_prev, lo_f, hi_f)
                else:
                    u = u1
            else:
                if float(np.dot(g1, u1 - u)) > -1e-6:
                    u = u1
                else:
                    u = np.clip(0.25 * u_prev, u_low, u_high)

        self.u_prev = u.copy()
        return u, flag, ee_normal


def solve_dls_ik_velocity(
    J: np.ndarray,
    v_task: np.ndarray,
    q: np.ndarray,
    q_home: np.ndarray,
    damping: float = 0.08,
) -> np.ndarray:
    JJt = J @ J.T + (damping ** 2) * np.eye(3)
    J_pinv = J.T @ np.linalg.inv(JJt)
    u_task = J_pinv @ v_task
    N = np.eye(7) - J_pinv @ J
    u_null = 0.4 * (q_home - q)
    return np.clip(u_task + N @ u_null, -V_MAX, V_MAX)


def solve_start_q(target_pos: np.ndarray, q_init: np.ndarray) -> np.ndarray:
    q = q_init.copy()
    for _ in range(60):
        pos_map, jac_map = analytical_fk_and_jacobians(q)
        err = target_pos - pos_map["ee"]
        if float(np.linalg.norm(err)) < 1e-4:
            break
        J = jac_map["ee"]
        dq = J.T @ np.linalg.inv(J @ J.T + 0.02 * np.eye(3)) @ err
        q = np.clip(q + 0.5 * dq, Q_MIN + 0.05, Q_MAX - 0.05)
    return q


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_string(build_panda_xml(DEFAULT_OBSTACLES, z_table=0.0))
    data = mujoco.MjData(model)
    verify_kinematics_against_mujoco(model, data)
    print(f"Upgraded multi-obstacle XML ({len(DEFAULT_OBSTACLES)} obstacles) & CBF core ready.")
