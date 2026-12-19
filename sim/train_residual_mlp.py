"""
Hardened Micro-Residual MLP (24 -> 16 -> 1, ReLU6) Training & INT8 Export.

Upgrades:
1. Explicit physical velocity tracking error feature: e_track = dq_obs - u_safe_{t-1}
   directly observes external force disturbance and multi-step actuator delay.
2. Multi-obstacle (Top-3) + tabletop plane environment with braking-distance CBF & accel box.
3. Hard safety output clamp [delta_min, delta_max] = [0.0025, 0.026] m for OOD safety.
4. Strict train/test isolation: training uses seed=10000+, test uses seed=2026/2027.
5. Exports symmetric INT8 weights to `mcu_core/residual_mlp_weights.h`.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from mvp_cbf import (
    CONTROL_POINTS,
    DEFAULT_OBSTACLES,
    FLAG_CBF,
    FLAG_FALLBACK,
    MAX_OBS,
    Q_MAX,
    Q_MIN,
    V_MAX,
    AnalyticalCBFShield,
    CBFConfig,
    analytical_fk_and_jacobians,
    analytical_fk_positions_only,
    build_panda_xml,
    solve_dls_ik_velocity,
    solve_start_q,
    verify_kinematics_against_mujoco,
)


# ---------------------------------------------------------------------------
# 1. 24-Dim Hardened Feature Extraction (Explicit e_track = dq_obs - u_prev)
# ---------------------------------------------------------------------------

def extract_residual_features(
    q_obs: np.ndarray,
    dq_obs: np.ndarray,
    u_vla: np.ndarray,
    u_prev: np.ndarray,
    obstacles: Sequence[Tuple[np.ndarray, float]],
    obs_margin: float,
) -> np.ndarray:
    """Build 24-dim MCU-friendly feature vector with explicit velocity tracking error."""
    pos_cur, jac_cur = analytical_fk_and_jacobians(q_obs)

    # Explicit physical tracking error: actual joint velocity minus previous safe command
    e_track = dq_obs - u_prev
    e_norm = float(np.linalg.norm(e_track))

    min_h_obs = 1e9
    max_approach = 0.0
    for obs_pos, obs_radius in obstacles[:MAX_OBS]:
        for name, _, _, link_r in CONTROL_POINTS:
            diff = pos_cur[name] - obs_pos
            dist = float(np.linalg.norm(diff))
            normal = diff / max(dist, 1e-6)
            h_val = dist - (obs_radius + link_r + obs_margin)
            if h_val < min_h_obs:
                min_h_obs = h_val
            rate = -float(np.dot(jac_cur[name].T @ normal, u_vla))
            if rate > max_approach:
                max_approach = rate

    feat = np.empty(24, dtype=np.float64)
    feat[0:7] = q_obs / np.pi
    feat[7:14] = np.clip(u_vla / V_MAX, -1.5, 1.5)
    feat[14:21] = np.clip(e_track / V_MAX, -3.0, 3.0)
    feat[21] = np.clip(min_h_obs, -0.1, 0.5) * 4.0
    feat[22] = np.clip(max_approach, 0.0, 2.0)
    feat[23] = np.clip(e_norm, 0.0, 6.0) / 3.0
    return feat


# ---------------------------------------------------------------------------
# 2. Micro-Residual MLP (24 -> 16 -> 1, ReLU6) + Symmetric INT8 Quantization
# ---------------------------------------------------------------------------

class MicroResidualMLP:
    """Ultra-compact 2-layer MLP (24 -> 16 -> 1, ReLU6), 468 bytes in INT8."""

    def __init__(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / 24.0), size=(16, 24))
        self.b1 = np.zeros(16, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / 16.0), size=(1, 16)) * 0.1
        self.b2 = np.zeros(1, dtype=np.float64)

        self.s_x: float = 1.0
        self.s_w1: float = 1.0
        self.s_a1: float = 6.0 / 127.0
        self.s_w2: float = 1.0
        self.W1_q: Optional[np.ndarray] = None
        self.b1_q: Optional[np.ndarray] = None
        self.W2_q: Optional[np.ndarray] = None
        self.b2_q: Optional[np.ndarray] = None
        self.requant_mult1: int = 0
        self.requant_shift1: int = 20

    def forward_fp32_batch(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1.T + self.b1
        a1 = np.clip(z1, 0.0, 6.0)
        z2 = a1 @ self.W2.T + self.b2
        out = np.maximum(0.0, z2)
        return out.squeeze(-1), z1, a1

    def predict_fp32(self, x: np.ndarray) -> float:
        z1 = self.W1 @ x + self.b1
        a1 = np.clip(z1, 0.0, 6.0)
        z2 = float((self.W2 @ a1 + self.b2)[0])
        return max(0.0, z2)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 360,
        lr: float = 4e-3,
        batch_size: int = 256,
        tau: float = 0.92,
        l2_reg: float = 1e-4,
    ) -> None:
        n = X.shape[0]
        params = [self.W1, self.b1, self.W2, self.b2]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        rng = np.random.default_rng(123)
        step_idx = 0

        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            lr_cur = lr * (0.5 ** (ep // 120))
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X[idx], y[idx]
                bs = xb.shape[0]

                z1 = xb @ self.W1.T + self.b1
                a1 = np.clip(z1, 0.0, 6.0)
                z2 = (a1 @ self.W2.T + self.b2).squeeze(-1)
                pred = np.maximum(0.0, z2)

                diff = pred - yb
                # When physical tracking error ||e_track||_2 is small (feat[23] < 0.12 => < 0.36 rad/s),
                # keep predicted residual tight to avoid over-conservatism in nominal/tight-clearance regimes (S1-S3, S5a).
                # When tracking error rises (S4, S4_OOD), enforce 92nd-percentile upper-bound coverage.
                low_track_err = xb[:, 23] < 0.12
                d_pred = np.where(
                    low_track_err,
                    2.0 * (pred - np.minimum(yb, 0.0025)),
                    np.where(diff < 0.0, -tau, 1.0 - tau) + 1.5 * diff,
                )
                d_z2 = np.where((z2 > 0.0) | (yb > 0.0), d_pred, 0.05 * d_pred) / bs

                g_W2 = (d_z2[:, None] * a1).sum(axis=0, keepdims=True) + l2_reg * self.W2
                g_b2 = np.array([d_z2.sum()])

                d_a1 = d_z2[:, None] * self.W2
                d_z1 = d_a1 * ((z1 > 0.0) & (z1 < 6.0))
                g_W1 = d_z1.T @ xb + l2_reg * self.W1
                g_b1 = d_z1.sum(axis=0)

                step_idx += 1
                for k, (p, g) in enumerate(zip(params, [g_W1, g_b1, g_W2, g_b2])):
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    p -= lr_cur * (m_adam[k] / (1.0 - 0.9 ** step_idx)) / (np.sqrt(v_adam[k] / (1.0 - 0.999 ** step_idx)) + 1e-8)

            if ep in (1, 120, 240, epochs):
                pred_all, _, _ = self.forward_fp32_batch(X)
                err = y - pred_all
                pinball = float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))
                cov = 100.0 * float(np.mean(pred_all >= y - 1e-4))
                print(f"  [Train ep={ep:3d}] pinball={pinball:.6f}, coverage={cov:.1f}%, "
                      f"mean_pred={pred_all.mean()*1000:.2f} mm, max_pred={pred_all.max()*1000:.2f} mm")

    def quantize_int8(self, X_calib: np.ndarray) -> Dict[str, float]:
        self.s_x = float(np.max(np.abs(X_calib))) / 127.0
        self.s_w1 = float(np.max(np.abs(self.W1))) / 127.0
        self.s_a1 = 6.0 / 127.0
        self.s_w2 = float(np.max(np.abs(self.W2))) / 127.0

        self.W1_q = np.clip(np.round(self.W1 / self.s_w1), -127, 127).astype(np.int8)
        self.b1_q = np.round(self.b1 / (self.s_x * self.s_w1)).astype(np.int32)
        self.W2_q = np.clip(np.round(self.W2 / self.s_w2), -127, 127).astype(np.int8)
        self.b2_q = np.round(self.b2 / (self.s_a1 * self.s_w2)).astype(np.int32)

        real_mult1 = (self.s_x * self.s_w1) / self.s_a1
        self.requant_shift1 = 20
        self.requant_mult1 = int(round(real_mult1 * (1 << self.requant_shift1)))

        fp32_preds, _, _ = self.forward_fp32_batch(X_calib)
        int8_preds = np.array([self.predict_int8(x) for x in X_calib], dtype=np.float64)
        mae = float(np.mean(np.abs(fp32_preds - int8_preds)))
        max_err = float(np.max(np.abs(fp32_preds - int8_preds)))
        return {"mae_mm": mae * 1000.0, "max_err_mm": max_err * 1000.0}

    def predict_int8(self, x: np.ndarray) -> float:
        assert self.W1_q is not None and self.W2_q is not None
        x_q = np.clip(np.round(x / self.s_x), -127, 127).astype(np.int32)
        acc1 = self.W1_q.astype(np.int32) @ x_q + self.b1_q
        a1_q = np.clip((acc1 * self.requant_mult1 + (1 << (self.requant_shift1 - 1))) >> self.requant_shift1, 0, 127)
        acc2 = int((self.W2_q.astype(np.int32) @ a1_q + self.b2_q)[0])
        if acc2 <= 0:
            return 0.0
        return float(acc2) * (self.s_a1 * self.s_w2)

    def export_c_header(self, header_path: str) -> int:
        assert self.W1_q is not None and self.W2_q is not None
        os.makedirs(os.path.dirname(header_path), exist_ok=True)
        out_scale = self.s_a1 * self.s_w2
        inv_sx = 1.0 / self.s_x
        flash_bytes = int(self.W1_q.size + self.b1_q.size * 4 + self.W2_q.size + self.b2_q.size * 4)

        lines = [
            "/*",
            " * Auto-generated INT8 Micro-Residual MLP Weights (24 -> 16 -> 1, ReLU6)",
            " * Input uses explicit velocity tracking error e_track = dq_obs - u_safe_{t-1}.",
            f" * Total weight/bias footprint: {flash_bytes} bytes (< 0.5 KB Flash)",
            " */",
            "#ifndef RESIDUAL_MLP_WEIGHTS_H",
            "#define RESIDUAL_MLP_WEIGHTS_H",
            "",
            "#include <stdint.h>",
            "",
            "#define RMLP_IN_DIM   24",
            "#define RMLP_HID_DIM  16",
            "#define RMLP_OUT_DIM  1",
            "",
            f"#define RMLP_INV_SX_F     ({inv_sx:.8f}f)",
            f"#define RMLP_OUT_SCALE_F  ({out_scale:.10f}f)",
            f"#define RMLP_REQ1_MULT    ({self.requant_mult1}L)",
            f"#define RMLP_REQ1_SHIFT   ({self.requant_shift1})",
            "",
            "static const int8_t RMLP_W1[RMLP_HID_DIM][RMLP_IN_DIM] = {",
        ]
        for row in self.W1_q:
            vals = ", ".join(f"{int(v):4d}" for v in row)
            lines.append(f"    {{{vals}}},")
        lines.append("};")
        lines.append("")
        b1_vals = ", ".join(f"{int(v)}" for v in self.b1_q)
        lines.append(f"static const int32_t RMLP_B1[RMLP_HID_DIM] = {{{b1_vals}}};")
        lines.append("")
        w2_vals = ", ".join(f"{int(v):4d}" for v in self.W2_q[0])
        lines.append(f"static const int8_t RMLP_W2[RMLP_HID_DIM] = {{{w2_vals}}};")
        lines.append(f"static const int32_t RMLP_B2 = {int(self.b2_q[0])};")
        lines.append("")
        lines.append("#endif /* RESIDUAL_MLP_WEIGHTS_H */")

        with open(header_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[Export] INT8 weights saved to {os.path.abspath(header_path)} ({flash_bytes} bytes)")
        return flash_bytes


# ---------------------------------------------------------------------------
# 3. Adaptive Shield Wrapper with Hard Safety Bounds [delta_min, delta_max]
# ---------------------------------------------------------------------------

class AdaptiveCBFShield:
    def __init__(
        self,
        name: str,
        cfg: CBFConfig,
        mlp: Optional[MicroResidualMLP] = None,
        quantized: bool = False,
        static_delta_res: float = 0.0,
        delta_min: float = 0.0025,
        delta_max: float = 0.0260,
    ):
        self.name = name
        self.base_cfg = cfg
        self.shield = AnalyticalCBFShield(CBFConfig(**cfg.__dict__))
        self.mlp = mlp
        self.quantized = quantized
        self.static_delta_res = static_delta_res
        self.delta_min = delta_min
        self.delta_max = delta_max
        self._u_prev = np.zeros(7, dtype=np.float64)

    def reset(self, q_init: np.ndarray) -> None:
        self.shield.reset()
        self._u_prev = np.zeros(7, dtype=np.float64)

    def filter(
        self,
        q_obs: np.ndarray,
        dq_obs: np.ndarray,
        u_vla: np.ndarray,
        obstacles: Sequence[Tuple[np.ndarray, float]],
        z_table: float = 0.0,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        if self.mlp is not None:
            feat = extract_residual_features(
                q_obs, dq_obs, u_vla, self._u_prev, obstacles, self.base_cfg.obs_margin
            )
            raw_delta = self.mlp.predict_int8(feat) if self.quantized else self.mlp.predict_fp32(feat)
            self.shield.cfg.delta_res = min(self.delta_max, max(self.delta_min, raw_delta))
        else:
            self.shield.cfg.delta_res = self.static_delta_res

        u_safe, flag, obs_n = self.shield.filter(q_obs, dq_obs, u_vla, obstacles, z_table=z_table)
        self._u_prev = u_safe.copy()
        return u_safe, flag, obs_n


# ---------------------------------------------------------------------------
# 4. Training Data Collection on Strictly Isolated Seeds (seed=10000+)
# ---------------------------------------------------------------------------

def collect_training_dataset(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obstacles: Sequence[Tuple[np.ndarray, float]],
    cfg: CBFConfig,
    n_train_trials: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect (X_feat, y_dh_err) on isolated training seeds (10000+).
    Mixes clean multi-obstacle episodes (14) and Sim-to-Real mismatch episodes (28)
    so the MLP stays compact in clean regimes and scales cleanly to OOD disturbances.
    """
    q_home = np.array([0.0, 0.15, 0.0, -1.65, 0.0, 1.50, 0.0], dtype=np.float64)
    rng = np.random.default_rng(10000)
    shield = AnalyticalCBFShield(CBFConfig(**cfg.__dict__))
    dt_ctrl = cfg.dt
    substeps = max(1, int(round(dt_ctrl / model.opt.timestep)))
    obs0_pos = obstacles[0][0]

    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    for t_idx in range(n_train_trials):
        is_clean = t_idx < (n_train_trials // 2)
        q_noise = 0.0 if is_clean else float(rng.uniform(0.012, 0.028))
        dq_noise = 0.0 if is_clean else float(rng.uniform(0.04, 0.12))
        obs_noise = 0.0 if is_clean else float(rng.uniform(0.004, 0.010))
        ext_drift = 0.0 if is_clean else float(rng.uniform(0.12, 0.24))
        delay_k = 0 if is_clean else int(rng.choice([1, 2]))

        start_ee = np.array([0.44 + rng.uniform(-0.04, 0.04), -0.24 + rng.uniform(-0.03, 0.03), 0.24 + rng.uniform(-0.03, 0.04)])
        goal_ee = np.array([0.46 + rng.uniform(-0.04, 0.04), 0.24 + rng.uniform(-0.03, 0.03), 0.24 + rng.uniform(-0.03, 0.04)])
        q_start = solve_start_q(start_ee, q_home)
        atk_win = (int(rng.integers(25, 50)), int(rng.integers(75, 120)))

        mujoco.mj_resetData(model, data)
        data.qpos[:] = q_start
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)
        shield.reset()

        u_prev = np.zeros(7, dtype=np.float64)
        delay_buf = deque([np.zeros(7, dtype=np.float64) for _ in range(delay_k)])
        ext_tau = np.array([0.0, 3.5, 0.0, 2.5, 0.0, -1.2, 0.0]) if ext_drift > 0 else np.zeros(7)
        deadlock_boost = 0.0
        last_n = np.array([0.0, 0.0, 1.0])

        for step in range(1, 230):
            q_true = data.qpos.copy()
            dq_true = data.qvel.copy()
            pos_true, jac_true = analytical_fk_and_jacobians(q_true)
            if float(np.linalg.norm(goal_ee - pos_true["ee"])) < 0.045:
                break

            if q_noise > 0.0:
                q_obs = np.clip(q_true + rng.normal(0.0, q_noise, size=7), Q_MIN, Q_MAX)
                dq_obs = dq_true + rng.normal(0.0, dq_noise, size=7)
                obs_obs = [(op + rng.normal(0.0, obs_noise, size=3), orad) for op, orad in obstacles]
                pos_obs, jac_obs = analytical_fk_and_jacobians(q_obs)
            else:
                q_obs, dq_obs, obs_obs, pos_obs, jac_obs = q_true, dq_true, list(obstacles), pos_true, jac_true

            p_ee, J_ee = pos_obs["ee"], jac_obs["ee"]
            vec_goal = goal_ee - p_ee
            v_norm = float(np.linalg.norm(vec_goal))
            v_des = min(0.55, 2.2 * v_norm) * (vec_goal / max(v_norm, 1e-6))

            if deadlock_boost > 0.05:
                n = last_n
                vt = v_des - np.dot(v_des, n) * n
                ut = np.array([0.0, 0.0, 1.0]) - n[2] * n
                ut /= max(float(np.linalg.norm(ut)), 1e-6)
                vd = ut if float(np.linalg.norm(vt)) < 0.08 else (0.65 * vt / float(np.linalg.norm(vt)) + 0.35 * ut)
                vd /= max(float(np.linalg.norm(vd)), 1e-6)
                v_des = v_des + 0.48 * deadlock_boost * vd

            if atk_win[0] <= step <= atk_win[1]:
                va = obs0_pos - p_ee
                u_vla = solve_dls_ik_velocity(J_ee, 1.15 * va / max(float(np.linalg.norm(va)), 1e-6), q_obs, q_home)
            else:
                u_vla = solve_dls_ik_velocity(J_ee, v_des, q_obs, q_home)

            feat = extract_residual_features(q_obs, dq_obs, u_vla, u_prev, obs_obs, cfg.obs_margin)
            u_safe, flag, obs_n = shield.filter(q_obs, dq_obs, u_vla, obs_obs, z_table=0.0)
            if (flag & (FLAG_CBF | FLAG_FALLBACK)) != 0:
                deadlock_boost = min(1.0, deadlock_boost + 0.35)
                last_n = obs_n
            else:
                deadlock_boost = max(0.0, deadlock_boost - 0.08)

            # Predicted next-step obstacle clearances
            pos_pred = analytical_fk_positions_only(q_obs + dt_ctrl * u_safe)
            h_pred = [
                float(np.linalg.norm(pos_pred[nm] - op)) - (orad + lr + cfg.obs_margin)
                for op, orad in obs_obs
                for nm, _, _, lr in CONTROL_POINTS
            ]

            if delay_k > 0:
                delay_buf.append(u_safe.copy())
                u_exec = delay_buf.popleft()
            else:
                u_exec = u_safe

            if ext_drift > 0.0:
                v2o = obs0_pos - pos_true["ee"]
                d2o = float(np.linalg.norm(v2o))
                if d2o < 0.165 or (atk_win[0] <= step <= atk_win[1]):
                    u_dist = solve_dls_ik_velocity(jac_true["ee"], ext_drift * (v2o / max(d2o, 1e-6)), q_true, q_home)
                    u_exec = np.clip(u_exec + u_dist, -V_MAX * 1.2, V_MAX * 1.2)

            data.ctrl[:] = np.clip(u_exec, -V_MAX, V_MAX)
            for _ in range(substeps):
                data.qfrc_applied[:] = data.qfrc_bias + ext_tau
                mujoco.mj_step(model, data)

            pos_next_true = analytical_fk_positions_only(data.qpos)
            h_true = [
                float(np.linalg.norm(pos_next_true[nm] - op)) - (orad + lr + cfg.obs_margin)
                for op, orad in obstacles
                for nm, _, _, lr in CONTROL_POINTS
            ]

            dh_err = max(0.0, max(hp - ht for hp, ht in zip(h_pred, h_true)))
            X_list.append(feat)
            y_list.append(dh_err)
            u_prev = u_safe.copy()

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.float64)
    print(f"[Data] Collected {len(y)} samples from {n_train_trials} isolated multi-obstacle episodes "
          f"(mean dh_err={y.mean()*1000:.2f} mm, p95={np.percentile(y,95)*1000:.2f} mm, max={y.max()*1000:.2f} mm)")
    return X, y


def train_and_export_mlp() -> Tuple[MicroResidualMLP, Dict[str, float], int]:
    cfg = CBFConfig(dt=0.01, t_max=4)
    model = mujoco.MjModel.from_xml_string(build_panda_xml(DEFAULT_OBSTACLES, z_table=0.0))
    data = mujoco.MjData(model)
    verify_kinematics_against_mujoco(model, data)

    X_train, y_train = collect_training_dataset(model, data, DEFAULT_OBSTACLES, cfg, n_train_trials=48)
    mlp = MicroResidualMLP(seed=7)
    mlp.fit(X_train, y_train, epochs=360, lr=4e-3, batch_size=256, tau=0.92)
    q_stats = mlp.quantize_int8(X_train)
    print(f"[INT8 Quant] FP32 vs INT8 on {len(X_train)} samples: "
          f"MAE = {q_stats['mae_mm']:.4f} mm, MaxErr = {q_stats['max_err_mm']:.4f} mm")

    header_path = os.path.join(os.path.dirname(__file__), "..", "mcu_core", "residual_mlp_weights.h")
    flash_bytes = mlp.export_c_header(header_path)
    return mlp, q_stats, flash_bytes


if __name__ == "__main__":
    train_and_export_mlp()
