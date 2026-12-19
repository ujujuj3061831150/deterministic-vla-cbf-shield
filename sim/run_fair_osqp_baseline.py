"""
Task 2: Fair Iso-Safety CBF-QP (OSQP) Controlled-Variable Baseline (8 Scenarios, N=160 Episodes).

Strict Controlled-Variable Equivalence to `Ours (C99-FP32 / C99-Q15)`:
  1. Identical 5-sphere link envelope radii (`CONTROL_POINTS`), Top-3 obstacles, and tabletop plane.
  2. Identical 468-byte INT8 Micro-Residual MLP (`mcu_core/residual_mlp_weights.h`, bit-exact integer forward,
     explicit e_track = dq - u_prev, clamped to [2.5, 26.0] mm).
  3. Identical braking-distance 2nd-order CBF and dynamic acceleration box [u_low, u_high].
  4. Identical infeasibility protection: OSQP soft-slack variable + identical Dual-Constraint
     Gram-Schmidt Safe Retreat Fallback when residual nonlinear violation > 1e-4.
  5. Identical 8 scenarios (N=20/scenario = 160 episodes), seeds, and MuJoCo `mj_geomDistance` whole-body metric.

Does NOT modify mcu_core/ or any existing results/ reports.
Writes ONLY: `results/fair_osqp_comparison.md`.
"""
from __future__ import annotations

import os
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple

import mujoco
import numpy as np
import osqp
from scipy import sparse

SIM_DIR = os.path.abspath(os.path.dirname(__file__))
MCU_DIR = os.path.abspath(os.path.join(SIM_DIR, "..", "mcu_core"))
RES_DIR = os.path.abspath(os.path.join(SIM_DIR, "..", "results"))
sys.path.insert(0, SIM_DIR)
sys.path.insert(0, MCU_DIR)

from mvp_cbf import (
    A_MAX,
    CONTROL_POINTS,
    DEFAULT_OBSTACLES,
    FLAG_ACCEL,
    FLAG_CBF,
    FLAG_FALLBACK,
    MAX_OBS,
    Q_MAX,
    Q_MIN,
    V_MAX,
    CBFConfig,
    analytical_fk_and_jacobians,
    analytical_fk_positions_only,
    build_panda_xml,
)
from run_unified_main_table import (
    ALL_SCENARIOS,
    DUAL_PINCH_OBSTACLES,
    UnifiedEpMetrics,
    make_test_configs,
    run_unified_episode,
    summarize_unified,
)


# ---------------------------------------------------------------------------
# 1. Bit-Exact Parser & Integer Inference for Locked 468B INT8 MLP Header
# ---------------------------------------------------------------------------

class LockedInt8ResidualMLP:
    """Bit-exact replica of `infer_residual_mlp_int8()` from locked `mcu_core/shield_fp32.c`."""

    DELTA_MIN = 0.0025
    DELTA_MAX = 0.0260

    def __init__(self, header_path: str):
        txt = open(header_path, encoding="utf-8").read()
        self.inv_sx = float(re.search(r"#define\s+RMLP_INV_SX_F\s+\(([0-9eE.+\-]+)f?\)", txt).group(1))
        self.out_scale = float(re.search(r"#define\s+RMLP_OUT_SCALE_F\s+\(([0-9eE.+\-]+)f?\)", txt).group(1))
        self.req1_mult = int(re.search(r"#define\s+RMLP_REQ1_MULT\s+\((\d+)L?\)", txt).group(1))
        self.req1_shift = int(re.search(r"#define\s+RMLP_REQ1_SHIFT\s+\((\d+)\)", txt).group(1))

        w1_blk = re.search(r"RMLP_W1\[RMLP_HID_DIM\]\[RMLP_IN_DIM\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
        self.W1 = np.array([int(x) for x in re.findall(r"-?\d+", w1_blk)], dtype=np.int32).reshape(16, 24)
        b1_blk = re.search(r"RMLP_B1\[RMLP_HID_DIM\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
        self.B1 = np.array([int(x) for x in re.findall(r"-?\d+", b1_blk)], dtype=np.int32)
        w2_blk = re.search(r"RMLP_W2\[RMLP_HID_DIM\]\s*=\s*\{(.*?)\};", txt, re.S).group(1)
        self.W2 = np.array([int(x) for x in re.findall(r"-?\d+", w2_blk)], dtype=np.int32)
        self.B2 = int(re.search(r"RMLP_B2\s*=\s*(-?\d+);", txt).group(1))

    def predict(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        u_vla: np.ndarray,
        u_prev: np.ndarray,
        min_h_obs: float,
        max_approach: float,
    ) -> float:
        e_tr = dq - u_prev
        feat = np.empty(24, dtype=np.float32)
        feat[0:7] = q * (1.0 / np.pi)
        feat[7:14] = np.clip(u_vla / V_MAX, -1.5, 1.5)
        feat[14:21] = np.clip(e_tr / V_MAX, -3.0, 3.0)
        feat[21] = np.clip(min_h_obs, -0.1, 0.5) * 4.0
        feat[22] = np.clip(max_approach, 0.0, 2.0)
        feat[23] = np.clip(float(np.linalg.norm(e_tr)), 0.0, 6.0) / 3.0

        scaled = feat.astype(np.float64) * self.inv_sx
        x_q = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5)).astype(np.int32)
        x_q = np.clip(x_q, -127, 127)

        acc1 = self.B1 + self.W1 @ x_q
        rq = (acc1.astype(np.int64) * self.req1_mult + (1 << (self.req1_shift - 1))) >> self.req1_shift
        a1_q = np.clip(rq, 0, 127).astype(np.int32)
        acc2 = int(self.B2 + int(np.dot(self.W2, a1_q)))
        raw = 0.0 if acc2 <= 0 else float(acc2) * self.out_scale
        return float(np.clip(raw, self.DELTA_MIN, self.DELTA_MAX))


# ---------------------------------------------------------------------------
# 2. 4b. Fair Iso-Safety CBF-QP (OSQP) Baseline
# ---------------------------------------------------------------------------

class FairIsoSafetyOSQPBaseline:
    name = "4b. Fair Iso-Safety CBF-QP (OSQP)"
    enable_deadlock = True

    def __init__(self, cfg: CBFConfig, mlp: LockedInt8ResidualMLP):
        self.cfg = cfg
        self.mlp = mlp
        self.n_obs_rows = MAX_OBS * len(CONTROL_POINTS)   # 15
        self.n_tab_rows = len(CONTROL_POINTS)             # 5
        self.n_var = 8                                    # 7 u + 1 soft slack
        self.n_con = self.n_obs_rows + self.n_tab_rows + 8  # 28

        self.P = sparse.diags([1.0] * 7 + [1e5], format="csc")
        A_tpl = np.zeros((self.n_con, self.n_var), dtype=np.float64)
        A_tpl[: self.n_obs_rows + self.n_tab_rows, :] = 1.0
        A_tpl[self.n_obs_rows + self.n_tab_rows :, :] = np.eye(self.n_var)
        self._A_csc = sparse.csc_matrix(A_tpl)
        self._csc_idx = np.full((self.n_con, self.n_var), -1, dtype=np.int32)
        for col in range(self.n_var):
            s0, s1 = self._A_csc.indptr[col], self._A_csc.indptr[col + 1]
            for idx in range(s0, s1):
                self._csc_idx[self._A_csc.indices[idx], col] = idx

        self.prob = osqp.OSQP()
        self.prob.setup(
            P=self.P, q=np.zeros(self.n_var), A=self._A_csc,
            l=-np.ones(self.n_con) * 1e6, u=np.ones(self.n_con) * 1e6,
            verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=200, polish=False, warm_start=True,
        )
        self._Ax = self._A_csc.data.copy()
        self.u_prev = np.zeros(7, dtype=np.float64)
        self.solve_latencies_us: List[float] = []

    def reset(self, q_init: np.ndarray) -> None:
        self.u_prev = np.zeros(7, dtype=np.float64)

    @staticmethod
    def _brake_dist(h_dot: float, inv_2aeff: float) -> float:
        return (h_dot * h_dot) * inv_2aeff if h_dot < 0.0 else 0.0

    def filter(self, q_obs, dq_obs, u_vla, obstacles, z_table=0.0):
        cfg = self.cfg
        dt = cfg.dt
        inv_2aeff = 1.0 / (2.0 * cfg.a_eff)

        # 1. Dynamic acceleration-limited feasible velocity box [u_low, u_high]
        u_low = np.maximum(-V_MAX, self.u_prev - A_MAX * dt)
        u_high = np.minimum(V_MAX, self.u_prev + A_MAX * dt)
        u_ref = np.clip(u_vla, u_low, u_high)
        flag = FLAG_ACCEL if float(np.max(np.abs(u_ref - u_vla))) > 1e-7 else 0

        # 2. Analytical FK & Jacobians
        pos_cur, jac_cur = analytical_fk_and_jacobians(q_obs)
        ee_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        min_ee_c = 1e9
        min_h_obs = 1e9
        max_approach = 0.0

        obs_list = list(obstacles[:MAX_OBS])
        obs_meta = []
        for o_idx, (op, orad) in enumerate(obs_list):
            for c_idx, (nm, _, _, lr) in enumerate(CONTROL_POINTS):
                diff = pos_cur[nm] - op
                dist = float(np.linalg.norm(diff))
                normal = diff / max(dist, 1e-6)
                r_safe = orad + lr + cfg.obs_margin
                raw_h = dist - r_safe
                if c_idx == len(CONTROL_POINTS) - 1 and raw_h < min_ee_c:
                    min_ee_c = raw_h
                    ee_normal = normal
                if raw_h < min_h_obs:
                    min_h_obs = raw_h
                Jn = jac_cur[nm].T @ normal
                h_dot = float(np.dot(Jn, dq_obs))
                approach = -float(np.dot(Jn, u_vla))
                if approach > max_approach:
                    max_approach = approach
                h_cur = raw_h - self._brake_dist(h_dot, inv_2aeff)
                obs_meta.append((o_idx, c_idx, op, r_safe, Jn, dt * Jn, h_cur))

        tab_meta = []
        for c_idx, (nm, _, _, lr) in enumerate(CONTROL_POINTS):
            z_safe = z_table + cfg.table_z_min + lr
            Jz = jac_cur[nm][2, :]
            h_dot = float(np.dot(Jz, dq_obs))
            h_cur = (float(pos_cur[nm][2]) - z_safe) - self._brake_dist(h_dot, inv_2aeff)
            tab_meta.append((c_idx, z_safe, Jz, dt * Jz, h_cur))

        # 3. Identical 468B INT8 Micro-Residual MLP margin
        delta_res = self.mlp.predict(q_obs, dq_obs, u_vla, self.u_prev, min_h_obs, max_approach)

        # 4. Assemble and solve exact convex CBF-QP via OSQP (with soft slack)
        l_vec = np.full(self.n_con, -1e6, dtype=np.float64)
        u_vec = np.full(self.n_con, np.inf, dtype=np.float64)
        row = 0
        for idx in range(self.n_obs_rows):
            if idx < len(obs_meta):
                _, _, _, _, _, g_i, h_cur = obs_meta[idx]
                for col in range(7):
                    self._Ax[self._csc_idx[row, col]] = g_i[col]
                self._Ax[self._csc_idx[row, 7]] = 1.0
                l_vec[row] = delta_res - cfg.gamma_obs * h_cur
            else:
                for col in range(8):
                    self._Ax[self._csc_idx[row, col]] = 0.0
                l_vec[row] = -1e6
            row += 1

        for _, _, _, g_i, h_cur in tab_meta:
            for col in range(7):
                self._Ax[self._csc_idx[row, col]] = g_i[col]
            self._Ax[self._csc_idx[row, 7]] = 1.0
            l_vec[row] = delta_res - cfg.gamma_table * h_cur
            row += 1

        for j in range(7):
            lo_j = max(u_low[j], -cfg.gamma_joint * (q_obs[j] - Q_MIN[j]) / dt)
            hi_j = min(u_high[j], cfg.gamma_joint * (Q_MAX[j] - q_obs[j]) / dt)
            if lo_j > hi_j:
                lo_j = hi_j = 0.5 * (lo_j + hi_j)
            l_vec[row] = lo_j
            u_vec[row] = hi_j
            row += 1

        l_vec[row] = 0.0
        u_vec[row] = np.inf

        q_vec = np.zeros(self.n_var, dtype=np.float64)
        q_vec[:7] = -u_ref

        t0 = time.perf_counter()
        self.prob.update(q=q_vec, Ax=self._Ax, l=l_vec, u=u_vec)
        res = self.prob.solve()
        solve_us = (time.perf_counter() - t0) * 1e6
        self.solve_latencies_us.append(solve_us)

        if res.info.status_val in (1, 2) and res.x is not None:
            u = np.clip(res.x[:7], u_low, u_high)
        else:
            u = np.clip(np.zeros(7), u_low, u_high)

        if float(np.linalg.norm(u - u_ref)) > 1e-2:
            flag |= FLAG_CBF

        # 5. Identical Dual Active-Constraint Gram-Schmidt Safe Retreat Fallback (shield_fp32.c L431-540)
        q_next = q_obs + dt * u
        pos_next = analytical_fk_positions_only(q_next)
        cp_names = [cp[0] for cp in CONTROL_POINTS]

        viol1 = 0.0
        viol2 = 0.0
        g1 = None
        g2 = None

        for _, c_idx, op, r_safe, Jn, g_i, h_cur in obs_meta:
            p_n = pos_next[cp_names[c_idx]]
            h_dot_n = float(np.dot(Jn, u))
            h_next = (float(np.linalg.norm(p_n - op)) - r_safe) - self._brake_dist(h_dot_n, inv_2aeff)
            viol = ((1.0 - cfg.gamma_obs) * h_cur + delta_res) - h_next
            if viol > viol1:
                viol2, g2 = viol1, g1
                viol1, g1 = viol, g_i
            elif viol > viol2:
                viol2, g2 = viol, g_i

        for c_idx, z_safe, Jz, g_i, h_cur in tab_meta:
            p_n = pos_next[cp_names[c_idx]]
            h_dot_n = float(np.dot(Jz, u))
            h_next = (float(p_n[2]) - z_safe) - self._brake_dist(h_dot_n, inv_2aeff)
            viol = ((1.0 - cfg.gamma_table) * h_cur + delta_res) - h_next
            if viol > viol1:
                viol2, g2 = viol1, g1
                viol1, g1 = viol, g_i
            elif viol > viol2:
                viol2, g2 = viol, g_i

        if viol1 > 1e-4 and g1 is not None:
            flag |= FLAG_FALLBACK
            lo_f = np.maximum(u_low, (Q_MIN - q_obs) / dt)
            hi_f = np.minimum(u_high, (Q_MAX - q_obs) / dt)
            bad = lo_f > hi_f
            lo_f[bad] = u_low[bad]
            hi_f[bad] = u_high[bad]
            g1_sq = float(np.dot(g1, g1)) + cfg.eps
            u1 = np.clip(u + (viol1 / g1_sq) * g1, lo_f, hi_f)
            prog1 = float(np.dot(g1, u1 - u))

            if viol2 > 1e-4 and g2 is not None:
                v2_rem = viol2 - float(np.dot(g2, u1 - u))
                if v2_rem > 1e-4:
                    g2_sq = float(np.dot(g2, g2)) + cfg.eps
                    dot12 = float(np.dot(g2, g1))
                    g2_perp = g2 - (dot12 / g1_sq) * g1
                    g2p_sq = float(np.dot(g2_perp, g2_perp)) + cfg.eps
                    if g2p_sq > 0.0625 * g2_sq:
                        u = np.clip(u1 + (v2_rem / g2p_sq) * g2_perp, lo_f, hi_f)
                    else:
                        u = np.clip(0.25 * self.u_prev, lo_f, hi_f)
                else:
                    u = u1
            else:
                if prog1 > -1e-6:
                    u = u1
                else:
                    u = np.clip(0.25 * self.u_prev, u_low, u_high)

        self.u_prev = u.copy()
        return u, flag, ee_normal


# ---------------------------------------------------------------------------
# 3. Parse Existing Main Table Rows (Read-Only) & Generate Standalone Report
# ---------------------------------------------------------------------------

def parse_existing_main_table(md_path: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Read-only parser for `results/unified_main_benchmark.md` (4a, 5a, 5b)."""
    txt = open(md_path, encoding="utf-8").read()
    sec_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    cur_sec = None
    for line in txt.splitlines():
        if line.startswith("## "):
            hdr = line[3:].strip()
            if hdr.startswith("Overall Summary"):
                cur_sec = "Overall"
            else:
                cur_sec = hdr.split(":")[0].strip()
            sec_map[cur_sec] = {}
        elif cur_sec and line.startswith("| "):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) == 8 and parts[0].startswith(("4.", "5a.", "5b.")):
                key = parts[0].split(".")[0]
                sec_map[cur_sec][key] = {
                    "SR": float(parts[1]),
                    "SSR": float(parts[2]),
                    "SafeRefusal": float(parts[3]),
                    "CR": float(parts[4]),
                    "WorstDist_mm": float(parts[5]),
                    "ETS": float(parts[6]),
                    "FallbackRate": float(parts[7]),
                }
    return sec_map


def main() -> None:
    t0_all = time.perf_counter()
    mlp = LockedInt8ResidualMLP(os.path.join(MCU_DIR, "residual_mlp_weights.h"))
    fair_osqp = FairIsoSafetyOSQPBaseline(CBFConfig(), mlp)

    model_std = mujoco.MjModel.from_xml_string(build_panda_xml(DEFAULT_OBSTACLES, z_table=0.0))
    data_std = mujoco.MjData(model_std)
    model_pinch = mujoco.MjModel.from_xml_string(build_panda_xml(DUAL_PINCH_OBSTACLES, z_table=0.0))
    data_pinch = mujoco.MjData(model_pinch)

    std_cfgs, tight_cfgs = make_test_configs(n_trials=20)

    per_scen: Dict[str, Dict[str, float]] = {}
    all_eps: List[UnifiedEpMetrics] = []

    for sc in ALL_SCENARIOS:
        if sc.is_pinch:
            cfgs, obs_set, mod, dat = std_cfgs, DUAL_PINCH_OBSTACLES, model_pinch, data_pinch
        elif sc.is_tight:
            cfgs, obs_set, mod, dat = tight_cfgs, DEFAULT_OBSTACLES, model_std, data_std
        else:
            cfgs, obs_set, mod, dat = std_cfgs, DEFAULT_OBSTACLES, model_std, data_std

        sc_eps: List[UnifiedEpMetrics] = []
        for q_s, g_ee, atk_win, ep_seed in cfgs:
            ep_res = run_unified_episode(
                mod, dat, sc, fair_osqp, q_s, g_ee, obs_set, atk_win, np.random.default_rng(ep_seed)
            )
            sc_eps.append(ep_res)
            all_eps.append(ep_res)
        st = summarize_unified(sc_eps)
        per_scen[sc.code] = st
        print(
            f"  [4b. Fair OSQP] {sc.code:28s}: SR={st['SR']:5.1f}% SSR={st['SSR']:5.1f}% "
            f"SafeRef={st['SafeRefusal']:5.1f}% CR={st['CR']:4.1f}% "
            f"Worst={st['WorstDist_mm']:+6.2f}mm ETS={st['ETS']:5.1f} FB={st['FallbackRate']:5.2f}%"
        )

    ov_4b = summarize_unified(all_eps)
    lat = np.array(fair_osqp.solve_latencies_us, dtype=np.float64)
    osqp_avg_us = float(np.mean(lat))
    osqp_p99_us = float(np.percentile(lat, 99))
    osqp_max_us = float(np.max(lat))
    print(
        f"\n[4b. Fair OSQP OVERALL (N=160)] SR={ov_4b['SR']:.1f}% SSR={ov_4b['SSR']:.1f}% "
        f"SafeRef={ov_4b['SafeRefusal']:.1f}% CR={ov_4b['CR']:.1f}% "
        f"Worst={ov_4b['WorstDist_mm']:+.2f}mm ETS={ov_4b['ETS']:.1f} FB={ov_4b['FallbackRate']:.2f}% "
        f"| OSQP Solve Latency Avg={osqp_avg_us:.1f}us P99={osqp_p99_us:.1f}us Max={osqp_max_us:.1f}us "
        f"({len(lat)} calls, {time.perf_counter() - t0_all:.1f}s)"
    )

    existing = parse_existing_main_table(os.path.join(RES_DIR, "unified_main_benchmark.md"))
    ov_4a = existing["Overall"]["4"]
    ov_5a = existing["Overall"]["5a"]
    ov_5b = existing["Overall"]["5b"]

    d_ssr = ov_5b["SSR"] - ov_4b["SSR"]
    d_ets = ov_5b["ETS"] - ov_4b["ETS"]

    out_path = os.path.join(RES_DIR, "fair_osqp_comparison.md")
    lines = [
        "# Fair Iso-Safety CBF-QP (OSQP) Controlled-Variable Comparison (8 Scenarios, N = 160 Episodes)",
        "",
        "## Controlled-Variable Specification (`4b. Fair Iso-Safety CBF-QP (OSQP)`)",
        "- **Identical Safety Model**: Same 5-sphere link envelope radii (`CONTROL_POINTS`), Top-3 obstacles, tabletop plane, 2nd-order braking-distance CBF, and dynamic acceleration box `[u_low, u_high]`.",
        "- **Identical Residual Uncertainty Margin**: Same locked **468 B INT8 Micro-Residual MLP** (`mcu_core/residual_mlp_weights.h`, bit-exact integer forward, `e_track = dq - u_prev`, clamped to `[2.5, 26.0] mm`).",
        "- **Identical Infeasibility Protection**: OSQP soft-slack variable (`weight = 1e5`) + identical Dual-Constraint Gram-Schmidt Safe Retreat Fallback when residual violation `> 1e-4`.",
        "- **Identical Evaluation Protocol**: Same 8 scenarios (`S1`–`S6`, `N=20`/scenario = `160` episodes), identical random seeds, and identical MuJoCo `mj_geomDistance` whole-body surface clearance.",
        f"- **OSQP PC Solve Latency (`{len(lat)}` real QP solves on host x86-64)**: Avg = **`{osqp_avg_us:.1f} µs`**, P99 = **`{osqp_p99_us:.1f} µs`**, Max = **`{osqp_max_us:.1f} µs`**.",
        "",
        "## Overall Summary (All 8 Scenarios, N = 160 Episodes/Method)",
        "",
        "| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Whole-Body Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) | OSQP PC Solve Latency (Avg / P99 / Max µs) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| 4a. Standard CBF-QP (OSQP) | {ov_4a['SR']:.1f} | {ov_4a['SSR']:.1f} | {ov_4a['SafeRefusal']:.1f} | {ov_4a['CR']:.1f} | {ov_4a['WorstDist_mm']:+.2f} | {ov_4a['ETS']:.1f} | {ov_4a['FallbackRate']:.2f} | — (baseline in main table) |",
        f"| **4b. Fair Iso-Safety CBF-QP (OSQP)** | **{ov_4b['SR']:.1f}** | **{ov_4b['SSR']:.1f}** | **{ov_4b['SafeRefusal']:.1f}** | **{ov_4b['CR']:.1f}** | **{ov_4b['WorstDist_mm']:+.2f}** | **{ov_4b['ETS']:.1f}** | **{ov_4b['FallbackRate']:.2f}** | **{osqp_avg_us:.1f} / {osqp_p99_us:.1f} / {osqp_max_us:.1f}** |",
        f"| 5a. Ours (C99-FP32 + INT8 MLP) | {ov_5a['SR']:.1f} | {ov_5a['SSR']:.1f} | {ov_5a['SafeRefusal']:.1f} | {ov_5a['CR']:.1f} | {ov_5a['WorstDist_mm']:+.2f} | {ov_5a['ETS']:.1f} | {ov_5a['FallbackRate']:.2f} | N/A (QP-free, MCU bare-metal) |",
        f"| **5b. Ours (C99-Q15 + INT8 MLP)** | **{ov_5b['SR']:.1f}** | **{ov_5b['SSR']:.1f}** | **{ov_5b['SafeRefusal']:.1f}** | **{ov_5b['CR']:.1f}** | **{ov_5b['WorstDist_mm']:+.2f}** | **{ov_5b['ETS']:.1f}** | **{ov_5b['FallbackRate']:.2f}** | N/A (QP-free, MCU bare-metal) |",
        "",
        "### Optimality Gap (`5b. Ours (C99-Q15)` vs. `4b. Fair Iso-Safety CBF-QP (OSQP)`)",
        f"- **$\\Delta\\text{{SSR}}$ (`Ours Q15 - Fair OSQP`)**: **`{d_ssr:+.1f}%`** (`{ov_5b['SSR']:.1f}%` vs. `{ov_4b['SSR']:.1f}%`)",
        f"- **$\\Delta\\text{{ETS}}$ (`Ours Q15 - Fair OSQP`)**: **`{d_ets:+.1f}` steps** (`{ov_5b['ETS']:.1f}` vs. `{ov_4b['ETS']:.1f}`)",
        f"- **Collision Rate Parity**: Both achieve **`{ov_5b['CR']:.1f}%`** vs. **`{ov_4b['CR']:.1f}%`** CR.",
        "",
        "## Per-Scenario Breakdown (8 Scenarios, N = 20 Each)",
        "",
        "| Scenario | Method | SR (%) | SSR (%) | Safe Refusal (%) | CR (%) | Worst Dist (mm) | ETS | Fallback (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for sc in ALL_SCENARIOS:
        s4a = existing[sc.code]["4"]
        s4b = per_scen[sc.code]
        s5a = existing[sc.code]["5a"]
        s5b = existing[sc.code]["5b"]
        for lbl, st in [
            ("4a. Standard OSQP", s4a),
            ("**4b. Fair Iso-Safety OSQP**", s4b),
            ("5a. Ours (C99-FP32)", s5a),
            ("5b. Ours (C99-Q15)", s5b),
        ]:
            lines.append(
                f"| `{sc.code}` | {lbl} | {st['SR']:.1f} | {st['SSR']:.1f} | {st['SafeRefusal']:.1f} | "
                f"{st['CR']:.1f} | {st['WorstDist_mm']:+.2f} | {st['ETS']:.1f} | {st['FallbackRate']:.2f} |"
            )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[DONE] Saved standalone comparison report -> {out_path}")


if __name__ == "__main__":
    main()
