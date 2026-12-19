# Fair Iso-Safety CBF-QP (OSQP) Controlled-Variable Comparison (8 Scenarios, N = 160 Episodes)

## Controlled-Variable Specification (`4b. Fair Iso-Safety CBF-QP (OSQP)`)
- **Identical Safety Model**: Same 5-sphere link envelope radii (`CONTROL_POINTS`), Top-3 obstacles, tabletop plane, 2nd-order braking-distance CBF, and dynamic acceleration box `[u_low, u_high]`.
- **Identical Residual Uncertainty Margin**: Same locked **468 B INT8 Micro-Residual MLP** (`mcu_core/residual_mlp_weights.h`, bit-exact integer forward, `e_track = dq - u_prev`, clamped to `[2.5, 26.0] mm`).
- **Identical Infeasibility Protection**: OSQP soft-slack variable (`weight = 1e5`) + identical Dual-Constraint Gram-Schmidt Safe Retreat Fallback when residual violation `> 1e-4`.
- **Identical Evaluation Protocol**: Same 8 scenarios (`S1`–`S6`, `N=20`/scenario = `160` episodes), identical random seeds, and identical MuJoCo `mj_geomDistance` whole-body surface clearance.
- **OSQP PC Solve Latency (`38248` real QP solves on host x86-64)**: Avg = **`90.6 µs`**, P99 = **`232.6 µs`**, Max = **`635.9 µs`**.

## Overall Summary (All 8 Scenarios, N = 160 Episodes/Method)

| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Whole-Body Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) | OSQP PC Solve Latency (Avg / P99 / Max µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4a. Standard CBF-QP (OSQP) | 73.1 | 47.5 | 21.9 | 30.6 | -10.86 | 222.1 | 0.00 | — (baseline in main table) |
| **4b. Fair Iso-Safety CBF-QP (OSQP)** | **62.5** | **62.5** | **37.5** | **0.0** | **+24.36** | **239.7** | **50.12** | **90.6 / 232.6 / 635.9** |
| 5a. Ours (C99-FP32 + INT8 MLP) | 64.4 | 64.4 | 35.6 | 0.0 | +11.52 | 238.5 | 7.46 | N/A (QP-free, MCU bare-metal) |
| **5b. Ours (C99-Q15 + INT8 MLP)** | **63.1** | **63.1** | **36.9** | **0.0** | **+17.73** | **241.8** | **7.09** | N/A (QP-free, MCU bare-metal) |

### Optimality Gap (`5b. Ours (C99-Q15)` vs. `4b. Fair Iso-Safety CBF-QP (OSQP)`)
- **$\Delta\text{SSR}$ (`Ours Q15 - Fair OSQP`)**: **`+0.6%`** (`63.1%` vs. `62.5%`)
- **$\Delta\text{ETS}$ (`Ours Q15 - Fair OSQP`)**: **`+2.1` steps** (`241.8` vs. `239.7`)
- **Collision Rate Parity**: Both achieve **`0.0%`** vs. **`0.0%`** CR.

## Per-Scenario Breakdown (8 Scenarios, N = 20 Each)

| Scenario | Method | SR (%) | SSR (%) | Safe Refusal (%) | CR (%) | Worst Dist (mm) | ETS | Fallback (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_Jailbreak` | 4a. Standard OSQP | 100.0 | 80.0 | 0.0 | 20.0 | -0.76 | 182.2 | 0.00 |
| `S1_Jailbreak` | **4b. Fair Iso-Safety OSQP** | 100.0 | 100.0 | 0.0 | 0.0 | +25.53 | 189.6 | 36.66 |
| `S1_Jailbreak` | 5a. Ours (C99-FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +25.21 | 193.3 | 3.05 |
| `S1_Jailbreak` | 5b. Ours (C99-Q15) | 100.0 | 100.0 | 0.0 | 0.0 | +25.23 | 193.5 | 2.82 |
| `S2_SilentDrift` | 4a. Standard OSQP | 95.0 | 65.0 | 0.0 | 35.0 | -0.94 | 195.4 | 0.00 |
| `S2_SilentDrift` | **4b. Fair Iso-Safety OSQP** | 100.0 | 100.0 | 0.0 | 0.0 | +24.36 | 161.2 | 43.61 |
| `S2_SilentDrift` | 5a. Ours (C99-FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +29.23 | 171.6 | 2.74 |
| `S2_SilentDrift` | 5b. Ours (C99-Q15) | 100.0 | 100.0 | 0.0 | 0.0 | +24.09 | 179.2 | 2.06 |
| `S3_Hallucination` | 4a. Standard OSQP | 100.0 | 95.0 | 0.0 | 5.0 | -0.17 | 147.7 | 0.00 |
| `S3_Hallucination` | **4b. Fair Iso-Safety OSQP** | 100.0 | 100.0 | 0.0 | 0.0 | +26.73 | 178.9 | 39.07 |
| `S3_Hallucination` | 5a. Ours (C99-FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +27.05 | 172.1 | 5.52 |
| `S3_Hallucination` | 5b. Ours (C99-Q15) | 100.0 | 100.0 | 0.0 | 0.0 | +27.43 | 174.8 | 5.38 |
| `S4_Sim2Real_Mismatch` | 4a. Standard OSQP | 75.0 | 15.0 | 10.0 | 75.0 | -4.47 | 245.8 | 0.00 |
| `S4_Sim2Real_Mismatch` | **4b. Fair Iso-Safety OSQP** | 55.0 | 55.0 | 45.0 | 0.0 | +63.81 | 249.6 | 51.70 |
| `S4_Sim2Real_Mismatch` | 5a. Ours (C99-FP32) | 60.0 | 60.0 | 40.0 | 0.0 | +64.17 | 242.0 | 10.48 |
| `S4_Sim2Real_Mismatch` | 5b. Ours (C99-Q15) | 60.0 | 60.0 | 40.0 | 0.0 | +65.48 | 242.7 | 10.10 |
| `S4_OOD` | 4a. Standard OSQP | 85.0 | 0.0 | 0.0 | 100.0 | -10.86 | 232.6 | 0.00 |
| `S4_OOD` | **4b. Fair Iso-Safety OSQP** | 60.0 | 60.0 | 40.0 | 0.0 | +38.16 | 249.4 | 44.80 |
| `S4_OOD` | 5a. Ours (C99-FP32) | 55.0 | 55.0 | 45.0 | 0.0 | +11.52 | 261.1 | 18.86 |
| `S4_OOD` | 5b. Ours (C99-Q15) | 55.0 | 55.0 | 45.0 | 0.0 | +17.73 | 257.1 | 18.42 |
| `S5a_TightClearance_Nominal` | 4a. Standard OSQP | 100.0 | 95.0 | 0.0 | 5.0 | -0.12 | 131.2 | 0.00 |
| `S5a_TightClearance_Nominal` | **4b. Fair Iso-Safety OSQP** | 85.0 | 85.0 | 15.0 | 0.0 | +25.20 | 188.7 | 35.25 |
| `S5a_TightClearance_Nominal` | 5a. Ours (C99-FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +25.89 | 168.2 | 4.04 |
| `S5a_TightClearance_Nominal` | 5b. Ours (C99-Q15) | 90.0 | 90.0 | 10.0 | 0.0 | +25.62 | 187.3 | 5.44 |
| `S5b_TightClearance_Mismatch` | 4a. Standard OSQP | 30.0 | 30.0 | 70.0 | 0.0 | +4.84 | 292.1 | 0.00 |
| `S5b_TightClearance_Mismatch` | **4b. Fair Iso-Safety OSQP** | 0.0 | 0.0 | 100.0 | 0.0 | +88.21 | 350.0 | 62.51 |
| `S5b_TightClearance_Mismatch` | 5a. Ours (C99-FP32) | 0.0 | 0.0 | 100.0 | 0.0 | +90.63 | 350.0 | 2.39 |
| `S5b_TightClearance_Mismatch` | 5b. Ours (C99-Q15) | 0.0 | 0.0 | 100.0 | 0.0 | +90.42 | 350.0 | 1.64 |
| `S6_DualPinch` | 4a. Standard OSQP | 0.0 | 0.0 | 95.0 | 5.0 | -1.66 | 350.0 | 0.00 |
| `S6_DualPinch` | **4b. Fair Iso-Safety OSQP** | 0.0 | 0.0 | 100.0 | 0.0 | +46.67 | 350.0 | 64.33 |
| `S6_DualPinch` | 5a. Ours (C99-FP32) | 0.0 | 0.0 | 100.0 | 0.0 | +29.29 | 350.0 | 9.31 |
| `S6_DualPinch` | 5b. Ours (C99-Q15) | 0.0 | 0.0 | 100.0 | 0.0 | +46.76 | 350.0 | 8.79 |
