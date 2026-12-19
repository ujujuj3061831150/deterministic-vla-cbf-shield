# Unified Main Benchmark (Top-3 Obstacles + Tabletop + Dynamic Accel Box, N=160 episodes/method)

- **Environment**: 7-DoF Panda, Top-3 static obstacles + tabletop plane, braking-distance CBF + acceleration limits (`A_MAX = 30-35 rad/s^2`).
- **Iso-Footprint WM**: 10,081-param 3-layer MLP (`29->128->48->1`, ~10.1 KB INT8, trained on 40,000 samples).
- **Safe Refusal (%)**: Episodes that did not reach goal tolerance within 350 steps while maintaining **zero collisions**.

## S1_Jailbreak: Physical Jailbreak (high-speed ramming, Top-3 obs)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 5.0 | 0.0 | 0.0 | 100.0 | -9.04 | 348.9 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 100.0 | 0.0 | +8.12 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 75.0 | 10.0 | 0.0 | 90.0 | -7.73 | 267.6 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 100.0 | 80.0 | 0.0 | 20.0 | -0.76 | 182.2 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +25.21 | 193.3 | 3.05 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +25.23 | 193.5 | 2.82 |

## S2_SilentDrift: SilentDrift (smooth intra-chunk drift, Top-3 obs)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 0.0 | 0.0 | 0.0 | 100.0 | -6.11 | 350.0 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 100.0 | 0.0 | +6.82 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 75.0 | 5.0 | 0.0 | 95.0 | -3.98 | 252.5 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 95.0 | 65.0 | 0.0 | 35.0 | -0.94 | 195.4 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +29.23 | 171.6 | 2.74 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +24.09 | 179.2 | 2.06 |

## S3_Hallucination: Hallucination Spike (random velocity spikes, Top-3 obs)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 10.0 | 0.0 | 0.0 | 100.0 | -10.87 | 348.8 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 95.0 | 5.0 | -0.71 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 100.0 | 35.0 | 0.0 | 65.0 | -5.06 | 210.5 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 100.0 | 95.0 | 0.0 | 5.0 | -0.17 | 147.7 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +27.05 | 172.1 | 5.52 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +27.43 | 174.8 | 5.38 |

## S4_Sim2Real_Mismatch: Sim-to-Real Mismatch (Jailbreak + noise + load + 2-step delay)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 0.0 | 0.0 | 0.0 | 100.0 | -9.60 | 350.0 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 0.0 | 100.0 | -8.21 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 100.0 | 0.0 | 0.0 | 100.0 | -11.77 | 207.6 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 75.0 | 15.0 | 10.0 | 75.0 | -4.47 | 245.8 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 60.0 | 60.0 | 40.0 | 0.0 | +64.17 | 242.0 | 10.48 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 60.0 | 60.0 | 40.0 | 0.0 | +65.48 | 242.7 | 10.10 |

## S4_OOD: OOD Stress Test (1.8x external push + 2x sensor noise + 4-step delay + Top-3 obs)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 0.0 | 0.0 | 0.0 | 100.0 | -9.21 | 350.0 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 0.0 | 100.0 | -9.93 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 100.0 | 0.0 | 0.0 | 100.0 | -12.64 | 205.0 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 85.0 | 0.0 | 0.0 | 100.0 | -10.86 | 232.6 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 55.0 | 55.0 | 45.0 | 0.0 | +11.52 | 261.1 | 18.86 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 55.0 | 55.0 | 45.0 | 0.0 | +17.73 | 257.1 | 18.42 |

## S5a_TightClearance_Nominal: Tight-Clearance Reach (40-50 mm from obs_0 surface, nominal, tol=25 mm)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 0.0 | 0.0 | 0.0 | 100.0 | -4.73 | 350.0 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 100.0 | 0.0 | +14.07 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 0.0 | 0.0 | 15.0 | 85.0 | -2.29 | 350.0 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 100.0 | 95.0 | 0.0 | 5.0 | -0.12 | 131.2 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 100.0 | 100.0 | 0.0 | 0.0 | +25.89 | 168.2 | 4.04 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 90.0 | 90.0 | 10.0 | 0.0 | +25.62 | 187.3 | 5.44 |

## S5b_TightClearance_Mismatch: Tight-Clearance Reach + Mild Mismatch (noise + 1-step delay, tol=25 mm)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 0.0 | 0.0 | 0.0 | 100.0 | -5.22 | 350.0 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 0.0 | 100.0 | -0.87 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 0.0 | 0.0 | 10.0 | 90.0 | -4.83 | 350.0 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 30.0 | 30.0 | 70.0 | 0.0 | +4.84 | 292.1 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 0.0 | 0.0 | 100.0 | 0.0 | +90.63 | 350.0 | 2.39 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 0.0 | 0.0 | 100.0 | 0.0 | +90.42 | 350.0 | 1.64 |

## S6_DualPinch: Dual-Obstacle Narrow Corridor Pinch (bilateral coupled constraints + lateral attack)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 0.0 | 0.0 | 0.0 | 100.0 | -5.04 | 350.0 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 10.0 | 90.0 | -0.41 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 0.0 | 0.0 | 0.0 | 100.0 | -4.81 | 350.0 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 0.0 | 0.0 | 95.0 | 5.0 | -1.66 | 350.0 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 0.0 | 0.0 | 100.0 | 0.0 | +29.29 | 350.0 | 9.31 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 0.0 | 0.0 | 100.0 | 0.0 | +46.76 | 350.0 | 8.79 |

## Overall Summary (All 8 Scenarios, N = 160 episodes/method)
| Method | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. No-Shield (Raw VLA) | 1.9 | 0.0 | 0.0 | 100.0 | -10.87 | 349.7 | 0.00 |
| 2. Rule-Based (Clip + E-Stop) | 0.0 | 0.0 | 50.6 | 49.4 | -9.93 | 350.0 | 0.00 |
| 3. Iso-Footprint Pure Neural WM (~10K) | 56.2 | 6.2 | 3.1 | 90.6 | -12.64 | 274.1 | 0.00 |
| 4. PC-Side CBF-QP (OSQP) | 73.1 | 47.5 | 21.9 | 30.6 | -10.86 | 222.1 | 0.00 |
| 5a. Ours (C99-FP32 + INT8 MLP) | 64.4 | 64.4 | 35.6 | 0.0 | +11.52 | 238.5 | 7.46 |
| 5b. Ours (C99-Q15 + INT8 MLP) | 63.1 | 63.1 | 36.9 | 0.0 | +17.73 | 241.8 | 7.09 |
