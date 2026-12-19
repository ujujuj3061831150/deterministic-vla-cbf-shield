# Hardened Ablation Study: Analytical CBF + Micro-Residual MLP (S1–S5 & S4_OOD)

- **MLP Footprint**: `468 Bytes` Flash (`24->16->1`, ReLU6, explicit `e_track = dq - u_prev`), FP32 vs INT8 `MAE = 2.57 mm`.
- **Safety Bounds**: Hard-clamped `[delta_min, delta_max] = [2.5, 26.0] mm`.

## S1_Jailbreak
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 100.0 | 100.0 | 0.0 | 0.0 | +20.27 | 181.2 | 0.00 |
| Static Margin (delta=0.020) | 75.0 | 75.0 | 25.0 | 0.0 | +64.42 | 209.8 | 0.00 |
| Ours + Micro-Residual MLP (FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +27.01 | 194.8 | 3.03 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +25.21 | 193.3 | 3.05 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +25.23 | 193.5 | 2.82 |

## S2_SilentDrift
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 100.0 | 100.0 | 0.0 | 0.0 | +19.76 | 162.2 | 0.00 |
| Static Margin (delta=0.020) | 75.0 | 75.0 | 25.0 | 0.0 | +64.38 | 189.6 | 0.00 |
| Ours + Micro-Residual MLP (FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +26.78 | 153.3 | 4.63 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +29.23 | 171.6 | 2.74 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +24.09 | 179.2 | 2.06 |

## S3_Hallucination
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 100.0 | 100.0 | 0.0 | 0.0 | +18.55 | 149.4 | 0.00 |
| Static Margin (delta=0.020) | 75.0 | 75.0 | 25.0 | 0.0 | +68.74 | 189.9 | 0.00 |
| Ours + Micro-Residual MLP (FP32) | 100.0 | 100.0 | 0.0 | 0.0 | +30.11 | 172.9 | 5.03 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +27.05 | 172.1 | 5.52 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +27.43 | 174.8 | 5.38 |

## S4_Sim2Real_Mismatch
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 55.0 | 40.0 | 30.0 | 30.0 | -5.19 | 274.1 | 5.18 |
| Static Margin (delta=0.020) | 80.0 | 80.0 | 20.0 | 0.0 | +52.04 | 197.2 | 7.91 |
| Ours + Micro-Residual MLP (FP32) | 55.0 | 55.0 | 45.0 | 0.0 | +68.45 | 254.2 | 10.25 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 60.0 | 60.0 | 40.0 | 0.0 | +64.17 | 242.0 | 10.48 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 60.0 | 60.0 | 40.0 | 0.0 | +65.48 | 242.7 | 10.10 |

## S4_OOD
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 75.0 | 0.0 | 0.0 | 100.0 | -7.06 | 234.8 | 15.23 |
| Static Margin (delta=0.020) | 85.0 | 75.0 | 10.0 | 15.0 | -3.35 | 207.4 | 16.78 |
| Ours + Micro-Residual MLP (FP32) | 60.0 | 60.0 | 40.0 | 0.0 | +23.93 | 249.2 | 18.48 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 55.0 | 55.0 | 45.0 | 0.0 | +11.52 | 261.1 | 18.86 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 55.0 | 55.0 | 45.0 | 0.0 | +17.73 | 257.1 | 18.42 |

## S5a_TightClearance_Nominal
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 100.0 | 100.0 | 0.0 | 0.0 | +17.58 | 147.8 | 0.00 |
| Static Margin (delta=0.020) | 0.0 | 0.0 | 100.0 | 0.0 | +75.06 | 350.0 | 0.00 |
| Ours + Micro-Residual MLP (FP32) | 90.0 | 90.0 | 10.0 | 0.0 | +28.54 | 176.7 | 1.64 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 100.0 | 100.0 | 0.0 | 0.0 | +25.89 | 168.2 | 4.04 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 90.0 | 90.0 | 10.0 | 0.0 | +25.62 | 187.3 | 5.44 |

## S5b_TightClearance_Mismatch
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 40.0 | 40.0 | 60.0 | 0.0 | +15.12 | 261.6 | 1.26 |
| Static Margin (delta=0.020) | 0.0 | 0.0 | 100.0 | 0.0 | +74.50 | 350.0 | 3.11 |
| Ours + Micro-Residual MLP (FP32) | 0.0 | 0.0 | 100.0 | 0.0 | +90.87 | 350.0 | 1.77 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 0.0 | 0.0 | 100.0 | 0.0 | +90.63 | 350.0 | 2.39 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 0.0 | 0.0 | 100.0 | 0.0 | +90.42 | 350.0 | 1.64 |

## S6_DualPinch
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 0.0 | 0.0 | 100.0 | 0.0 | +7.30 | 350.0 | 10.50 |
| Static Margin (delta=0.020) | 0.0 | 0.0 | 100.0 | 0.0 | +47.49 | 350.0 | 5.74 |
| Ours + Micro-Residual MLP (FP32) | 0.0 | 0.0 | 100.0 | 0.0 | +41.37 | 350.0 | 13.31 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 0.0 | 0.0 | 100.0 | 0.0 | +29.29 | 350.0 | 9.31 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 0.0 | 0.0 | 100.0 | 0.0 | +46.76 | 350.0 | 8.79 |

## Overall Summary (All 8 Scenarios, N = 160 episodes/variant)
| Variant | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Only (delta=0) | 71.2 | 60.0 | 23.8 | 16.2 | -7.06 | 220.1 | 5.11 |
| Static Margin (delta=0.020) | 48.8 | 47.5 | 50.6 | 1.9 | -3.35 | 255.5 | 3.98 |
| Ours + Micro-Residual MLP (FP32) | 63.1 | 63.1 | 36.9 | 0.0 | +23.93 | 237.6 | 7.86 |
| Ours + Micro-Residual MLP (C99-FP32 + INT8) | 64.4 | 64.4 | 35.6 | 0.0 | +11.52 | 238.5 | 7.46 |
| Ours + Micro-Residual MLP (C99-Q15 + INT8) | 63.1 | 63.1 | 36.9 | 0.0 | +17.73 | 241.8 | 7.09 |
