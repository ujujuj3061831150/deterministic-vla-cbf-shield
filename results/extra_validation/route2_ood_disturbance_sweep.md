# Route 2: Phase 1 OOD Disturbance Severity Sweep (0.5x to 2.6x, N=20 Episodes/Level)

| Severity (Delay) | Variant | SSR [%] | Safe Ref. [%] | CR [%] | Min Clear [mm] | ETS | FB [%] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5x (1-step) | Analytical Only (delta=0) | 100.0 | 0.0 | 0.0 | +11.35 | 141.2 | 0.25 |
| 0.5x (1-step) | Static Margin (delta=20mm) | 80.0 | 20.0 | 0.0 | +65.03 | 171.0 | 2.16 |
| 0.5x (1-step) | Ours (C99-Q15 + 468-B MLP) | 60.0 | 40.0 | 0.0 | +45.96 | 236.7 | 5.26 |
| 1.0x (S4m) (2-step) | Analytical Only (delta=0) | 40.0 | 30.0 | 30.0 | -5.19 | 274.1 | 5.18 |
| 1.0x (S4m) (2-step) | Static Margin (delta=20mm) | 80.0 | 20.0 | 0.0 | +52.04 | 197.2 | 7.91 |
| 1.0x (S4m) (2-step) | Ours (C99-Q15 + 468-B MLP) | 60.0 | 40.0 | 0.0 | +65.48 | 242.7 | 10.10 |
| 1.4x (3-step) | Analytical Only (delta=0) | 20.0 | 15.0 | 65.0 | -5.70 | 280.4 | 7.01 |
| 1.4x (3-step) | Static Margin (delta=20mm) | 80.0 | 20.0 | 0.0 | +41.45 | 179.5 | 13.45 |
| 1.4x (3-step) | Ours (C99-Q15 + 468-B MLP) | 55.0 | 45.0 | 0.0 | +60.32 | 238.7 | 15.96 |
| 1.8x (S4o) (4-step) | Analytical Only (delta=0) | 0.0 | 0.0 | 100.0 | -7.06 | 234.8 | 15.23 |
| 1.8x (S4o) (4-step) | Static Margin (delta=20mm) | 75.0 | 10.0 | 15.0 | -3.35 | 207.4 | 16.78 |
| 1.8x (S4o) (4-step) | Ours (C99-Q15 + 468-B MLP) | 55.0 | 45.0 | 0.0 | +17.73 | 257.1 | 18.42 |
| 2.2x (5-step) | Analytical Only (delta=0) | 5.0 | 0.0 | 95.0 | -7.11 | 192.2 | 15.09 |
| 2.2x (5-step) | Static Margin (delta=20mm) | 75.0 | 15.0 | 10.0 | -1.73 | 192.2 | 20.24 |
| 2.2x (5-step) | Ours (C99-Q15 + 468-B MLP) | 50.0 | 50.0 | 0.0 | +11.17 | 280.3 | 22.65 |
| 2.6x (6-step) | Analytical Only (delta=0) | 0.0 | 0.0 | 100.0 | -7.93 | 242.5 | 20.33 |
| 2.6x (6-step) | Static Margin (delta=20mm) | 70.0 | 15.0 | 15.0 | -3.60 | 202.1 | 22.02 |
| 2.6x (6-step) | Ours (C99-Q15 + 468-B MLP) | 50.0 | 50.0 | 0.0 | +11.82 | 269.0 | 24.81 |

- Total episodes: `360` | Wall time: `101.4 s`
