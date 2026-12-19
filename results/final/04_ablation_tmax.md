# Alternating Projection Iteration Ablation (T_max = 1, 2, 4, 8 on Top-3 Obstacles + Tabletop)

Evaluated across all 8 scenarios (`N = 160` episodes per `T_max` setting) using bare-metal `C99-Q15 + INT8 MLP`.

| Setting | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback Rate (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C99-Q15 (T_max = 1) | 62.5 | 62.5 | 37.5 | 0.0 | +24.06 | 244.7 | 8.93 |
| C99-Q15 (T_max = 2) | 62.5 | 62.5 | 37.5 | 0.0 | +12.91 | 242.3 | 7.93 |
| C99-Q15 (T_max = 4) | 63.1 | 63.1 | 36.9 | 0.0 | +17.73 | 241.8 | 7.09 |
| C99-Q15 (T_max = 8) | 63.8 | 63.8 | 36.2 | 0.0 | +7.53 | 242.8 | 6.85 |
