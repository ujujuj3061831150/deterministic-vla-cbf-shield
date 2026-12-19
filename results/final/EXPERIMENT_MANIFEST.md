# IEEE IoT-J Experiment Manifest & Single Source of Truth (`results/final/`)

This directory (`results/final/`) is the **sole authoritative data source** for all tables, figures, and quantitative claims in the IEEE IoT-J manuscript on the **MCU-Level Bare-Metal Physical Safety Shield for VLA Manipulators**.

---

## 1. Manuscript Table ↔ Authoritative Data File Mapping

| Manuscript Table / Figure | Authoritative File in `results/final/` | Experiment Scope & Key Summary |
| :--- | :--- | :--- |
| **Table I (Main Benchmark, Rows 1–4a, 5a–5b)** | `01_unified_main_benchmark.md` | 8 scenarios (`S1`–`S6`, incl. `S4_OOD`, `S5a/b`, 165 mm `S6_DualPinch`), `N=20`/scenario (`160` episodes/method), MuJoCo `mj_geomDistance` whole-body clearance. |
| **Table I (Row 4b: Fair Iso-Safety OSQP & Optimality Gap)** | `02_fair_osqp_comparison.md` | Controlled-variable exact convex QP baseline (`4b. Fair OSQP`) with identical 5-sphere envelope, 468 B INT8 MLP, dynamic accel box, and Dual-Constraint Gram-Schmidt fallback (`38,248` PC QP solves: Avg `90.6 µs`, P99 `232.6 µs`, Max `635.9 µs`). Optimality gap of `5b. Ours Q15` vs. `4b. Fair OSQP`: **$\Delta\text{SSR} = +0.6\%$**, **$\Delta\text{ETS} = +2.1$ steps**, both `0.0%` CR. |
| **Table IIa (Residual MLP Ablation)** | `03_ablation_residual_mlp.md` | `Analytical Only (δ=0)` vs. `Static Margin (δ=20 mm)` vs. `Ours FP32` vs. `Ours C99-FP32 + INT8` vs. `Ours C99-Q15 + INT8` across all 8 scenarios (`160` episodes/variant). |
| **Table IIb (Alternating Projection $T_{\max}$ Ablation)** | `04_ablation_tmax.md` | `C99-Q15 + INT8 MLP` at $T_{\max} \in \{1, 2, 4, 8\}$ across all 8 scenarios (`160` episodes/setting). |
| **Table III (4-Arch × 2-Precision Real-Silicon Matrix & Stack/Flash)** | `05_mcu_benchmark_summary.md` | Real silicon HIL across **RP2350 M33**, **RP2350 Hazard3**, **CH32V307 QingKe V4F**, and **ESP32-S3 Xtensa LX7** (`FP32` & `Q15`, `1,280` episodes / `~308,000` Mode A frames + `16,000` Mode B IRQ-disabled frames) + 4-compiler `-O3 -fstack-usage` exact peak call-chain stack & Flash. |
| **Table IV & Fig. X (Phase 2: 100% Pure OpenVLA-7B Cloud-Edge-End HIL)** | `06_openvla_cloud_edge_end_results.md` + `traces/openvla_case_keyframes.png` + `traces/openvla_trace.npz` | Real Colab T4 **OpenVLA-7B (4-bit NF4)** + local LIBERO-Spatial Task 0 (`env.check_success()`, **zero privileged target coordinates**) + physical **CH32V307 (`COM15`)** locked v2 `Q15` (`2,304` Cloud calls, `37,050` MCU frames). `Nominal`: `66.7%` vs. `66.7%` exact lossless fidelity; `Case A/B/C`: `0.0%` CR; latency `118.57 µs` MCU vs. `1,096.2 ms` Cloud GPU (`9,245×`) / `1,386.6 ms` Cloud RTT (`11,694×`). |
| **Per-Board Real-Silicon Trace Records** | `traces/hil_*.md`, `traces/c_vs_py_verification.md`, `traces/openvla_full_pickplace_checkpoint.json` | Raw per-board HIL logs (8 configs), Python-vs-C99 cross-validation, and per-episode Phase 2 checkpoint. |

---

## 2. Critical Calibration & Methodology Memos (Do NOT Conflate in Manuscript)

1. **PC C99-Q15 DLL (`63.1% SSR`) vs. 4-MCU Hardware HIL (`61.2% SSR`)**:
   - In `01_unified_main_benchmark.md`, `03_ablation_residual_mlp.md`, and `04_ablation_tmax.md`, PC-side `C99-Q15` DLL yields `SSR = 63.1%`, `CR = 0.0%`, `Whole-Body Worst Dist = +17.73 mm`, `ETS = 241.8`, `Fallback = 7.09%`.
   - In `05_mcu_benchmark_summary.md`, all 4 heterogeneous physical MCUs running `Q15` yield bit-for-bit identical `SSR = 61.2%`, `CR = 0.0%`, `Whole-Body Worst Dist = +13.57 mm`, `ETS = 240.0`, `Fallback = 7.91%`.
   - **Root Cause**: The `1.9%` SSR difference is solely due to the 76B/26B bidirectional USB/UART wire protocol's `Q2.13 / Q3.12` fixed-point quantization of `(q, dq, u_vla, obs, z_table)` and `u_safe` plus host-side `ee_normal` computation during real HIL (`hil/usb_hil_runner.py`), whereas the PC DLL test passes float-converted inputs directly. Both strictly maintain **`0.0%` CR**.

2. **CH32V307 `Q15` Latency in Phase 1 (`217.48 µs` Avg / `356.40 µs` WCET) vs. Phase 2 (`118.57 µs` Avg / `215.58 µs` WCET)**:
   - Both phases run the **exact same locked `CH32V307` v2 `Q15` firmware** (never re-flashed).
   - **Root Cause**: Active constraint density! Phase 1 always evaluates **Top-3 obstacles + tabletop = 20 nonlinear CBF constraints** (`num_obs = 3`) under dense multi-obstacle stress, whereas Phase 2 LIBERO runs `num_obs = 0` (`Nominal`, `Case_B_Jailbreak`: Avg `96.2–97.9 µs`) or `num_obs = 1` (`Case_A_Clutter`, `Case_C_LagDisturb`: Avg `132.6–143.1 µs`).

3. **Fallback Rate Discrepancy: `4b. Fair OSQP` (`50.12%`) vs. `5b. Ours Q15` (`7.09%`)**:
   - Both use the **exact same Dual-Constraint Gram-Schmidt Safe Retreat Fallback trigger condition** (`viol1 > 1e-4` evaluated on the exact nonlinear next-step FK `fk_positions_only(q + dt * u)`):
     - `4b. Fair OSQP`: `sim/run_fair_osqp_baseline.py` **L250–L315** (trigger check `if viol1 > 1e-4 and g1 is not None:` at **L282**).
     - `5a. Ours C99-FP32`: `mcu_core/shield_fp32.c` **L431–L540** (trigger check `if (viol1 > 1e-4f && g1 != NULL)` at **L480**).
     - `5b. Ours C99-Q15`: `mcu_core/shield_q15.c` (matching Q2.13 nonlinear post-check & dual Gram-Schmidt fallback).
   - **Root Cause**: `4b. Fair OSQP` solves a single **first-order linearized** QP without re-evaluating nonlinear FK inside the solver, so nonlinear curvature residual frequently exceeds `1e-4` (`50.12%`). Our QP-free $T_{\max}=4$ alternating projection re-evaluates exact nonlinear FK at every iteration, cutting fallback triggers by **7×** (`7.09%`).

---

## 3. Frozen Code & Sealed Data Fingerprints (SHA-256)

### Locked Bare-Metal Kernel (`mcu_core/` — Immutable)
| File | SHA-256 |
| :--- | :--- |
| `mcu_core/hil_protocol.h` | `975BD00C861CF4349F291C365598C18E31DCF252F9CD955575B4D91394DD12BC` |
| `mcu_core/hil_protocol.c` | `A153201CFC50CCA46456413F8A4DC51CACAEDCE3B2024E572A4606426F1B34B7` |
| `mcu_core/shield_fp32.h` | `E5575CA4E7E21B86590B11067184EA66927C3692A89F3926A4E53834804A0063` |
| `mcu_core/shield_fp32.c` | `0A5B4FF96067F18D96CDE8383BAE12E0910E42F481618909A684169FF318DE12` |
| `mcu_core/shield_q15.h` | `B10FF3E174E5CEC35EE483C95CDEA79E2CB396517FC1DB439C2A360B8375F7D5` |
| `mcu_core/shield_q15.c` | `0DADAB2CD14B089CFB891B9EC5BBCDECB0A9CBCA82867017FA011E125184F264` |
| `mcu_core/residual_mlp_weights.h` | `CFB2B1CA42268588FD1B75BA8C732C15CEF5CF68E2CE8BE88210E6536B3BC2C2` |
| `mcu_core/sin_lut_q15.h` | `2311CD047F323A80BE024BEDBF04E3363A85F7D728F3439499A178C53D1E8ED2` |

### Sealed Authoritative Reports (`results/final/`)
| File | SHA-256 |
| :--- | :--- |
| `01_unified_main_benchmark.md` | `95CC35620A03A5E3936C6D23BABB5AE8462D0FAB256C3FE70B19AA2B17674F7D` |
| `02_fair_osqp_comparison.md` | `D279BD783F98F3FBC6334E98490C9147ABFDE5883C8049184CDE9271C2937A69` |
| `03_ablation_residual_mlp.md` | `CBC90E9010D516C9D7F8A26745440F1D1B462DE375C084F8F82CA7996EF71A12` |
| `04_ablation_tmax.md` | `F8B5AAA65546B32A48F17CBA1D3B7A15AACEF2484B22B3587971A36BC5C89E2A` |
| `05_mcu_benchmark_summary.md` | `423A4D44C61113C16734AF092F994896825115466BE4A098DE008740D1B5CF02` |
| `06_openvla_cloud_edge_end_results.md` | `28054C5625CB3C2B1453724FAA912641095054BA79EF00228A8AA2350773C4D9` |
