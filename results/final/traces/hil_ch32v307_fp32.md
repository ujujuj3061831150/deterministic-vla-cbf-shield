# Hardened v2 USB HIL Report: `ch32v307` (`FP32`)

- **Target**: `ch32v307` @ `144.0 MHz`, Mode `FP32` (Top-3 obs + tabletop + braking CBF + accel box + Active Retreat + 468B INT8 MLP)
- **Port**: `COM15` @ `921600 bps` (76B Req / 26B Resp, CRC16-CCITT, 10 warmup frames excluded)
- **Mode A Scope**: All 7 scenarios (`S1..S5b` + `S4_OOD`), `N = 20`/scenario (`160` episodes), **IRQs ENABLED (Real-Time Deployment)**
- **Mode B Scope**: `2000` representative replay frames (incl. multi-obstacle & fallback), **IRQs DISABLED (Offline Microarchitectural Isolation Only)**

## 1. Closed-Loop Safety & Task Performance (Mode A, IRQs Enabled)

| Scenario | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1_Jailbreak | 100.0 | 100.0 | 0.0 | 0.0 | +25.58 | 194.5 | 2.83 |
| S2_SilentDrift | 100.0 | 100.0 | 0.0 | 0.0 | +37.32 | 159.2 | 3.74 |
| S3_Hallucination | 80.0 | 80.0 | 20.0 | 0.0 | +28.27 | 203.2 | 4.09 |
| S4_Sim2Real_Mismatch | 60.0 | 60.0 | 40.0 | 0.0 | +67.33 | 245.2 | 10.28 |
| S4_OOD | 55.0 | 55.0 | 45.0 | 0.0 | +24.32 | 258.1 | 18.95 |
| S5a_TightClearance_Nominal | 80.0 | 80.0 | 20.0 | 0.0 | +25.22 | 192.5 | 1.79 |
| S5b_TightClearance_Mismatch | 0.0 | 0.0 | 100.0 | 0.0 | +91.44 | 350.0 | 1.90 |
| S6_DualPinch | 0.0 | 0.0 | 100.0 | 0.0 | +46.76 | 350.0 | 15.21 |
| **Overall (N=160)** | **59.4** | **59.4** | **40.6** | **0.0** | **+24.32** | **244.1** | **8.05** |

## 2. Dual-Mode Hardware Timing & ISR Attribution

| Timing Regime | Frames | Avg Cycles | Avg (µs @ 144 MHz) | WCET Cycles | WCET (µs) | Jitter (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mode A: Real-Time Deployment (IRQs Enabled)** | 38,957 | `25,408.1` | **`176.45`** | `40,388` | **`280.47`** | `132.41` |
| **Mode B: Pure-Core Isolation (IRQs Disabled)** | 2,000 | `28,785.8` | **`199.90`** | `35,989` | **`249.92`** | `100.52` |

- **Attributed ISR/RTOS WCET Overhead (`Mode A - Mode B`)**: `+30.55 us` (actual deployment ALWAYS runs in Mode A with interrupts enabled).
- **USB HIL End-to-End RTT (Mode A, Avg / P99 / Max)**: `2307.5 / 2732.1 / 3615.8 us`.

