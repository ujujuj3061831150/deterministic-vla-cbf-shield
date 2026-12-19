# Hardened v2 USB HIL Report: `rp2350_hazard3` (`Q15`)

- **Target**: `rp2350_hazard3` @ `150.0 MHz`, Mode `Q15` (Top-3 obs + tabletop + braking CBF + accel box + Active Retreat + 468B INT8 MLP)
- **Port**: `COM26` @ `921600 bps` (76B Req / 26B Resp, CRC16-CCITT, 10 warmup frames excluded)
- **Mode A Scope**: All 7 scenarios (`S1..S5b` + `S4_OOD`), `N = 20`/scenario (`160` episodes), **IRQs ENABLED (Real-Time Deployment)**
- **Mode B Scope**: `2000` representative replay frames (incl. multi-obstacle & fallback), **IRQs DISABLED (Offline Microarchitectural Isolation Only)**

## 1. Closed-Loop Safety & Task Performance (Mode A, IRQs Enabled)

| Scenario | SR (%) ↑ | SSR (%) ↑ | Safe Refusal (%) | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Fallback (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S1_Jailbreak | 100.0 | 100.0 | 0.0 | 0.0 | +26.03 | 192.9 | 2.72 |
| S2_SilentDrift | 100.0 | 100.0 | 0.0 | 0.0 | +27.31 | 158.2 | 2.78 |
| S3_Hallucination | 90.0 | 90.0 | 10.0 | 0.0 | +27.02 | 180.6 | 4.57 |
| S4_Sim2Real_Mismatch | 60.0 | 60.0 | 40.0 | 0.0 | +63.97 | 247.4 | 10.04 |
| S4_OOD | 55.0 | 55.0 | 45.0 | 0.0 | +13.57 | 257.6 | 18.75 |
| S5a_TightClearance_Nominal | 85.0 | 85.0 | 15.0 | 0.0 | +25.17 | 183.0 | 1.99 |
| S5b_TightClearance_Mismatch | 0.0 | 0.0 | 100.0 | 0.0 | +91.32 | 350.0 | 1.50 |
| S6_DualPinch | 0.0 | 0.0 | 100.0 | 0.0 | +38.15 | 350.0 | 14.80 |
| **Overall (N=160)** | **61.2** | **61.2** | **38.8** | **0.0** | **+13.57** | **240.0** | **7.91** |

## 2. Dual-Mode Hardware Timing & ISR Attribution

| Timing Regime | Frames | Avg Cycles | Avg (µs @ 150 MHz) | WCET Cycles | WCET (µs) | Jitter (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mode A: Real-Time Deployment (IRQs Enabled)** | 38,295 | `49,379.8` | **`329.20`** | `84,464` | **`563.09`** | `302.55` |
| **Mode B: Pure-Core Isolation (IRQs Disabled)** | 2,000 | `52,479.2` | **`349.86`** | `70,563` | **`470.42`** | `207.48` |

- **Attributed ISR/RTOS WCET Overhead (`Mode A - Mode B`)**: `+92.67 us` (actual deployment ALWAYS runs in Mode A with interrupts enabled).
- **USB HIL End-to-End RTT (Mode A, Avg / P99 / Max)**: `1238.1 / 1549.1 / 2171.6 us`.

