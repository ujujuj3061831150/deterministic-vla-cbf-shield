# Deterministic Bare-Metal Safety Shielding for Cloud-Assisted VLA Manipulation

Official code, bare-metal C99 firmware, hardware-in-the-loop (HIL) runner, and archived evaluation reports accompanying our *IEEE Internet of Things Journal* submission:

> **Deterministic Bare-Metal Safety Shielding for Cloud-Assisted Vision-Language-Action Manipulation**  
> Hongjie Chen and Fang Duan, Huaqiao University

## Repository Structure

```text
.
├── mcu_core/                  # Locked ISO C99 FP32 & Q15 safety shield kernels + MCU targets
│   ├── shield_q15.{c,h}       # Pure integer-only 16-bit fixed-point (Q2.13/Q3.12/Q15) kernel
│   ├── shield_fp32.{c,h}      # Single-precision C99 reference kernel
│   ├── hil_protocol.{c,h}     # Packed 76-B / 26-B binary HIL framing + CRC16-CCITT
│   ├── residual_mlp_weights.h # 468-B symmetric INT8 residual MLP weights (24 -> 16 -> 1)
│   ├── sin_lut_q15.h          # 257-entry Q15 sine/cosine lookup table
│   ├── test_c_vs_py.py        # C99 vs. Python verification harness
│   └── targets/               # Target projects (RP2350 M33/Hazard3, CH32V307, ESP32-S3)
├── sim/                       # Phase 1 & Phase 2 MuJoCo / OpenVLA-7B scripts
│   ├── mvp_cbf.py             # Analytical 5-sphere braking-distance CBF & Panda FK/Jacobians
│   ├── train_residual_mlp.py  # Isolated 48-episode residual MLP training & INT8 export
│   ├── run_unified_main_table.py
│   ├── run_fair_osqp_baseline.py
│   ├── run_cloud_edge_end_vla.py
│   └── colab_vla_server.py    # Remote OpenVLA-7B HTTPS inference server script
├── hil/
│   └── usb_hil_runner.py      # 921.6-kbps UART stepped HIL benchmark runner (Mode A / Mode B)
└── results/
    ├── final/                 # Authoritative sealed reports (01–06), manifest & traces
    └── extra_validation/      # 100k-frame tail latency, 6-level OOD sweep, 4-core 0-LSB audit
```

## Key Verified Results

- **Phase 1 (8 scenarios, `N = 160` episodes/method):** `C99-Q15 + 468-B INT8 MLP` records `0.0%` collisions and `63.1%` safe success (vs. `62.5%` for iso-safety OSQP); `C99-FP32` cuts fallbacks by `6.7×` at the identical `0.10-mm` threshold (`7.1×` in Q15 at 1-LSB pass tolerance).
- **Four-Core Silicon HIL (`1,280` episodes):** On RP2350 (Cortex-M33 & FPU-less Hazard3), CH32V307, and ESP32-S3, every Q15 build meets the `1-ms` kernel budget in `1.94–2.09 KB` core RAM, achieves `cross-core 0-LSB` bit-exactness across `38,842` replayed frames (`271,894` Q3.12 channels + `38,842` flags), and delivers an `8.00×` maximum pure-core speedup over soft-FP32 on Hazard3.
- **Phase 2 (Cloud OpenVLA-7B + Physical CH32V307):** Across `24` LIBERO-Spatial Task 0 episodes (`118.57 µs` mean MCU kernel vs. `1,386.6 ms` cloud RTT), the shield preserves `66.7%` nominal success with zero detected proxy collisions across all `12` shielded runs (`9/9` high-risk runs via safe refusal; clearance checked at 50-ms action boundaries via a capped-radius geometry proxy).

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify C99 kernel integrity against Python reference (requires GCC on PATH)
python mcu_core/test_c_vs_py.py

# 2. Reproduce Phase 1 main benchmark & ablations (Table II & Table III)
python sim/run_unified_main_table.py

# 3. Reproduce iso-safety OSQP baseline comparison
python sim/run_fair_osqp_baseline.py
```

### Verify Locked SHA-256 Fingerprints

The 8 locked `mcu_core/` source/header files and 6 sealed reports under `results/final/01–06` match the SHA-256 hashes documented in `results/final/EXPERIMENT_MANIFEST.md`.

## License

Released under the [MIT License](LICENSE). Third-party vendor SDK headers inside `mcu_core/targets/` retain their respective original licenses.
