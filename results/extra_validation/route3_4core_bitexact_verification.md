# Route 3: Four-Core Per-Frame Bit-Exactness Verification (38,842 Frames)

- **Date**: 2026-12-19 11:21:32
- **Protocol**: Fixed 160-episode (8 scenarios S1--S6 x N=20) deterministic HIL replay stream (`160` reset frames + `38,842` step frames = `39,002` binary 76-B CRC16 packets) replayed verbatim across all four physical MCU cores running the locked C99-Q15 firmware.
- **Checked Output Payload per Core**: `38,842 x 7 = 271,894` signed 16-bit Q3.12 velocity channels (`u_safe_q12`) + `38,842` 3-bit `intervention_flag` bytes = `582,630` raw output bytes per core.
- **Common SHA-256 Digest (All 4 Cores Identical)**: `473dc84db2dedefa81a7cb5bbb1ec8e491ed6e4e9f49ae339df4f054426541fb`
- **Cross-Core Max Channel Discrepancy**: `0 LSB` across all `271,894` Q3.12 channels (`0` mismatches) and `0 / 38,842` `intervention_flag` mismatches.
- **CRC / Serial Retries**: `0` across all four runs (`155,368` total hardware frames verified).

| Target Core | Toolchain | Port | Frames | Retries | Avg (µs) | Max (µs) | SHA-256 Match (4-Core) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RP2350 ARM Cortex-M33 (150 MHz, FPU) | `arm-none-eabi-gcc` | `COM26` | 38,842 | 0 | 387.66 | 747.53 | **EXACT (`0 LSB`)** |
| RP2350 RISC-V Hazard3 (150 MHz, No FPU) | `riscv32-unknown-elf-gcc` | `COM26` | 38,842 | 0 | 346.93 | 549.70 | **EXACT (`0 LSB`)** |
| CH32V307 RISC-V QingKe V4F (144 MHz, FPU) | `riscv-none-elf-gcc` | `COM15` | 38,842 | 0 | 231.95 | 351.64 | **EXACT (`0 LSB`)** |
| ESP32-S3 Xtensa LX7 (240 MHz, FPU+PIE) | `xtensa-esp32s3-elf-gcc` | `COM18` | 38,842 | 0 | 197.48 | 303.15 | **EXACT (`0 LSB`)** |

## SHA-256 Verification Details

- Every core independently produced identical byte-stream digest `473dc84db2dedefa81a7cb5bbb1ec8e491ed6e4e9f49ae339df4f054426541fb` over `(u_safe_q12[38842, 7].tobytes() + intervention_flag[38842].tobytes())`.
- Because SHA-256 collision probability is negligible ($2^{-256}$), identical digests across ARM Cortex-M33, RISC-V Hazard3, RISC-V QingKe V4F, and Xtensa LX7 directly establish strict per-frame, per-channel `0-LSB` bit-exactness across all four hardware targets and three ISAs.
