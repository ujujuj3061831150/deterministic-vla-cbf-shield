# Route 1: 100,000-Frame Physical CH32V307 Q15 Long-Horizon Tail Latency & UART Link Breakdown

- **Hardware**: Physical CH32V307VCT6 (QingKe V4F @ 144 MHz, locked v2 Q15 firmware) on `COM15` (`921600 bps`, 8N1)
- **Frames**: `100,000` continuous 3-obstacle stress frames (`350`-frame episodes), Wall Time: `249.1 s` (`401.4 fps`)
- **Protocol Integrity**: `0` dropped frames, `0` retries, `0` kernel deadline misses (`> 1,000 us`)
- **Code-Path Coverage**: `b0` (CBF active) = `4.15%` | `b1` (Slew-box) = `100.00%` | `b2` (Gram-Schmidt fallback) = `3.65%`

## Latency Percentiles (100,000 Real Physical Frames)

| Metric | Mean [us] | Median [us] | P95 [us] | P99 [us] | P99.9 [us] | P99.99 [us] | Max [us] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CH32V307 Q15 Pure Core (`cycles/144`)** | 194.10 | 189.08 | 192.44 | 324.93 | 376.76 | 378.79 | 379.01 |
| **End-to-End 921.6k UART RTT (Host)** | 2267.4 | 2253.7 | 2407.2 | 2589.1 | 2787.7 | 3511.8 | 7321.5 |

## End-to-End Link Decomposition
- Deterministic 8N1 wire serialization (`76 B TX + 26 B RX = 102 B @ 921.6 kbps`): `1106.8 us` (`48.8%` of mean RTT)
- Physical CH32V307 Q15 kernel compute (mean): `194.10 us` (`8.6%` of mean RTT)
- Host OS / USB-CDC bridge overhead (residual mean): `966.6 us`
