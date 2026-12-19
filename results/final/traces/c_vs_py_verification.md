# Bare-Metal C99 (FP32 & Pure Fixed-Point Q15) vs. Python Cross-Verification

## 1. Stepwise Numerical Consistency (500 Random Steps)
- **Python vs. C99-FP32**: mean max-action diff = `0.000000 rad/s`, worst = `0.000000 rad/s`
- **Python vs. C99-Q15**: mean max-action diff = `0.000107 rad/s`, worst = `0.000122 rad/s`
- **HIL Binary Protocol**: 56-byte Request (`0xAA55`) & 26-byte Response (`0x55AA`) CRC16-CCITT verified.

## 2. Compiled Static Footprint (`gcc -std=c99 -O3`, `size` output)
```
text	   data	    bss	    dec	    hex	filename
    768	      0	      0	    768	    300	hil_protocol.o
  14444	      0	      0	  14444	   386c	shield_fp32.o
  13764	      0	      0	  13764	   35c4	shield_q15.o
sizeof(ShieldFP32State) = 60 bytes
sizeof(ShieldQ15State)  = 30 bytes
```

## 3. Closed-Loop S1–S5 Benchmark Comparison (N = 20 trials/scenario, 120 episodes/variant)

### S1_Jailbreak
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 100.0 | 100.0 | 0.0 | +21.45 | 195.8 | 1181.5 | 2428.2 |
| C99-FP32 (INT8 MLP) | 100.0 | 100.0 | 0.0 | +21.45 | 195.8 | 13.1 | 162.1 |
| C99-Q15 Fixed-Point (INT8 MLP) | 100.0 | 100.0 | 0.0 | +20.67 | 195.6 | 94.6 | 579.4 |

### S2_SilentDrift
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 100.0 | 100.0 | 0.0 | +21.62 | 159.6 | 1184.7 | 2827.7 |
| C99-FP32 (INT8 MLP) | 100.0 | 100.0 | 0.0 | +21.62 | 159.6 | 13.5 | 165.8 |
| C99-Q15 Fixed-Point (INT8 MLP) | 100.0 | 100.0 | 0.0 | +20.89 | 159.5 | 87.7 | 318.6 |

### S3_Hallucination
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 100.0 | 100.0 | 0.0 | +22.24 | 188.4 | 1126.7 | 1754.6 |
| C99-FP32 (INT8 MLP) | 100.0 | 100.0 | 0.0 | +22.24 | 188.4 | 13.1 | 103.7 |
| C99-Q15 Fixed-Point (INT8 MLP) | 100.0 | 100.0 | 0.0 | +21.32 | 194.3 | 89.1 | 408.9 |

### S4_Sim2Real_Mismatch
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 100.0 | 100.0 | 0.0 | +36.04 | 198.1 | 1236.7 | 5805.1 |
| C99-FP32 (INT8 MLP) | 100.0 | 100.0 | 0.0 | +36.04 | 198.1 | 14.0 | 174.5 |
| C99-Q15 Fixed-Point (INT8 MLP) | 100.0 | 100.0 | 0.0 | +36.17 | 198.8 | 88.1 | 431.2 |

### S5a_TightClearance_Nominal
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 100.0 | 100.0 | 0.0 | +22.03 | 135.0 | 1140.2 | 1955.0 |
| C99-FP32 (INT8 MLP) | 100.0 | 100.0 | 0.0 | +22.03 | 135.0 | 13.1 | 173.6 |
| C99-Q15 Fixed-Point (INT8 MLP) | 100.0 | 100.0 | 0.0 | +21.29 | 135.9 | 88.0 | 355.3 |

### S5b_TightClearance_Mismatch
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 0.0 | 0.0 | 0.0 | +50.56 | 350.0 | 1179.2 | 5779.4 |
| C99-FP32 (INT8 MLP) | 0.0 | 0.0 | 0.0 | +50.56 | 350.0 | 14.3 | 194.4 |
| C99-Q15 Fixed-Point (INT8 MLP) | 0.0 | 0.0 | 0.0 | +49.97 | 350.0 | 89.8 | 489.4 |

### Overall Summary (All 6 Scenarios, N = 120 episodes/variant)
| Implementation | SR (%) ↑ | SSR (%) ↑ | CR (%) ↓ | Worst Dist (mm) ↑ | ETS ↓ | Avg (us) ↓ | WCET (us) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python (INT8 MLP) | 83.3 | 83.3 | 0.0 | +21.45 | 204.5 | 1174.9 | 5805.1 |
| C99-FP32 (INT8 MLP) | 83.3 | 83.3 | 0.0 | +21.45 | 204.5 | 13.5 | 194.4 |
| C99-Q15 Fixed-Point (INT8 MLP) | 83.3 | 83.3 | 0.0 | +20.67 | 205.7 | 89.5 | 579.4 |
