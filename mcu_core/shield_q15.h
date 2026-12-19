/*
 * MCU-Level VLA Physical Safety Shield — Hardened Bare-Metal C99 Pure Fixed-Point Q15 Core
 * Designed for FPU-less MCUs (e.g., RP2350 RISC-V Hazard3).
 * ZERO floating-point arithmetic, ZERO <math.h>, ZERO dynamic memory allocation.
 *
 * Features:
 *   - Top-3 obstacles + tabletop plane + joint limits (5 control points)
 *   - Braking-distance 2nd-order CBF forward invariance (pure integer)
 *   - Dynamic acceleration box [u_low, u_high] inside alternating projection (T_max = 4)
 *   - Active Retreat Fallback along worst-violated gradient g_{k*}
 *   - Pure-integer INT8 Micro-Residual MLP using explicit tracking error e_track = dq - u_prev
 *   - 3-bit intervention_flag: bit0=CBF, bit1=AccelBox, bit2=Fallback
 */
#ifndef SHIELD_Q15_H
#define SHIELD_Q15_H

#include <stdint.h>

#define SHIELD_Q15_NUM_JOINTS    7
#define SHIELD_Q15_NUM_CP        5
#define SHIELD_Q15_MAX_OBS       3
#define SHIELD_Q15_T_MAX         4

#define SHIELD_Q15_FLAG_CBF      0x01u
#define SHIELD_Q15_FLAG_ACCEL    0x02u
#define SHIELD_Q15_FLAG_FALLBACK 0x04u

typedef struct {
    int16_t u_prev_q12[SHIELD_Q15_NUM_JOINTS];
    uint8_t initialized;
} ShieldQ15State;

typedef struct {
    int16_t q_q13[SHIELD_Q15_NUM_JOINTS];
    int16_t dq_q12[SHIELD_Q15_NUM_JOINTS];
    int16_t u_vla_q12[SHIELD_Q15_NUM_JOINTS];
    uint8_t num_obs;                                /* 0..3 */
    int16_t obs_pos_q13[SHIELD_Q15_MAX_OBS][3];
    int16_t obs_radius_q13[SHIELD_Q15_MAX_OBS];
    int16_t z_table_q13;
    uint8_t use_mlp;                                /* 1: INT8 MLP, 0: static_delta_q13 */
    int16_t static_delta_q13;                       /* Q2.13 meters */
    uint8_t t_max_override;                         /* 0 -> default 4, else 1..8 */
} ShieldQ15Input;

typedef struct {
    int16_t u_safe_q12[SHIELD_Q15_NUM_JOINTS];
    int16_t ee_normal_q15[3];
    int16_t delta_res_q13;
    uint8_t intervention_flag;                      /* bit0=CBF, bit1=AccelBox, bit2=Fallback */
} ShieldQ15Output;

#ifdef __cplusplus
extern "C" {
#endif

void shield_q15_init(ShieldQ15State *state);
void shield_q15_step(ShieldQ15State *state, const ShieldQ15Input *in, ShieldQ15Output *out);

#ifdef __cplusplus
}
#endif

#endif /* SHIELD_Q15_H */
