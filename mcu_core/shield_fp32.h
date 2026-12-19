/*
 * MCU-Level VLA Physical Safety Shield — Hardened Bare-Metal C99 FP32 Core
 * Zero dynamic allocation, zero external library dependencies.
 * Features:
 *   - Top-3 obstacles + tabletop plane + joint limits (5 control points)
 *   - Braking-distance 2nd-order CBF forward invariance
 *   - Dynamic acceleration box [u_low, u_high] inside alternating projection (T_max = 4)
 *   - Active Retreat Fallback along worst-violated gradient g_{k*}
 *   - INT8 Micro-Residual MLP using explicit tracking error e_track = dq - u_prev
 *   - 3-bit intervention_flag: bit0=CBF, bit1=AccelBox, bit2=Fallback
 */
#ifndef SHIELD_FP32_H
#define SHIELD_FP32_H

#include <stdint.h>

#define SHIELD_NUM_JOINTS 7
#define SHIELD_NUM_CP     5
#define SHIELD_MAX_OBS    3
#define SHIELD_T_MAX      4

#define SHIELD_FLAG_CBF      0x01u
#define SHIELD_FLAG_ACCEL    0x02u
#define SHIELD_FLAG_FALLBACK 0x04u

typedef struct {
    float   u_prev[SHIELD_NUM_JOINTS];
    uint8_t initialized;
} ShieldFP32State;

typedef struct {
    float   q[SHIELD_NUM_JOINTS];
    float   dq[SHIELD_NUM_JOINTS];
    float   u_vla[SHIELD_NUM_JOINTS];
    uint8_t num_obs;                        /* 0..3 */
    float   obs_pos[SHIELD_MAX_OBS][3];
    float   obs_radius[SHIELD_MAX_OBS];
    float   z_table;
    uint8_t use_mlp;                        /* 1: INT8 Micro-Residual MLP, 0: static_delta_res */
    float   static_delta_res;               /* Used when use_mlp == 0 */
    uint8_t t_max_override;                 /* 0 -> default SHIELD_T_MAX (4), else 1..8 */
} ShieldFP32Input;

typedef struct {
    float   u_safe[SHIELD_NUM_JOINTS];
    float   ee_normal[3];
    float   delta_res;
    uint8_t intervention_flag;              /* bit0=CBF, bit1=AccelBox, bit2=Fallback */
} ShieldFP32Output;

#ifdef __cplusplus
extern "C" {
#endif

void shield_fp32_init(ShieldFP32State *state);
void shield_fp32_step(ShieldFP32State *state, const ShieldFP32Input *in, ShieldFP32Output *out);

#ifdef __cplusplus
}
#endif

#endif /* SHIELD_FP32_H */
