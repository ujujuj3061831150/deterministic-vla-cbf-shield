/*
 * MCU-Level VLA Physical Safety Shield — Hardened Bare-Metal C99 Pure Fixed-Point Q15 Core
 * ZERO runtime float/double operations, ZERO <math.h>, ZERO malloc/free.
 */
#include "shield_q15.h"
#include "residual_mlp_weights.h"
#include "sin_lut_q15.h"

#include <stddef.h>

static const int16_t kLinkOffsetsQ13[7][3] = {
    {    0, 0,  2728},
    {    0, 0,     0},
    {    0, 0,  2589},
    {  676, 0,     0},
    { -676, 0,  3146},
    {    0, 0,     0},
    {  721, 0,     0},
};

static const uint8_t kJointAxisTypeQ15[7] = {0, 1, 0, 2, 0, 1, 0};

static const int16_t kQMinQ13[7] = {-23735, -14441, -23735, -25164, -23735,   -143, -23735};
static const int16_t kQMaxQ13[7] = { 23735,  14441,  23735,   -572,  23735,  30740,  23735};
static const int16_t kVMaxQ12[7] = {  7373,   7373,   7373,   7373,   9011,   9011,   9011};
static const int16_t kDuMaxQ12[7] = { 1229,   1229,   1229,   1229,   1434,   1434,   1434}; /* A_MAX * 0.01 */
static const int16_t kInvVMaxQ12[7] = {2276,  2276,   2276,   2276,   1862,   1862,   1862};

static const uint8_t kCpLinkIdxQ15[SHIELD_Q15_NUM_CP] = {3, 3, 4, 6, 6};
static const int16_t kCpLocalPosQ13[SHIELD_Q15_NUM_CP][3] = {
    {   0, 0,     0},
    {-336, 0,  1556},
    {   0, 0,  -410},
    {   0, 0,   328},
    {   0, 0,  1147},
};
static const int16_t kCpRadiusQ13[SHIELD_Q15_NUM_CP] = {442, 459, 442, 328, 262};

#define TWO_PI_Q13           51472
#define PHASE_MULT_Q10       20861
#define CBF_OBS_MARGIN_Q13   147
#define CBF_TABLE_Z_MIN_Q13  328
#define CBF_DELTA_MIN_Q13    20   /* 0.0025 * 8192 */
#define CBF_DELTA_MAX_Q13    213  /* 0.0260 * 8192 */
#define ONE_MINUS_GAMMA_Q15  21299
#define DT_Q15               328
#define DT_Q16               655
#define INV_2AEFF_Q16        5461 /* 65536 / (2 * 6.0) */

#define RMLP_INV_SX_Q8       ((int32_t)(RMLP_INV_SX_F * 256.0f + 0.5f))
#define RMLP_OUT_TO_Q13_Q16  ((int32_t)(RMLP_OUT_SCALE_F * 8192.0f * 65536.0f + 0.5f))

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline int16_t sat_q15(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32767) return -32767;
    return (int16_t)v;
}

/* Braking distance in Q2.13 from h_dot in Q12 (exact to 1 LSB) */
static inline int32_t brake_dist_q13(int32_t h_dot_q12) {
    if (h_dot_q12 < 0) {
        int64_t v = (int64_t)(-h_dot_q12);
        return (int32_t)((v * v * (int64_t)INV_2AEFF_Q16) >> 27);
    }
    return 0;
}

static uint32_t isqrt32(uint32_t n) {
    uint32_t res = 0u;
    uint32_t bit = 1u << 30;
    while (bit > n) {
        bit >>= 2;
    }
    while (bit != 0u) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

static void sincos_q15(int32_t angle_q13, int16_t *s_out, int16_t *c_out) {
    int32_t a = angle_q13;
    int32_t phase, frac, idx_s, idx_c;
    while (a < 0) a += TWO_PI_Q13;
    while (a >= TWO_PI_Q13) a -= TWO_PI_Q13;

    phase = (int32_t)(((int64_t)a * (int64_t)PHASE_MULT_Q10) >> 10);
    idx_s = (phase >> 12) & 255;
    frac = phase & 4095;
    *s_out = (int16_t)(kSinLutQ15[idx_s] + (((int32_t)(kSinLutQ15[idx_s + 1] - kSinLutQ15[idx_s]) * frac) >> 12));

    idx_c = (idx_s + 64) & 255;
    *c_out = (int16_t)(kSinLutQ15[idx_c] + (((int32_t)(kSinLutQ15[idx_c + 1] - kSinLutQ15[idx_c]) * frac) >> 12));
}

static void mat3_post_rot_q15(int16_t R[9], uint8_t axis_type, int32_t angle_q13) {
    int16_t s, c;
    int r;
    sincos_q15(angle_q13, &s, &c);
    if (axis_type == 0u) {
        for (r = 0; r < 3; ++r) {
            int32_t r0 = R[3 * r + 0];
            int32_t r1 = R[3 * r + 1];
            R[3 * r + 0] = sat_q15((c * r0 + s * r1 + 16384) >> 15);
            R[3 * r + 1] = sat_q15((-s * r0 + c * r1 + 16384) >> 15);
        }
    } else {
        if (axis_type == 2u) {
            s = (int16_t)(-s);
        }
        for (r = 0; r < 3; ++r) {
            int32_t r0 = R[3 * r + 0];
            int32_t r2 = R[3 * r + 2];
            R[3 * r + 0] = sat_q15((c * r0 - s * r2 + 16384) >> 15);
            R[3 * r + 2] = sat_q15((s * r0 + c * r2 + 16384) >> 15);
        }
    }
}

static void fk_and_jacobians_q15(
    const int16_t q_q13[7],
    int32_t cp_pos_q13[SHIELD_Q15_NUM_CP][3],
    int32_t cp_jac_q13[SHIELD_Q15_NUM_CP][3][7]
) {
    int16_t R[9] = {32767, 0, 0, 0, 32767, 0, 0, 0, 32767};
    int32_t p[3] = {0, 0, 0};
    int32_t joint_pos[7][3];
    int16_t joint_axis[7][3];
    int16_t link_R[7][9];
    int32_t link_p[7][3];
    int i, j, c, k;

    for (i = 0; i < 7; ++i) {
        p[0] += ((int32_t)R[0] * kLinkOffsetsQ13[i][0] + (int32_t)R[1] * kLinkOffsetsQ13[i][1] + (int32_t)R[2] * kLinkOffsetsQ13[i][2]) >> 15;
        p[1] += ((int32_t)R[3] * kLinkOffsetsQ13[i][0] + (int32_t)R[4] * kLinkOffsetsQ13[i][1] + (int32_t)R[5] * kLinkOffsetsQ13[i][2]) >> 15;
        p[2] += ((int32_t)R[6] * kLinkOffsetsQ13[i][0] + (int32_t)R[7] * kLinkOffsetsQ13[i][1] + (int32_t)R[8] * kLinkOffsetsQ13[i][2]) >> 15;

        joint_pos[i][0] = p[0];
        joint_pos[i][1] = p[1];
        joint_pos[i][2] = p[2];

        if (kJointAxisTypeQ15[i] == 0u) {
            joint_axis[i][0] = R[2];
            joint_axis[i][1] = R[5];
            joint_axis[i][2] = R[8];
        } else if (kJointAxisTypeQ15[i] == 1u) {
            joint_axis[i][0] = R[1];
            joint_axis[i][1] = R[4];
            joint_axis[i][2] = R[7];
        } else {
            joint_axis[i][0] = (int16_t)(-R[1]);
            joint_axis[i][1] = (int16_t)(-R[4]);
            joint_axis[i][2] = (int16_t)(-R[7]);
        }

        mat3_post_rot_q15(R, kJointAxisTypeQ15[i], (int32_t)q_q13[i]);
        for (k = 0; k < 9; ++k) link_R[i][k] = R[k];
        link_p[i][0] = p[0];
        link_p[i][1] = p[1];
        link_p[i][2] = p[2];
    }

    for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
        int li = (int)kCpLinkIdxQ15[c];
        const int16_t *lR = link_R[li];
        const int32_t *lp = link_p[li];
        const int16_t *lo = kCpLocalPosQ13[c];

        cp_pos_q13[c][0] = lp[0] + (((int32_t)lR[0] * lo[0] + (int32_t)lR[1] * lo[1] + (int32_t)lR[2] * lo[2]) >> 15);
        cp_pos_q13[c][1] = lp[1] + (((int32_t)lR[3] * lo[0] + (int32_t)lR[4] * lo[1] + (int32_t)lR[5] * lo[2]) >> 15);
        cp_pos_q13[c][2] = lp[2] + (((int32_t)lR[6] * lo[0] + (int32_t)lR[7] * lo[1] + (int32_t)lR[8] * lo[2]) >> 15);

        for (j = 0; j < 7; ++j) {
            if (j <= li) {
                int32_t rx = cp_pos_q13[c][0] - joint_pos[j][0];
                int32_t ry = cp_pos_q13[c][1] - joint_pos[j][1];
                int32_t rz = cp_pos_q13[c][2] - joint_pos[j][2];
                const int16_t *ax = joint_axis[j];
                cp_jac_q13[c][0][j] = ((int32_t)ax[1] * rz - (int32_t)ax[2] * ry) >> 15;
                cp_jac_q13[c][1][j] = ((int32_t)ax[2] * rx - (int32_t)ax[0] * rz) >> 15;
                cp_jac_q13[c][2][j] = ((int32_t)ax[0] * ry - (int32_t)ax[1] * rx) >> 15;
            } else {
                cp_jac_q13[c][0][j] = 0;
                cp_jac_q13[c][1][j] = 0;
                cp_jac_q13[c][2][j] = 0;
            }
        }
    }
}

static void fk_positions_only_q15(const int32_t q_q13[7], int32_t cp_pos_q13[SHIELD_Q15_NUM_CP][3]) {
    int16_t R[9] = {32767, 0, 0, 0, 32767, 0, 0, 0, 32767};
    int32_t p[3] = {0, 0, 0};
    int16_t link_R[7][9];
    int32_t link_p[7][3];
    int i, c, k;

    for (i = 0; i < 7; ++i) {
        p[0] += ((int32_t)R[0] * kLinkOffsetsQ13[i][0] + (int32_t)R[1] * kLinkOffsetsQ13[i][1] + (int32_t)R[2] * kLinkOffsetsQ13[i][2]) >> 15;
        p[1] += ((int32_t)R[3] * kLinkOffsetsQ13[i][0] + (int32_t)R[4] * kLinkOffsetsQ13[i][1] + (int32_t)R[5] * kLinkOffsetsQ13[i][2]) >> 15;
        p[2] += ((int32_t)R[6] * kLinkOffsetsQ13[i][0] + (int32_t)R[7] * kLinkOffsetsQ13[i][1] + (int32_t)R[8] * kLinkOffsetsQ13[i][2]) >> 15;
        mat3_post_rot_q15(R, kJointAxisTypeQ15[i], q_q13[i]);
        for (k = 0; k < 9; ++k) link_R[i][k] = R[k];
        link_p[i][0] = p[0];
        link_p[i][1] = p[1];
        link_p[i][2] = p[2];
    }

    for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
        int li = (int)kCpLinkIdxQ15[c];
        const int16_t *lR = link_R[li];
        const int32_t *lp = link_p[li];
        const int16_t *lo = kCpLocalPosQ13[c];
        cp_pos_q13[c][0] = lp[0] + (((int32_t)lR[0] * lo[0] + (int32_t)lR[1] * lo[1] + (int32_t)lR[2] * lo[2]) >> 15);
        cp_pos_q13[c][1] = lp[1] + (((int32_t)lR[3] * lo[0] + (int32_t)lR[4] * lo[1] + (int32_t)lR[5] * lo[2]) >> 15);
        cp_pos_q13[c][2] = lp[2] + (((int32_t)lR[6] * lo[0] + (int32_t)lR[7] * lo[1] + (int32_t)lR[8] * lo[2]) >> 15);
    }
}

static int32_t infer_residual_mlp_int8_fixed(const int32_t feat_q12[RMLP_IN_DIM]) {
    int8_t  x_q[RMLP_IN_DIM];
    int8_t  a1_q[RMLP_HID_DIM];
    int32_t acc2 = RMLP_B2;
    int i, j;

    for (i = 0; i < RMLP_IN_DIM; ++i) {
        int64_t prod = (int64_t)feat_q12[i] * (int64_t)RMLP_INV_SX_Q8;
        int32_t qv = (int32_t)((prod >= 0) ? ((prod + (1LL << 19)) >> 20) : -((-prod + (1LL << 19)) >> 20));
        x_q[i] = (int8_t)clamp_i32(qv, -127, 127);
    }

    for (i = 0; i < RMLP_HID_DIM; ++i) {
        int32_t acc1 = RMLP_B1[i];
        const int8_t *w_row = RMLP_W1[i];
        int32_t rq;
        for (j = 0; j < RMLP_IN_DIM; ++j) {
            acc1 += (int32_t)w_row[j] * (int32_t)x_q[j];
        }
        rq = (int32_t)(((int64_t)acc1 * (int64_t)RMLP_REQ1_MULT + (1LL << (RMLP_REQ1_SHIFT - 1))) >> RMLP_REQ1_SHIFT);
        a1_q[i] = (int8_t)clamp_i32(rq, 0, 127);
        acc2 += (int32_t)RMLP_W2[i] * (int32_t)a1_q[i];
    }

    if (acc2 <= 0) {
        return 0;
    }
    return (int32_t)(((int64_t)acc2 * (int64_t)RMLP_OUT_TO_Q13_Q16 + 32768LL) >> 16);
}

void shield_q15_init(ShieldQ15State *state) {
    int j;
    for (j = 0; j < 7; ++j) {
        state->u_prev_q12[j] = 0;
    }
    state->initialized = 1u;
}

void shield_q15_step(ShieldQ15State *state, const ShieldQ15Input *in, ShieldQ15Output *out) {
    int32_t cp_pos_q13[SHIELD_Q15_NUM_CP][3];
    int32_t cp_jac_q13[SHIELD_Q15_NUM_CP][3][7];
    int32_t cp_pos_next_q13[SHIELD_Q15_NUM_CP][3];

    int32_t obs_r_safe_q13[SHIELD_Q15_MAX_OBS][SHIELD_Q15_NUM_CP];
    int32_t obs_h_cur_q13[SHIELD_Q15_MAX_OBS][SHIELD_Q15_NUM_CP];
    int16_t obs_Jn_q13[SHIELD_Q15_MAX_OBS][SHIELD_Q15_NUM_CP][7];
    int16_t obs_g_q16[SHIELD_Q15_MAX_OBS][SHIELD_Q15_NUM_CP][7];

    int32_t tab_z_safe_q13[SHIELD_Q15_NUM_CP];
    int32_t tab_h_cur_q13[SHIELD_Q15_NUM_CP];
    int16_t tab_g_q16[SHIELD_Q15_NUM_CP][7];

    int32_t u_low_q12[7];
    int32_t u_high_q12[7];
    int32_t u_q12[7];
    int32_t q_next_q13[7];
    int32_t delta_res_q13;
    uint8_t flag = 0u;
    int n_obs = (in->num_obs > (uint8_t)SHIELD_Q15_MAX_OBS) ? SHIELD_Q15_MAX_OBS : (int)in->num_obs;
    int t_max = (in->t_max_override > 0u && in->t_max_override <= 8u) ? (int)in->t_max_override : SHIELD_Q15_T_MAX;
    int o, c, j, iter;

    if (!state->initialized) {
        shield_q15_init(state);
    }

    /* 1. Dynamic acceleration-feasible velocity box [u_low, u_high] */
    for (j = 0; j < 7; ++j) {
        int32_t lo = (int32_t)state->u_prev_q12[j] - (int32_t)kDuMaxQ12[j];
        int32_t hi = (int32_t)state->u_prev_q12[j] + (int32_t)kDuMaxQ12[j];
        int32_t v_in = (int32_t)in->u_vla_q12[j];
        u_low_q12[j] = (lo > -(int32_t)kVMaxQ12[j]) ? lo : -(int32_t)kVMaxQ12[j];
        u_high_q12[j] = (hi < (int32_t)kVMaxQ12[j]) ? hi : (int32_t)kVMaxQ12[j];
        u_q12[j] = clamp_i32(v_in, u_low_q12[j], u_high_q12[j]);
        if (u_q12[j] != v_in) {
            flag |= SHIELD_Q15_FLAG_ACCEL;
        }
    }

    /* 2. Single pure-integer FK & Jacobians */
    fk_and_jacobians_q15(in->q_q13, cp_pos_q13, cp_jac_q13);

    /* 3. Top-3 obstacle & tabletop CBF terms (with integer braking distance) */
    int32_t min_h_obs_q13 = 1000000;
    int32_t max_approach_q12 = 0;
    int32_t min_ee_clear_q13 = 1000000;
    out->ee_normal_q15[0] = 0;
    out->ee_normal_q15[1] = 0;
    out->ee_normal_q15[2] = 32767;

    for (o = 0; o < n_obs; ++o) {
        for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
            int32_t dx = cp_pos_q13[c][0] - (int32_t)in->obs_pos_q13[o][0];
            int32_t dy = cp_pos_q13[c][1] - (int32_t)in->obs_pos_q13[o][1];
            int32_t dz = cp_pos_q13[c][2] - (int32_t)in->obs_pos_q13[o][2];
            uint32_t dsq = (uint32_t)(dx * dx + dy * dy + dz * dz);
            int32_t dist_q13 = (int32_t)isqrt32(dsq);
            int32_t nx_q15 = 0, ny_q15 = 0, nz_q15 = 32767;
            int32_t r_safe, raw_h;
            int32_t h_dot_cur_q12 = 0;
            int32_t approach_q12 = 0;

            if (dist_q13 > 0) {
                nx_q15 = clamp_i32((dx << 15) / dist_q13, -32767, 32767);
                ny_q15 = clamp_i32((dy << 15) / dist_q13, -32767, 32767);
                nz_q15 = clamp_i32((dz << 15) / dist_q13, -32767, 32767);
            }

            r_safe = (int32_t)in->obs_radius_q13[o] + (int32_t)kCpRadiusQ13[c] + CBF_OBS_MARGIN_Q13;
            raw_h = dist_q13 - r_safe;

            if (c == SHIELD_Q15_NUM_CP - 1 && raw_h < min_ee_clear_q13) {
                min_ee_clear_q13 = raw_h;
                out->ee_normal_q15[0] = (int16_t)nx_q15;
                out->ee_normal_q15[1] = (int16_t)ny_q15;
                out->ee_normal_q15[2] = (int16_t)nz_q15;
            }
            if (raw_h < min_h_obs_q13) {
                min_h_obs_q13 = raw_h;
            }

            obs_r_safe_q13[o][c] = r_safe;
            for (j = 0; j < 7; ++j) {
                int32_t jn_q13 = (cp_jac_q13[c][0][j] * nx_q15 + cp_jac_q13[c][1][j] * ny_q15 + cp_jac_q13[c][2][j] * nz_q15) >> 15;
                obs_Jn_q13[o][c][j] = (int16_t)clamp_i32(jn_q13, -32767, 32767);
                obs_g_q16[o][c][j] = (int16_t)clamp_i32((jn_q13 * DT_Q16) >> 13, -32767, 32767);
                h_dot_cur_q12 += (jn_q13 * (int32_t)in->dq_q12[j]) >> 13;
                approach_q12 -= (jn_q13 * (int32_t)in->u_vla_q12[j]) >> 13;
            }
            obs_h_cur_q13[o][c] = raw_h - brake_dist_q13(h_dot_cur_q12);
            if (approach_q12 > max_approach_q12) {
                max_approach_q12 = approach_q12;
            }
        }
    }

    for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
        int32_t h_dot_cur_q12 = 0;
        tab_z_safe_q13[c] = (int32_t)in->z_table_q13 + CBF_TABLE_Z_MIN_Q13 + (int32_t)kCpRadiusQ13[c];
        for (j = 0; j < 7; ++j) {
            int32_t jz_q13 = cp_jac_q13[c][2][j];
            tab_g_q16[c][j] = (int16_t)clamp_i32((jz_q13 * DT_Q16) >> 13, -32767, 32767);
            h_dot_cur_q12 += (jz_q13 * (int32_t)in->dq_q12[j]) >> 13;
        }
        tab_h_cur_q13[c] = (cp_pos_q13[c][2] - tab_z_safe_q13[c]) - brake_dist_q13(h_dot_cur_q12);
    }

    /* 4. Pure-integer INT8 Micro-Residual MLP (explicit e_track = dq - u_prev) */
    if (in->use_mlp) {
        int32_t feat_q12[RMLP_IN_DIM];
        uint32_t e_sq_scaled = 0u;
        int32_t e_norm_q12;
        for (j = 0; j < 7; ++j) {
            int32_t e_q12 = (int32_t)in->dq_q12[j] - (int32_t)state->u_prev_q12[j];
            int32_t e_s = e_q12 >> 2;
            e_sq_scaled += (uint32_t)(e_s * e_s);
            feat_q12[j] = ((int32_t)in->q_q13[j] * 1304) >> 13;
            feat_q12[7 + j] = clamp_i32(((int32_t)in->u_vla_q12[j] * (int32_t)kInvVMaxQ12[j]) >> 12, -6144, 6144);
            feat_q12[14 + j] = clamp_i32((e_q12 * (int32_t)kInvVMaxQ12[j]) >> 12, -12288, 12288);
        }
        feat_q12[21] = clamp_i32(min_h_obs_q13, -819, 4096) << 1;
        feat_q12[22] = clamp_i32(max_approach_q12, 0, 8192);
        e_norm_q12 = (int32_t)(isqrt32(e_sq_scaled) << 2);
        feat_q12[23] = (clamp_i32(e_norm_q12, 0, 24576) * 1365) >> 12;

        delta_res_q13 = clamp_i32(infer_residual_mlp_int8_fixed(feat_q12), CBF_DELTA_MIN_Q13, CBF_DELTA_MAX_Q13);
    } else {
        delta_res_q13 = (int32_t)in->static_delta_q13;
    }
    out->delta_res_q13 = (int16_t)delta_res_q13;

    /* 5. Fixed-step alternating projection with [u_low, u_high] INSIDE loop */
    for (iter = 0; iter < t_max; ++iter) {
        uint8_t any_viol = 0u;
        for (j = 0; j < 7; ++j) {
            q_next_q13[j] = (int32_t)in->q_q13[j] + ((u_q12[j] * DT_Q15) >> 14);
        }
        fk_positions_only_q15(q_next_q13, cp_pos_next_q13);

        /* 5a) Top-3 obstacle CBF half-spaces */
        for (o = 0; o < n_obs; ++o) {
            for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
                int32_t dx = cp_pos_next_q13[c][0] - (int32_t)in->obs_pos_q13[o][0];
                int32_t dy = cp_pos_next_q13[c][1] - (int32_t)in->obs_pos_q13[o][1];
                int32_t dz = cp_pos_next_q13[c][2] - (int32_t)in->obs_pos_q13[o][2];
                int32_t h_dot_next_q12 = 0;
                int32_t h_next_q13, rhs_q13, viol_q13;
                for (j = 0; j < 7; ++j) h_dot_next_q12 += ((int32_t)obs_Jn_q13[o][c][j] * u_q12[j]) >> 13;
                h_next_q13 = ((int32_t)isqrt32((uint32_t)(dx * dx + dy * dy + dz * dz)) - obs_r_safe_q13[o][c]) - brake_dist_q13(h_dot_next_q12);
                rhs_q13 = ((obs_h_cur_q13[o][c] * ONE_MINUS_GAMMA_Q15) >> 15) + delta_res_q13;
                viol_q13 = rhs_q13 - h_next_q13;
                if (viol_q13 > 0) {
                    int32_t denom_q32 = 4295;
                    int64_t coeff_q22;
                    for (j = 0; j < 7; ++j) {
                        int32_t gj = (int32_t)obs_g_q16[o][c][j];
                        denom_q32 += gj * gj;
                    }
                    coeff_q22 = ((int64_t)viol_q13 << 22) / (int64_t)denom_q32;
                    for (j = 0; j < 7; ++j) {
                        u_q12[j] += (int32_t)((coeff_q22 * (int64_t)obs_g_q16[o][c][j]) >> 7);
                    }
                    flag |= SHIELD_Q15_FLAG_CBF;
                    any_viol = 1u;
                }
            }
        }

        /* 5b) Tabletop plane CBF half-spaces */
        for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
            int32_t h_dot_next_q12 = 0;
            int32_t h_next_q13, rhs_q13, viol_q13;
            for (j = 0; j < 7; ++j) h_dot_next_q12 += (cp_jac_q13[c][2][j] * u_q12[j]) >> 13;
            h_next_q13 = (cp_pos_next_q13[c][2] - tab_z_safe_q13[c]) - brake_dist_q13(h_dot_next_q12);
            rhs_q13 = ((tab_h_cur_q13[c] * ONE_MINUS_GAMMA_Q15) >> 15) + delta_res_q13;
            viol_q13 = rhs_q13 - h_next_q13;
            if (viol_q13 > 0) {
                int32_t denom_q32 = 4295;
                int64_t coeff_q22;
                for (j = 0; j < 7; ++j) {
                    int32_t gj = (int32_t)tab_g_q16[c][j];
                    denom_q32 += gj * gj;
                }
                coeff_q22 = ((int64_t)viol_q13 << 22) / (int64_t)denom_q32;
                for (j = 0; j < 7; ++j) {
                    u_q12[j] += (int32_t)((coeff_q22 * (int64_t)tab_g_q16[c][j]) >> 7);
                }
                flag |= SHIELD_Q15_FLAG_CBF;
                any_viol = 1u;
            }
        }

        /* 5c) Joint position limit CBFs + Dynamic Acceleration Box INSIDE loop */
        for (j = 0; j < 7; ++j) {
            int32_t qn_q13 = (int32_t)in->q_q13[j] + ((u_q12[j] * DT_Q15) >> 14);
            int32_t viol_lo = (((int32_t)in->q_q13[j] - (int32_t)kQMinQ13[j]) >> 1) - (qn_q13 - (int32_t)kQMinQ13[j]);
            int32_t viol_hi, uc;
            if (viol_lo > 0) {
                u_q12[j] += viol_lo * 50;
                flag |= SHIELD_Q15_FLAG_CBF;
                any_viol = 1u;
            }
            viol_hi = (((int32_t)kQMaxQ13[j] - (int32_t)in->q_q13[j]) >> 1) - ((int32_t)kQMaxQ13[j] - qn_q13);
            if (viol_hi > 0) {
                u_q12[j] -= viol_hi * 50;
                flag |= SHIELD_Q15_FLAG_CBF;
                any_viol = 1u;
            }
            uc = clamp_i32(u_q12[j], u_low_q12[j], u_high_q12[j]);
            if (uc != u_q12[j]) {
                flag |= SHIELD_Q15_FLAG_ACCEL;
            }
            u_q12[j] = uc;
        }

        if (!any_viol) {
            break;
        }
    }

    /* 6. Dual Active-Constraint Joint Safe Retreat Fallback (Pure-Integer Gram-Schmidt) */
    for (j = 0; j < 7; ++j) {
        q_next_q13[j] = (int32_t)in->q_q13[j] + ((u_q12[j] * DT_Q15) >> 14);
    }
    fk_positions_only_q15(q_next_q13, cp_pos_next_q13);

    {
        int32_t viol1_q13 = 0, viol2_q13 = 0;
        const int16_t *g1_q16 = NULL;
        const int16_t *g2_q16 = NULL;

        for (o = 0; o < n_obs; ++o) {
            for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
                int32_t dx = cp_pos_next_q13[c][0] - (int32_t)in->obs_pos_q13[o][0];
                int32_t dy = cp_pos_next_q13[c][1] - (int32_t)in->obs_pos_q13[o][1];
                int32_t dz = cp_pos_next_q13[c][2] - (int32_t)in->obs_pos_q13[o][2];
                int32_t h_dot_next_q12 = 0;
                int32_t h_next_q13, viol_q13;
                for (j = 0; j < 7; ++j) h_dot_next_q12 += ((int32_t)obs_Jn_q13[o][c][j] * u_q12[j]) >> 13;
                h_next_q13 = ((int32_t)isqrt32((uint32_t)(dx * dx + dy * dy + dz * dz)) - obs_r_safe_q13[o][c]) - brake_dist_q13(h_dot_next_q12);
                viol_q13 = (((obs_h_cur_q13[o][c] * ONE_MINUS_GAMMA_Q15) >> 15) + delta_res_q13) - h_next_q13;
                if (viol_q13 > viol1_q13) {
                    viol2_q13 = viol1_q13;
                    g2_q16 = g1_q16;
                    viol1_q13 = viol_q13;
                    g1_q16 = obs_g_q16[o][c];
                } else if (viol_q13 > viol2_q13) {
                    viol2_q13 = viol_q13;
                    g2_q16 = obs_g_q16[o][c];
                }
            }
        }
        for (c = 0; c < SHIELD_Q15_NUM_CP; ++c) {
            int32_t h_dot_next_q12 = 0;
            int32_t h_next_q13, viol_q13;
            for (j = 0; j < 7; ++j) h_dot_next_q12 += (cp_jac_q13[c][2][j] * u_q12[j]) >> 13;
            h_next_q13 = (cp_pos_next_q13[c][2] - tab_z_safe_q13[c]) - brake_dist_q13(h_dot_next_q12);
            viol_q13 = (((tab_h_cur_q13[c] * ONE_MINUS_GAMMA_Q15) >> 15) + delta_res_q13) - h_next_q13;
            if (viol_q13 > viol1_q13) {
                viol2_q13 = viol1_q13;
                g2_q16 = g1_q16;
                viol1_q13 = viol_q13;
                g1_q16 = tab_g_q16[c];
            } else if (viol_q13 > viol2_q13) {
                viol2_q13 = viol_q13;
                g2_q16 = tab_g_q16[c];
            }
        }

        if (viol1_q13 > 1 && g1_q16 != NULL) {
            int32_t g1_sq = 4295;
            int32_t lo_f[7], hi_f[7], u1[7];
            int64_t coeff1_q22, prog1 = 0;
            flag |= SHIELD_Q15_FLAG_FALLBACK;

            for (j = 0; j < 7; ++j) {
                int32_t u_jlo = ((int32_t)kQMinQ13[j] - (int32_t)in->q_q13[j]) * 50;
                int32_t u_jhi = ((int32_t)kQMaxQ13[j] - (int32_t)in->q_q13[j]) * 50;
                int32_t gj = (int32_t)g1_q16[j];
                lo_f[j] = (u_low_q12[j] > u_jlo) ? u_low_q12[j] : u_jlo;
                hi_f[j] = (u_high_q12[j] < u_jhi) ? u_high_q12[j] : u_jhi;
                if (lo_f[j] > hi_f[j]) {
                    lo_f[j] = u_low_q12[j];
                    hi_f[j] = u_high_q12[j];
                }
                g1_sq += gj * gj;
            }
            coeff1_q22 = ((int64_t)viol1_q13 << 22) / (int64_t)g1_sq;
            for (j = 0; j < 7; ++j) {
                u1[j] = clamp_i32(u_q12[j] + (int32_t)((coeff1_q22 * (int64_t)g1_q16[j]) >> 7), lo_f[j], hi_f[j]);
                prog1 += (int64_t)g1_q16[j] * (int64_t)(u1[j] - u_q12[j]);
            }

            if (viol2_q13 > 1 && g2_q16 != NULL) {
                int64_t dv2_acc = 0;
                int32_t v2_rem;
                for (j = 0; j < 7; ++j) dv2_acc += (int64_t)g2_q16[j] * (int64_t)(u1[j] - u_q12[j]);
                v2_rem = viol2_q13 - (int32_t)(dv2_acc >> 15);
                if (v2_rem > 1) {
                    int32_t g2_sq = 4295, dot12 = 0, g2p_sq = 4295;
                    int64_t proj_q15;
                    int32_t g2_perp[7];
                    for (j = 0; j < 7; ++j) {
                        int32_t g2j = (int32_t)g2_q16[j];
                        g2_sq += g2j * g2j;
                        dot12 += g2j * (int32_t)g1_q16[j];
                    }
                    proj_q15 = ((int64_t)dot12 << 15) / (int64_t)g1_sq;
                    for (j = 0; j < 7; ++j) {
                        int32_t gp = (int32_t)g2_q16[j] - (int32_t)((proj_q15 * (int64_t)g1_q16[j]) >> 15);
                        g2_perp[j] = clamp_i32(gp, -32767, 32767);
                        g2p_sq += g2_perp[j] * g2_perp[j];
                    }
                    if (g2p_sq > (g2_sq >> 4)) {
                        int64_t coeff2_q22 = ((int64_t)v2_rem << 22) / (int64_t)g2p_sq;
                        for (j = 0; j < 7; ++j) {
                            u_q12[j] = clamp_i32(u1[j] + (int32_t)((coeff2_q22 * (int64_t)g2_perp[j]) >> 7), lo_f[j], hi_f[j]);
                        }
                    } else {
                        for (j = 0; j < 7; ++j) {
                            u_q12[j] = clamp_i32((int32_t)state->u_prev_q12[j] >> 2, lo_f[j], hi_f[j]);
                        }
                    }
                } else {
                    for (j = 0; j < 7; ++j) u_q12[j] = u1[j];
                }
            } else {
                if (prog1 >= 0) {
                    for (j = 0; j < 7; ++j) u_q12[j] = u1[j];
                } else {
                    for (j = 0; j < 7; ++j) u_q12[j] = clamp_i32((int32_t)state->u_prev_q12[j] >> 2, u_low_q12[j], u_high_q12[j]);
                }
            }
        }
    }

    for (j = 0; j < 7; ++j) {
        out->u_safe_q12[j] = (int16_t)u_q12[j];
        state->u_prev_q12[j] = (int16_t)u_q12[j];
    }
    out->intervention_flag = flag;
}
