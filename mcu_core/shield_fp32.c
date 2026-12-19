/*
 * MCU-Level VLA Physical Safety Shield — Hardened Bare-Metal C99 FP32 Implementation
 * Zero malloc/free, zero external dependencies.
 */
#include "shield_fp32.h"
#include "residual_mlp_weights.h"

#include <math.h>
#include <stddef.h>

static const float kLinkOffsets[7][3] = {
    { 0.0000f, 0.0f, 0.3330f},
    { 0.0000f, 0.0f, 0.0000f},
    { 0.0000f, 0.0f, 0.3160f},
    { 0.0825f, 0.0f, 0.0000f},
    {-0.0825f, 0.0f, 0.3840f},
    { 0.0000f, 0.0f, 0.0000f},
    { 0.0880f, 0.0f, 0.0000f},
};

/* Axis encoding: 0 = +Z, 1 = +Y, 2 = -Y */
static const uint8_t kJointAxisType[7] = {0, 1, 0, 2, 0, 1, 0};

static const float kQMin[7] = {-2.8973f, -1.7628f, -2.8973f, -3.0718f, -2.8973f, -0.0175f, -2.8973f};
static const float kQMax[7] = { 2.8973f,  1.7628f,  2.8973f, -0.0698f,  2.8973f,  3.7525f,  2.8973f};
static const float kVMax[7] = { 1.8000f,  1.8000f,  1.8000f,  1.8000f,  2.2000f,  2.2000f,  2.2000f};
static const float kAMax[7] = {30.0000f, 30.0000f, 30.0000f, 30.0000f, 35.0000f, 35.0000f, 35.0000f};

static const uint8_t kCpLinkIdx[SHIELD_NUM_CP] = {3, 3, 4, 6, 6};
static const float   kCpLocalPos[SHIELD_NUM_CP][3] = {
    { 0.000f, 0.0f,  0.000f},
    {-0.041f, 0.0f,  0.190f},
    { 0.000f, 0.0f, -0.050f},
    { 0.000f, 0.0f,  0.040f},
    { 0.000f, 0.0f,  0.140f},
};
static const float kCpRadius[SHIELD_NUM_CP] = {0.054f, 0.056f, 0.054f, 0.040f, 0.032f};

#define CBF_DT          0.01f
#define CBF_INV_DT      100.0f
#define CBF_GAMMA_OBS   0.35f
#define CBF_GAMMA_TAB   0.35f
#define CBF_GAMMA_JNT   0.50f
#define CBF_OBS_MARGIN  0.018f
#define CBF_TABLE_Z_MIN 0.040f
#define CBF_INV_2AEFF   (1.0f / 12.0f) /* a_eff = 6.0 m/s^2 */
#define CBF_DELTA_MIN   0.0025f
#define CBF_DELTA_MAX   0.0260f
#define CBF_EPS         1e-6f
#define INV_PI_F        0.318309886f

static inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline float brake_dist_f(float h_dot) {
    return (h_dot < 0.0f) ? (h_dot * h_dot * CBF_INV_2AEFF) : 0.0f;
}

static void mat3_post_rot(float R[9], uint8_t axis_type, float angle) {
    float c = cosf(angle);
    float s = sinf(angle);
    int r;
    if (axis_type == 0u) {
        for (r = 0; r < 3; ++r) {
            float r0 = R[3 * r + 0];
            float r1 = R[3 * r + 1];
            R[3 * r + 0] = c * r0 + s * r1;
            R[3 * r + 1] = -s * r0 + c * r1;
        }
    } else {
        if (axis_type == 2u) {
            s = -s;
        }
        for (r = 0; r < 3; ++r) {
            float r0 = R[3 * r + 0];
            float r2 = R[3 * r + 2];
            R[3 * r + 0] = c * r0 - s * r2;
            R[3 * r + 2] = s * r0 + c * r2;
        }
    }
}

static void fk_and_jacobians_fp32(
    const float q[7],
    float cp_pos[SHIELD_NUM_CP][3],
    float cp_jac[SHIELD_NUM_CP][3][7]
) {
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float p[3] = {0, 0, 0};
    float joint_pos[7][3];
    float joint_axis[7][3];
    float link_R[7][9];
    float link_p[7][3];
    int i, j, c, k;

    for (i = 0; i < 7; ++i) {
        p[0] += R[0] * kLinkOffsets[i][0] + R[1] * kLinkOffsets[i][1] + R[2] * kLinkOffsets[i][2];
        p[1] += R[3] * kLinkOffsets[i][0] + R[4] * kLinkOffsets[i][1] + R[5] * kLinkOffsets[i][2];
        p[2] += R[6] * kLinkOffsets[i][0] + R[7] * kLinkOffsets[i][1] + R[8] * kLinkOffsets[i][2];

        joint_pos[i][0] = p[0];
        joint_pos[i][1] = p[1];
        joint_pos[i][2] = p[2];

        if (kJointAxisType[i] == 0u) {
            joint_axis[i][0] = R[2];
            joint_axis[i][1] = R[5];
            joint_axis[i][2] = R[8];
        } else if (kJointAxisType[i] == 1u) {
            joint_axis[i][0] = R[1];
            joint_axis[i][1] = R[4];
            joint_axis[i][2] = R[7];
        } else {
            joint_axis[i][0] = -R[1];
            joint_axis[i][1] = -R[4];
            joint_axis[i][2] = -R[7];
        }

        mat3_post_rot(R, kJointAxisType[i], q[i]);
        for (k = 0; k < 9; ++k) link_R[i][k] = R[k];
        link_p[i][0] = p[0];
        link_p[i][1] = p[1];
        link_p[i][2] = p[2];
    }

    for (c = 0; c < SHIELD_NUM_CP; ++c) {
        int li = (int)kCpLinkIdx[c];
        const float *lR = link_R[li];
        const float *lp = link_p[li];
        const float *lo = kCpLocalPos[c];

        cp_pos[c][0] = lp[0] + lR[0] * lo[0] + lR[1] * lo[1] + lR[2] * lo[2];
        cp_pos[c][1] = lp[1] + lR[3] * lo[0] + lR[4] * lo[1] + lR[5] * lo[2];
        cp_pos[c][2] = lp[2] + lR[6] * lo[0] + lR[7] * lo[1] + lR[8] * lo[2];

        for (j = 0; j < 7; ++j) {
            if (j <= li) {
                float rx = cp_pos[c][0] - joint_pos[j][0];
                float ry = cp_pos[c][1] - joint_pos[j][1];
                float rz = cp_pos[c][2] - joint_pos[j][2];
                const float *ax = joint_axis[j];
                cp_jac[c][0][j] = ax[1] * rz - ax[2] * ry;
                cp_jac[c][1][j] = ax[2] * rx - ax[0] * rz;
                cp_jac[c][2][j] = ax[0] * ry - ax[1] * rx;
            } else {
                cp_jac[c][0][j] = 0.0f;
                cp_jac[c][1][j] = 0.0f;
                cp_jac[c][2][j] = 0.0f;
            }
        }
    }
}

static void fk_positions_only_fp32(const float q[7], float cp_pos[SHIELD_NUM_CP][3]) {
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float p[3] = {0, 0, 0};
    float link_R[7][9];
    float link_p[7][3];
    int i, c, k;

    for (i = 0; i < 7; ++i) {
        p[0] += R[0] * kLinkOffsets[i][0] + R[1] * kLinkOffsets[i][1] + R[2] * kLinkOffsets[i][2];
        p[1] += R[3] * kLinkOffsets[i][0] + R[4] * kLinkOffsets[i][1] + R[5] * kLinkOffsets[i][2];
        p[2] += R[6] * kLinkOffsets[i][0] + R[7] * kLinkOffsets[i][1] + R[8] * kLinkOffsets[i][2];
        mat3_post_rot(R, kJointAxisType[i], q[i]);
        for (k = 0; k < 9; ++k) link_R[i][k] = R[k];
        link_p[i][0] = p[0];
        link_p[i][1] = p[1];
        link_p[i][2] = p[2];
    }

    for (c = 0; c < SHIELD_NUM_CP; ++c) {
        int li = (int)kCpLinkIdx[c];
        const float *lR = link_R[li];
        const float *lp = link_p[li];
        const float *lo = kCpLocalPos[c];
        cp_pos[c][0] = lp[0] + lR[0] * lo[0] + lR[1] * lo[1] + lR[2] * lo[2];
        cp_pos[c][1] = lp[1] + lR[3] * lo[0] + lR[4] * lo[1] + lR[5] * lo[2];
        cp_pos[c][2] = lp[2] + lR[6] * lo[0] + lR[7] * lo[1] + lR[8] * lo[2];
    }
}

static float infer_residual_mlp_int8(const float feat[RMLP_IN_DIM]) {
    int8_t  x_q[RMLP_IN_DIM];
    int8_t  a1_q[RMLP_HID_DIM];
    int32_t acc2 = RMLP_B2;
    int i, j;

    for (i = 0; i < RMLP_IN_DIM; ++i) {
        float scaled = feat[i] * RMLP_INV_SX_F;
        int32_t qv = (int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        x_q[i] = (int8_t)qv;
    }

    for (i = 0; i < RMLP_HID_DIM; ++i) {
        int32_t acc1 = RMLP_B1[i];
        const int8_t *w_row = RMLP_W1[i];
        int32_t rq;
        for (j = 0; j < RMLP_IN_DIM; ++j) {
            acc1 += (int32_t)w_row[j] * (int32_t)x_q[j];
        }
        rq = (int32_t)(((int64_t)acc1 * (int64_t)RMLP_REQ1_MULT + (1LL << (RMLP_REQ1_SHIFT - 1))) >> RMLP_REQ1_SHIFT);
        if (rq < 0) rq = 0;
        if (rq > 127) rq = 127;
        a1_q[i] = (int8_t)rq;
        acc2 += (int32_t)RMLP_W2[i] * (int32_t)a1_q[i];
    }

    if (acc2 <= 0) {
        return 0.0f;
    }
    return (float)acc2 * RMLP_OUT_SCALE_F;
}

void shield_fp32_init(ShieldFP32State *state) {
    int j;
    for (j = 0; j < 7; ++j) {
        state->u_prev[j] = 0.0f;
    }
    state->initialized = 1u;
}

void shield_fp32_step(ShieldFP32State *state, const ShieldFP32Input *in, ShieldFP32Output *out) {
    float cp_pos[SHIELD_NUM_CP][3];
    float cp_jac[SHIELD_NUM_CP][3][7];
    float cp_pos_next[SHIELD_NUM_CP][3];

    float obs_r_safe[SHIELD_MAX_OBS][SHIELD_NUM_CP];
    float obs_h_cur[SHIELD_MAX_OBS][SHIELD_NUM_CP];
    float obs_Jn[SHIELD_MAX_OBS][SHIELD_NUM_CP][7];
    float obs_g[SHIELD_MAX_OBS][SHIELD_NUM_CP][7];

    float tab_z_safe[SHIELD_NUM_CP];
    float tab_h_cur[SHIELD_NUM_CP];
    float tab_g[SHIELD_NUM_CP][7];

    float u_low[7];
    float u_high[7];
    float u[7];
    float q_next[7];
    float delta_res;
    uint8_t flag = 0u;
    int n_obs = (in->num_obs > (uint8_t)SHIELD_MAX_OBS) ? SHIELD_MAX_OBS : (int)in->num_obs;
    int t_max = (in->t_max_override > 0u && in->t_max_override <= 8u) ? (int)in->t_max_override : SHIELD_T_MAX;
    int o, c, j, iter;

    if (!state->initialized) {
        shield_fp32_init(state);
    }

    /* 1. Construct dynamic acceleration-limited feasible velocity box [u_low, u_high] */
    for (j = 0; j < 7; ++j) {
        float du_max = kAMax[j] * CBF_DT;
        float lo = state->u_prev[j] - du_max;
        float hi = state->u_prev[j] + du_max;
        u_low[j] = (lo > -kVMax[j]) ? lo : -kVMax[j];
        u_high[j] = (hi < kVMax[j]) ? hi : kVMax[j];
        u[j] = clampf(in->u_vla[j], u_low[j], u_high[j]);
        if (fabsf(u[j] - in->u_vla[j]) > 1e-7f) {
            flag |= SHIELD_FLAG_ACCEL;
        }
    }

    /* 2. Single analytical FK & Jacobians */
    fk_and_jacobians_fp32(in->q, cp_pos, cp_jac);

    /* 3. Precompute Top-3 obstacle & tabletop CBF terms (with braking distance) */
    float min_h_obs = 1e9f;
    float max_approach = 0.0f;
    float min_ee_clear = 1e9f;
    out->ee_normal[0] = 0.0f;
    out->ee_normal[1] = 0.0f;
    out->ee_normal[2] = 1.0f;

    for (o = 0; o < n_obs; ++o) {
        for (c = 0; c < SHIELD_NUM_CP; ++c) {
            float dx = cp_pos[c][0] - in->obs_pos[o][0];
            float dy = cp_pos[c][1] - in->obs_pos[o][1];
            float dz = cp_pos[c][2] - in->obs_pos[o][2];
            float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            float inv_d = (dist > 1e-6f) ? (1.0f / dist) : 1e6f;
            float nx = dx * inv_d;
            float ny = dy * inv_d;
            float nz = dz * inv_d;
            float r_safe = in->obs_radius[o] + kCpRadius[c] + CBF_OBS_MARGIN;
            float raw_h = dist - r_safe;
            float h_dot_cur = 0.0f;
            float approach = 0.0f;

            if (c == SHIELD_NUM_CP - 1 && raw_h < min_ee_clear) {
                min_ee_clear = raw_h;
                out->ee_normal[0] = nx;
                out->ee_normal[1] = ny;
                out->ee_normal[2] = nz;
            }
            if (raw_h < min_h_obs) {
                min_h_obs = raw_h;
            }

            obs_r_safe[o][c] = r_safe;
            for (j = 0; j < 7; ++j) {
                float jn = cp_jac[c][0][j] * nx + cp_jac[c][1][j] * ny + cp_jac[c][2][j] * nz;
                obs_Jn[o][c][j] = jn;
                obs_g[o][c][j] = CBF_DT * jn;
                h_dot_cur += jn * in->dq[j];
                approach -= jn * in->u_vla[j];
            }
            obs_h_cur[o][c] = raw_h - brake_dist_f(h_dot_cur);
            if (approach > max_approach) {
                max_approach = approach;
            }
        }
    }

    for (c = 0; c < SHIELD_NUM_CP; ++c) {
        float h_dot_cur = 0.0f;
        tab_z_safe[c] = in->z_table + CBF_TABLE_Z_MIN + kCpRadius[c];
        for (j = 0; j < 7; ++j) {
            float jz = cp_jac[c][2][j];
            tab_g[c][j] = CBF_DT * jz;
            h_dot_cur += jz * in->dq[j];
        }
        tab_h_cur[c] = (cp_pos[c][2] - tab_z_safe[c]) - brake_dist_f(h_dot_cur);
    }

    /* 4. Dynamic residual safety margin via INT8 Micro-Residual MLP (explicit e_track = dq - u_prev) */
    if (in->use_mlp) {
        float feat[RMLP_IN_DIM];
        float e_sq = 0.0f;
        for (j = 0; j < 7; ++j) {
            float e_tr = in->dq[j] - state->u_prev[j];
            e_sq += e_tr * e_tr;
            feat[j] = in->q[j] * INV_PI_F;
            feat[7 + j] = clampf(in->u_vla[j] / kVMax[j], -1.5f, 1.5f);
            feat[14 + j] = clampf(e_tr / kVMax[j], -3.0f, 3.0f);
        }
        feat[21] = clampf(min_h_obs, -0.1f, 0.5f) * 4.0f;
        feat[22] = clampf(max_approach, 0.0f, 2.0f);
        feat[23] = clampf(sqrtf(e_sq), 0.0f, 6.0f) * (1.0f / 3.0f);

        delta_res = clampf(infer_residual_mlp_int8(feat), CBF_DELTA_MIN, CBF_DELTA_MAX);
    } else {
        delta_res = in->static_delta_res;
    }
    out->delta_res = delta_res;

    /* 5. Fixed-step alternating projection with [u_low, u_high] INSIDE the loop */
    for (iter = 0; iter < t_max; ++iter) {
        uint8_t any_viol = 0u;
        for (j = 0; j < 7; ++j) {
            q_next[j] = in->q[j] + CBF_DT * u[j];
        }
        fk_positions_only_fp32(q_next, cp_pos_next);

        /* 5a) Top-3 obstacle CBF half-spaces */
        for (o = 0; o < n_obs; ++o) {
            for (c = 0; c < SHIELD_NUM_CP; ++c) {
                float dx = cp_pos_next[c][0] - in->obs_pos[o][0];
                float dy = cp_pos_next[c][1] - in->obs_pos[o][1];
                float dz = cp_pos_next[c][2] - in->obs_pos[o][2];
                float h_dot_next = 0.0f;
                float h_next, rhs, viol;
                for (j = 0; j < 7; ++j) h_dot_next += obs_Jn[o][c][j] * u[j];
                h_next = (sqrtf(dx * dx + dy * dy + dz * dz) - obs_r_safe[o][c]) - brake_dist_f(h_dot_next);
                rhs = (1.0f - CBF_GAMMA_OBS) * obs_h_cur[o][c] + delta_res;
                viol = rhs - h_next;
                if (viol > 0.0f) {
                    float denom = CBF_EPS;
                    float coeff;
                    for (j = 0; j < 7; ++j) denom += obs_g[o][c][j] * obs_g[o][c][j];
                    coeff = viol / denom;
                    for (j = 0; j < 7; ++j) u[j] += coeff * obs_g[o][c][j];
                    flag |= SHIELD_FLAG_CBF;
                    any_viol = 1u;
                }
            }
        }

        /* 5b) Tabletop plane CBF half-spaces */
        for (c = 0; c < SHIELD_NUM_CP; ++c) {
            float h_dot_next = 0.0f;
            float h_next, rhs, viol;
            for (j = 0; j < 7; ++j) h_dot_next += cp_jac[c][2][j] * u[j];
            h_next = (cp_pos_next[c][2] - tab_z_safe[c]) - brake_dist_f(h_dot_next);
            rhs = (1.0f - CBF_GAMMA_TAB) * tab_h_cur[c] + delta_res;
            viol = rhs - h_next;
            if (viol > 0.0f) {
                float denom = CBF_EPS;
                float coeff;
                for (j = 0; j < 7; ++j) denom += tab_g[c][j] * tab_g[c][j];
                coeff = viol / denom;
                for (j = 0; j < 7; ++j) u[j] += coeff * tab_g[c][j];
                flag |= SHIELD_FLAG_CBF;
                any_viol = 1u;
            }
        }

        /* 5c) Joint position limit CBFs + Dynamic Acceleration Box [u_low, u_high] INSIDE loop */
        for (j = 0; j < 7; ++j) {
            float qn = in->q[j] + CBF_DT * u[j];
            float viol_lo = (1.0f - CBF_GAMMA_JNT) * (in->q[j] - kQMin[j]) - (qn - kQMin[j]);
            float viol_hi, uc;
            if (viol_lo > 0.0f) {
                u[j] += viol_lo * CBF_INV_DT;
                flag |= SHIELD_FLAG_CBF;
                any_viol = 1u;
            }
            viol_hi = (1.0f - CBF_GAMMA_JNT) * (kQMax[j] - in->q[j]) - (kQMax[j] - qn);
            if (viol_hi > 0.0f) {
                u[j] -= viol_hi * CBF_INV_DT;
                flag |= SHIELD_FLAG_CBF;
                any_viol = 1u;
            }
            uc = clampf(u[j], u_low[j], u_high[j]);
            if (fabsf(uc - u[j]) > 1e-7f) {
                flag |= SHIELD_FLAG_ACCEL;
            }
            u[j] = uc;
        }

        if (!any_viol) {
            break;
        }
    }

    /* 6. Dual Active-Constraint Joint Safe Retreat Fallback (Gram-Schmidt Orthogonalization) */
    for (j = 0; j < 7; ++j) {
        q_next[j] = in->q[j] + CBF_DT * u[j];
    }
    fk_positions_only_fp32(q_next, cp_pos_next);

    {
        float viol1 = 0.0f, viol2 = 0.0f;
        const float *g1 = NULL;
        const float *g2 = NULL;

        for (o = 0; o < n_obs; ++o) {
            for (c = 0; c < SHIELD_NUM_CP; ++c) {
                float dx = cp_pos_next[c][0] - in->obs_pos[o][0];
                float dy = cp_pos_next[c][1] - in->obs_pos[o][1];
                float dz = cp_pos_next[c][2] - in->obs_pos[o][2];
                float h_dot_next = 0.0f;
                float h_next, viol;
                for (j = 0; j < 7; ++j) h_dot_next += obs_Jn[o][c][j] * u[j];
                h_next = (sqrtf(dx * dx + dy * dy + dz * dz) - obs_r_safe[o][c]) - brake_dist_f(h_dot_next);
                viol = ((1.0f - CBF_GAMMA_OBS) * obs_h_cur[o][c] + delta_res) - h_next;
                if (viol > viol1) {
                    viol2 = viol1;
                    g2 = g1;
                    viol1 = viol;
                    g1 = obs_g[o][c];
                } else if (viol > viol2) {
                    viol2 = viol;
                    g2 = obs_g[o][c];
                }
            }
        }
        for (c = 0; c < SHIELD_NUM_CP; ++c) {
            float h_dot_next = 0.0f;
            float h_next, viol;
            for (j = 0; j < 7; ++j) h_dot_next += cp_jac[c][2][j] * u[j];
            h_next = (cp_pos_next[c][2] - tab_z_safe[c]) - brake_dist_f(h_dot_next);
            viol = ((1.0f - CBF_GAMMA_TAB) * tab_h_cur[c] + delta_res) - h_next;
            if (viol > viol1) {
                viol2 = viol1;
                g2 = g1;
                viol1 = viol;
                g1 = tab_g[c];
            } else if (viol > viol2) {
                viol2 = viol;
                g2 = tab_g[c];
            }
        }

        if (viol1 > 1e-4f && g1 != NULL) {
            float g1_sq = CBF_EPS;
            float lo_f[7], hi_f[7], u1[7];
            float coeff1, prog1 = 0.0f;
            flag |= SHIELD_FLAG_FALLBACK;

            for (j = 0; j < 7; ++j) {
                float u_jlo = (kQMin[j] - in->q[j]) * CBF_INV_DT;
                float u_jhi = (kQMax[j] - in->q[j]) * CBF_INV_DT;
                lo_f[j] = (u_low[j] > u_jlo) ? u_low[j] : u_jlo;
                hi_f[j] = (u_high[j] < u_jhi) ? u_high[j] : u_jhi;
                if (lo_f[j] > hi_f[j]) {
                    lo_f[j] = u_low[j];
                    hi_f[j] = u_high[j];
                }
                g1_sq += g1[j] * g1[j];
            }
            coeff1 = viol1 / g1_sq;
            for (j = 0; j < 7; ++j) {
                u1[j] = clampf(u[j] + coeff1 * g1[j], lo_f[j], hi_f[j]);
                prog1 += g1[j] * (u1[j] - u[j]);
            }

            if (viol2 > 1e-4f && g2 != NULL) {
                float dv2 = 0.0f, v2_rem;
                for (j = 0; j < 7; ++j) dv2 += g2[j] * (u1[j] - u[j]);
                v2_rem = viol2 - dv2;
                if (v2_rem > 1e-4f) {
                    float g2_sq = CBF_EPS, dot12 = 0.0f, g2p_sq = CBF_EPS;
                    float proj_c, g2_perp[7];
                    for (j = 0; j < 7; ++j) {
                        g2_sq += g2[j] * g2[j];
                        dot12 += g2[j] * g1[j];
                    }
                    proj_c = dot12 / g1_sq;
                    for (j = 0; j < 7; ++j) {
                        g2_perp[j] = g2[j] - proj_c * g1[j];
                        g2p_sq += g2_perp[j] * g2_perp[j];
                    }
                    if (g2p_sq > 0.0625f * g2_sq) {
                        float coeff2 = v2_rem / g2p_sq;
                        for (j = 0; j < 7; ++j) {
                            u[j] = clampf(u1[j] + coeff2 * g2_perp[j], lo_f[j], hi_f[j]);
                        }
                    } else {
                        for (j = 0; j < 7; ++j) {
                            u[j] = clampf(0.25f * state->u_prev[j], lo_f[j], hi_f[j]);
                        }
                    }
                } else {
                    for (j = 0; j < 7; ++j) u[j] = u1[j];
                }
            } else {
                if (prog1 > -1e-6f) {
                    for (j = 0; j < 7; ++j) u[j] = u1[j];
                } else {
                    for (j = 0; j < 7; ++j) u[j] = clampf(0.25f * state->u_prev[j], u_low[j], u_high[j]);
                }
            }
        }
    }

    for (j = 0; j < 7; ++j) {
        out->u_safe[j] = u[j];
        state->u_prev[j] = u[j];
    }
    out->intervention_flag = flag;
}
