/*
 * Shared Bare-Metal HIL Frame Dispatcher for All 4 MCU Architectures (Hardened Top-3 Obs Spec).
 *
 * Compile-time Mode Switch:
 *   -DSHIELD_MODE_Q15=0  -> MODE_FP32 (shield_fp32_step)
 *   -DSHIELD_MODE_Q15=1  -> MODE_Q15  (shield_q15_step, zero float)
 *
 * Strict Timing Guarantee:
 *   `platform_get_cycles()` wraps ONLY `shield_*_step()`.
 */
#ifndef HIL_MCU_COMMON_H
#define HIL_MCU_COMMON_H

#include <stddef.h>
#include <stdint.h>

#include "hil_protocol.h"

#ifndef SHIELD_MODE_Q15
#define SHIELD_MODE_Q15 0
#endif

#if SHIELD_MODE_Q15
#include "shield_q15.h"
static ShieldQ15State g_shield_state;
#else
#include "shield_fp32.h"
static ShieldFP32State g_shield_state;
#endif

static inline uint32_t platform_get_cycles(void);
static inline void     platform_irq_disable(void);
static inline void     platform_irq_enable(void);
static int  platform_read_byte(void);
static void platform_write_bytes(const uint8_t *buf, size_t len);

/* Blocking sync on 0xAA55 little-endian (bytes 0x55, 0xAA) and read 76-byte frame */
static int hil_receive_request(HilRequestFrame *req) {
    uint8_t *raw = (uint8_t *)req;
    uint8_t prev = 0u;
    size_t idx;

    for (;;) {
        int b = platform_read_byte();
        if (b < 0) {
            continue;
        }
        if (prev == 0x55u && (uint8_t)b == 0xAAu) {
            raw[0] = 0x55u;
            raw[1] = 0xAAu;
            break;
        }
        prev = (uint8_t)b;
    }

    for (idx = 2u; idx < sizeof(HilRequestFrame); ++idx) {
        int b;
        do {
            b = platform_read_byte();
        } while (b < 0);
        raw[idx] = (uint8_t)b;
    }
    return hil_validate_request(req);
}

static void hil_process_one_frame(const HilRequestFrame *req, HilResponseFrame *resp) {
    uint32_t c0, c1;
    int j, o;

    resp->seq = req->seq;

#if SHIELD_MODE_Q15
    if (req->seq == 0xFFFFu) {
        shield_q15_init(&g_shield_state);
        for (j = 0; j < 7; ++j) resp->u_safe[j] = 0;
        resp->intervention_flag = 0u;
        resp->cycles = 0u;
    } else {
        ShieldQ15Input in;
        ShieldQ15Output out;
        for (j = 0; j < 7; ++j) {
            in.q_q13[j] = req->q[j];
            in.dq_q12[j] = req->dq[j];
            in.u_vla_q12[j] = req->u_vla[j];
        }
        in.num_obs = req->num_obs;
        for (o = 0; o < HIL_MAX_OBS; ++o) {
            in.obs_pos_q13[o][0] = req->obs_pos[o][0];
            in.obs_pos_q13[o][1] = req->obs_pos[o][1];
            in.obs_pos_q13[o][2] = req->obs_pos[o][2];
            in.obs_radius_q13[o] = req->obs_radius[o];
        }
        in.z_table_q13 = req->z_table;
        in.use_mlp = 1u;
        in.static_delta_q13 = 0;
        in.t_max_override = 0u;

        /* Mode A (reserved==0): real-time deployment (IRQs enabled)
         * Mode B (reserved==1): offline microarchitectural isolation (IRQs disabled) */
        if (req->reserved == 1u) {
            platform_irq_disable();
            c0 = platform_get_cycles();
            shield_q15_step(&g_shield_state, &in, &out);
            c1 = platform_get_cycles();
            platform_irq_enable();
        } else {
            c0 = platform_get_cycles();
            shield_q15_step(&g_shield_state, &in, &out);
            c1 = platform_get_cycles();
        }

        for (j = 0; j < 7; ++j) resp->u_safe[j] = out.u_safe_q12[j];
        resp->intervention_flag = out.intervention_flag;
        resp->cycles = (uint32_t)(c1 - c0);
    }
#else
    if (req->seq == 0xFFFFu) {
        shield_fp32_init(&g_shield_state);
        for (j = 0; j < 7; ++j) resp->u_safe[j] = 0;
        resp->intervention_flag = 0u;
        resp->cycles = 0u;
    } else {
        ShieldFP32Input in;
        ShieldFP32Output out;
        for (j = 0; j < 7; ++j) {
            in.q[j] = (float)req->q[j] * (1.0f / HIL_Q_SCALE);
            in.dq[j] = (float)req->dq[j] * (1.0f / HIL_VEL_SCALE);
            in.u_vla[j] = (float)req->u_vla[j] * (1.0f / HIL_VEL_SCALE);
        }
        in.num_obs = req->num_obs;
        for (o = 0; o < HIL_MAX_OBS; ++o) {
            in.obs_pos[o][0] = (float)req->obs_pos[o][0] * (1.0f / HIL_POS_SCALE);
            in.obs_pos[o][1] = (float)req->obs_pos[o][1] * (1.0f / HIL_POS_SCALE);
            in.obs_pos[o][2] = (float)req->obs_pos[o][2] * (1.0f / HIL_POS_SCALE);
            in.obs_radius[o] = (float)req->obs_radius[o] * (1.0f / HIL_POS_SCALE);
        }
        in.z_table = (float)req->z_table * (1.0f / HIL_POS_SCALE);
        in.use_mlp = 1u;
        in.static_delta_res = 0.0f;
        in.t_max_override = 0u;

        /* Mode A (reserved==0): real-time deployment (IRQs enabled)
         * Mode B (reserved==1): offline microarchitectural isolation (IRQs disabled) */
        if (req->reserved == 1u) {
            platform_irq_disable();
            c0 = platform_get_cycles();
            shield_fp32_step(&g_shield_state, &in, &out);
            c1 = platform_get_cycles();
            platform_irq_enable();
        } else {
            c0 = platform_get_cycles();
            shield_fp32_step(&g_shield_state, &in, &out);
            c1 = platform_get_cycles();
        }

        for (j = 0; j < 7; ++j) {
            float scaled = out.u_safe[j] * HIL_VEL_SCALE;
            int32_t qv = (int32_t)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
            if (qv > 32767) qv = 32767;
            if (qv < -32767) qv = -32767;
            resp->u_safe[j] = (int16_t)qv;
        }
        resp->intervention_flag = out.intervention_flag;
        resp->cycles = (uint32_t)(c1 - c0);
    }
#endif

    hil_finalize_response(resp);
    platform_write_bytes((const uint8_t *)resp, sizeof(HilResponseFrame));
}

static void hil_main_loop(void) {
    HilRequestFrame req;
    HilResponseFrame resp;
    for (;;) {
        if (hil_receive_request(&req)) {
            hil_process_one_frame(&req, &resp);
        }
    }
}

#endif /* HIL_MCU_COMMON_H */
