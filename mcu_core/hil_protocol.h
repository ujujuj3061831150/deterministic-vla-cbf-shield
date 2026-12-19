/*
 * Bidirectional USB HIL Binary Frame Protocol (Hardened Multi-Obstacle Spec)
 * Pure C99, zero dynamic memory, fixed-length little-endian packed frames.
 * Supports low-frequency (10-30 Hz) perception ZOH updates decoupled from 1 kHz shield.
 *
 * Fixed-point wire encodings (power-of-2 scales for zero-cost Q15 conversion):
 *   - Joint angles q[7]          : Q2.13 (1 rad = 8192, range [-4.0, +4.0) rad)
 *   - Joint velocities dq/u_vla  : Q3.12 (1 rad/s = 4096, range [-8.0, +8.0) rad/s)
 *   - Obstacles / z_table        : Q2.13 (1 m = 8192, range [-4.0, +4.0) m)
 *
 * Response `intervention_flag` bitmask:
 *   - bit0 (0x01): CBF half-space projection active
 *   - bit1 (0x02): Dynamic acceleration box [u_low, u_high] active
 *   - bit2 (0x04): Active Retreat Fallback triggered
 */
#ifndef HIL_PROTOCOL_H
#define HIL_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#define HIL_REQ_HEADER     0xAA55u
#define HIL_RESP_HEADER    0x55AAu
#define HIL_MAX_OBS        3

#define HIL_FLAG_CBF       0x01u
#define HIL_FLAG_ACCEL     0x02u
#define HIL_FLAG_FALLBACK  0x04u

#define HIL_Q_SCALE        8192.0f
#define HIL_VEL_SCALE      4096.0f
#define HIL_POS_SCALE      8192.0f

#if defined(_MSC_VER)
#pragma pack(push, 1)
#define HIL_PACKED
#else
#define HIL_PACKED __attribute__((packed))
#endif

/* PC -> MCU Request Frame: 76 bytes (Top-3 obstacles + tabletop plane) */
typedef struct HIL_PACKED {
    uint16_t header;                        /* 0xAA55 */
    uint16_t seq;                           /* Sequence ID (0xFFFF = state reset) */
    int16_t  q[7];                          /* Joint angles (Q2.13 rad) */
    int16_t  dq[7];                         /* Measured joint velocities (Q3.12 rad/s) */
    int16_t  u_vla[7];                      /* Raw VLA velocity command (Q3.12 rad/s) */
    uint8_t  num_obs;                       /* Active obstacles (0..3, ZOH updated) */
    uint8_t  reserved;                      /* Alignment / flags */
    int16_t  obs_pos[HIL_MAX_OBS][3];       /* Top-3 obstacle centers (Q2.13 m) */
    int16_t  obs_radius[HIL_MAX_OBS];       /* Top-3 obstacle radii (Q2.13 m) */
    int16_t  z_table;                       /* Tabletop safe plane height (Q2.13 m) */
    uint16_t crc16;                         /* CRC16-CCITT over bytes [0..73] */
} HilRequestFrame;

/* MCU -> PC Response Frame: 26 bytes */
typedef struct HIL_PACKED {
    uint16_t header;            /* 0x55AA */
    uint16_t seq;               /* Echoed Sequence ID */
    int16_t  u_safe[7];         /* Filtered safe velocity command (Q3.12 rad/s) */
    uint8_t  intervention_flag; /* bit0=CBF, bit1=AccelBox, bit2=ActiveRetreatFallback */
    uint8_t  reserved;          /* Alignment / status */
    uint32_t cycles;            /* Hardware cycle counter (DWT / mcycle / SysTick / CCOUNT) */
    uint16_t crc16;             /* CRC16-CCITT over bytes [0..23] */
} HilResponseFrame;

#if defined(_MSC_VER)
#pragma pack(pop)
#endif

/* Compile-time size verification */
typedef char hil_req_size_check[(sizeof(HilRequestFrame) == 76) ? 1 : -1];
typedef char hil_resp_size_check[(sizeof(HilResponseFrame) == 26) ? 1 : -1];

#ifdef __cplusplus
extern "C" {
#endif

uint16_t hil_crc16_ccitt(const uint8_t *data, size_t len);
int      hil_validate_request(const HilRequestFrame *req);
void     hil_finalize_response(HilResponseFrame *resp);

#ifdef __cplusplus
}
#endif

#endif /* HIL_PROTOCOL_H */
