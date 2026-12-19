/*
 * Bidirectional USB HIL Binary Frame Protocol Implementation (Pure C99)
 */
#include "hil_protocol.h"

uint16_t hil_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    size_t i;
    int bit;
    for (i = 0; i < len; ++i) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (bit = 0; bit < 8; ++bit) {
            if ((crc & 0x8000u) != 0u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

int hil_validate_request(const HilRequestFrame *req) {
    uint16_t expected;
    if (req == NULL) {
        return 0;
    }
    if (req->header != HIL_REQ_HEADER) {
        return 0;
    }
    if (req->num_obs > (uint8_t)HIL_MAX_OBS) {
        return 0;
    }
    expected = hil_crc16_ccitt((const uint8_t *)req, sizeof(HilRequestFrame) - sizeof(uint16_t));
    return (expected == req->crc16) ? 1 : 0;
}

void hil_finalize_response(HilResponseFrame *resp) {
    if (resp == NULL) {
        return;
    }
    resp->header = HIL_RESP_HEADER;
    resp->reserved = 0u;
    resp->crc16 = hil_crc16_ccitt((const uint8_t *)resp, sizeof(HilResponseFrame) - sizeof(uint16_t));
}
