/*
 * ESP32-S3 (Xtensa LX7 @ 240 MHz, FPU + PIE) USB HIL Firmware (Arduino-ESP32)
 * Cycle Counter: Xtensa `CCOUNT` via `esp_cpu_get_cycle_count()` (1-cycle resolution)
 * Transport: Serial @ 921600 bps (UART0 / USB-CDC raw binary)
 *
 * Mode switch via compiler flag:
 *   -DSHIELD_MODE_Q15=0  -> FP32 (Hardware FPU)
 *   -DSHIELD_MODE_Q15=1  -> Pure Fixed-Point Q15 (Zero Float)
 */
#include <Arduino.h>
#include <stdint.h>
#include <stddef.h>
#include "esp_cpu.h"

static void platform_cycles_init(void) {
    /* Xtensa CCOUNT is always free-running on ESP32-S3 */
}

static portMUX_TYPE g_hil_spinlock = portMUX_INITIALIZER_UNLOCKED;

static inline uint32_t platform_get_cycles(void) {
    return (uint32_t)esp_cpu_get_cycle_count();
}

static inline void platform_irq_disable(void) {
    portENTER_CRITICAL(&g_hil_spinlock);
}

static inline void platform_irq_enable(void) {
    portEXIT_CRITICAL(&g_hil_spinlock);
}

static int platform_read_byte(void) {
    if (Serial.available() > 0) {
        return Serial.read();
    }
    return -1;
}

static void platform_write_bytes(const uint8_t *buf, size_t len) {
    Serial.write(buf, len);
    Serial.flush();
}

#include "hil_mcu_common.h"

void setup() {
    Serial.setRxBufferSize(1024);
    Serial.begin(921600);
    platform_cycles_init();
}

void loop() {
    HilRequestFrame req;
    HilResponseFrame resp;
    if (hil_receive_request(&req)) {
        hil_process_one_frame(&req, &resp);
    }
}
