/*
 * Target 1: RP2350 (ARM Cortex-M33 @ 150 MHz, FPU + DSP SIMD enabled)
 * Cycle Counter: ARMv8-M DWT->CYCCNT (1-cycle resolution)
 * Transport: Pico SDK USB-CDC (stdio_usb, raw binary, no CRLF translation)
 *
 * Build Switch:
 *   cmake -DPICO_BOARD=pico2 -DSHIELD_MODE_Q15=0 ..   (FP32 + FPU)
 *   cmake -DPICO_BOARD=pico2 -DSHIELD_MODE_Q15=1 ..   (Q15 Fixed-Point)
 */
#include <stdio.h>
#include "pico/stdlib.h"
#include "tusb.h"

/* ARMv8-M CoreDebug / DWT register definitions (no CMSIS dependency required) */
#define DEMCR_ADDR       (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL_ADDR    (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT_ADDR  (*(volatile uint32_t *)0xE0001004u)

static void platform_cycles_init(void) {
    DEMCR_ADDR |= (1u << 24);       /* TRCENA: enable trace & DWT */
    DWT_CYCCNT_ADDR = 0u;
    DWT_CTRL_ADDR |= 1u;            /* CYCCNTENA: start cycle counter */
}

static inline uint32_t platform_get_cycles(void) {
    return DWT_CYCCNT_ADDR;
}

static int platform_read_byte(void) {
    tud_task();
    if (tud_cdc_available()) {
        uint8_t ch = 0u;
        if (tud_cdc_read(&ch, 1u) == 1u) {
            return (int)ch;
        }
    }
    return -1;
}

static void platform_write_bytes(const uint8_t *buf, size_t len) {
    size_t sent = 0u;
    while (sent < len) {
        tud_task();
        sent += tud_cdc_write(buf + sent, (uint32_t)(len - sent));
        tud_cdc_write_flush();
    }
}

#include "../hil_mcu_common.h"

int main(void) {
    stdio_init_all();
    platform_cycles_init();
    while (!tud_cdc_connected()) {
        tud_task();
        sleep_ms(10);
    }
    hil_main_loop();
    return 0;
}
