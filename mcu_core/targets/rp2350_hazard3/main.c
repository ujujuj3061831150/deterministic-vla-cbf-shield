/*
 * Target 2: RP2350 (RISC-V Hazard3 @ 150 MHz, NO FPU — same silicon as Cortex-M33)
 * Cycle Counter: RISC-V CSR `mcycle` (1-cycle resolution)
 * Transport: Pico SDK USB-CDC (raw binary)
 *
 * Build Switch (Same-Silicon Soft-Float FP32 vs. Q15 Comparison):
 *   cmake -DPICO_BOARD=pico2 -DPICO_PLATFORM=rp2350-riscv -DSHIELD_MODE_Q15=0 ..  (Soft-Float FP32)
 *   cmake -DPICO_BOARD=pico2 -DPICO_PLATFORM=rp2350-riscv -DSHIELD_MODE_Q15=1 ..  (Pure Integer Q15)
 */
#include <stdio.h>
#include "pico/stdlib.h"
#include "tusb.h"

static void platform_cycles_init(void) {
    /* mcycle is free-running by default on Hazard3; ensure mcountinhibit bit 0 is cleared */
    __asm__ volatile ("csrci mcountinhibit, 1");
}

static inline uint32_t platform_get_cycles(void) {
    uint32_t cyc;
    __asm__ volatile ("csrr %0, mcycle" : "=r"(cyc));
    return cyc;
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
