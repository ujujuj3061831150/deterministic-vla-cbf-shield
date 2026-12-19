/*
 * RP2350 Dual-Architecture (ARM Cortex-M33 & RISC-V Hazard3) USB HIL Firmware
 * Uses Arduino-Pico (rp2040:rp2040:rpipico2) @ 150 MHz, -O3.
 *
 * Automatically selects exact 1-cycle hardware counter by architecture:
 *   - ARM Cortex-M33  : DWT->CYCCNT (0xE0001004)
 *   - RISC-V Hazard3  : csrr mcycle
 *
 * Mode switch via compiler flag:
 *   -DSHIELD_MODE_Q15=0  -> FP32 (Hardware FPU on M33 / Soft-Float on Hazard3)
 *   -DSHIELD_MODE_Q15=1  -> Pure Fixed-Point Q15 (Zero Float)
 */
#include <Arduino.h>
#include <stdint.h>
#include <stddef.h>

#if defined(__riscv)
static void platform_cycles_init(void) {
    __asm__ volatile ("csrci mcountinhibit, 1");
}

static inline uint32_t platform_get_cycles(void) {
    uint32_t cyc;
    __asm__ volatile ("csrr %0, mcycle" : "=r"(cyc));
    return cyc;
}

static inline void platform_irq_disable(void) {
    __asm__ volatile ("csrci mstatus, 8" ::: "memory");
}

static inline void platform_irq_enable(void) {
    __asm__ volatile ("csrsi mstatus, 8" ::: "memory");
}
#else
#define DEMCR_ADDR       (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL_ADDR    (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT_ADDR  (*(volatile uint32_t *)0xE0001004u)

static void platform_cycles_init(void) {
    DEMCR_ADDR |= (1u << 24);   /* TRCENA */
    DWT_CYCCNT_ADDR = 0u;
    DWT_CTRL_ADDR |= 1u;        /* CYCCNTENA */
}

static inline uint32_t platform_get_cycles(void) {
    return DWT_CYCCNT_ADDR;
}

static inline void platform_irq_disable(void) {
    __asm__ volatile ("cpsid i" ::: "memory");
}

static inline void platform_irq_enable(void) {
    __asm__ volatile ("cpsie i" ::: "memory");
}
#endif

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
