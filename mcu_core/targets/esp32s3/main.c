/*
 * Target 4: ESP32-S3 (Xtensa LX7 @ 240 MHz, FPU + PIE Vector Extension)
 * Cycle Counter: Xtensa `CCOUNT` via `esp_cpu_get_cycle_count()` (1-cycle resolution)
 * Transport: UART0 @ 921600 bps (raw binary)
 *
 * Build Switch (ESP-IDF or Arduino-ESP32):
 *   -DSHIELD_MODE_Q15=0  (FP32 + FPU)
 *   -DSHIELD_MODE_Q15=1  (Pure Fixed-Point Q15)
 */
#include <stddef.h>
#include <stdint.h>

#include "driver/uart.h"
#include "esp_cpu.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define HIL_UART_PORT  UART_NUM_0
#define HIL_UART_BAUD  921600

static void platform_cycles_init(void) {
    /* Xtensa CCOUNT is always enabled on ESP32-S3 */
}

static inline uint32_t platform_get_cycles(void) {
    return (uint32_t)esp_cpu_get_cycle_count();
}

static int platform_read_byte(void) {
    uint8_t ch = 0u;
    int n = uart_read_bytes(HIL_UART_PORT, &ch, 1, pdMS_TO_TICKS(10));
    return (n == 1) ? (int)ch : -1;
}

static void platform_write_bytes(const uint8_t *buf, size_t len) {
    uart_write_bytes(HIL_UART_PORT, (const char *)buf, len);
    uart_wait_tx_done(HIL_UART_PORT, pdMS_TO_TICKS(50));
}

#include "../hil_mcu_common.h"

void app_main(void) {
    uart_config_t cfg = {
        .baud_rate = HIL_UART_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    uart_driver_install(HIL_UART_PORT, 1024, 1024, 0, NULL, 0);
    uart_param_config(HIL_UART_PORT, &cfg);

    platform_cycles_init();
    hil_main_loop();
}
