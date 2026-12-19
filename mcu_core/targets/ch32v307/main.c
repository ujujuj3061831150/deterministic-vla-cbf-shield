/*
 * Target 3: WCH CH32V307 (RISC-V QingKe V4F @ 144 MHz, FPU, 64 KB SRAM)
 * Cycle Counter: QingKe V4F 64-bit SysTick->CNT @ HCLK/1 (exact 1-cycle CPU counter)
 * Transport: USART1 @ 921600 bps (PA9 TX / PA10 RX via onboard WCH-Link / USB-UART)
 *
 * Build in MounRiver Studio (D:\MounRiver):
 *   Add `mcu_core/hil_protocol.c`, `mcu_core/shield_fp32.c`, `mcu_core/shield_q15.c`
 *   Compiler define: -DSHIELD_MODE_Q15=0 (FPU FP32) or -DSHIELD_MODE_Q15=1 (Q15)
 *   Optimization: -O3 -march=rv32imafc -mabi=ilp32f
 */
#include "ch32v30x.h"

static void platform_cycles_init(void) {
    /* Configure QingKe V4F SysTick as free-running up-counter at HCLK (144 MHz) */
    SysTick->CTLR = 0u;
    SysTick->CNT = 0ULL;
    /* Bit0=STE (Enable), Bit2=STCLK (1=HCLK/1) */
    SysTick->CTLR = (1u << 0) | (1u << 2);
}

static inline uint32_t platform_get_cycles(void) {
    return (uint32_t)(SysTick->CNT & 0xFFFFFFFFULL);
}

static inline void platform_irq_disable(void) {
    /* CH32V307 startup enters U-mode (mstatus CSR traps); disable all PFIC IRQs via MMIO */
    PFIC->IRER[0] = 0xFFFFFFFFu;
    PFIC->IRER[1] = 0xFFFFFFFFu;
    PFIC->IRER[2] = 0xFFFFFFFFu;
    __asm__ volatile ("" ::: "memory");
}

static inline void platform_irq_enable(void) {
    /* Pure bare-metal USART polling: no background IRQs enabled */
    __asm__ volatile ("" ::: "memory");
}

static void usart1_init_921600(void) {
    GPIO_InitTypeDef  gpio = {0};
    USART_InitTypeDef usart = {0};

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_USART1 | RCC_APB2Periph_GPIOA, ENABLE);

    /* PA9 = USART1_TX */
    gpio.GPIO_Pin = GPIO_Pin_9;
    gpio.GPIO_Speed = GPIO_Speed_50MHz;
    gpio.GPIO_Mode = GPIO_Mode_AF_PP;
    GPIO_Init(GPIOA, &gpio);

    /* PA10 = USART1_RX */
    gpio.GPIO_Pin = GPIO_Pin_10;
    gpio.GPIO_Mode = GPIO_Mode_IN_FLOATING;
    GPIO_Init(GPIOA, &gpio);

    usart.USART_BaudRate = 921600;
    usart.USART_WordLength = USART_WordLength_8b;
    usart.USART_StopBits = USART_StopBits_1;
    usart.USART_Parity = USART_Parity_No;
    usart.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
    usart.USART_Mode = USART_Mode_Tx | USART_Mode_Rx;
    USART_Init(USART1, &usart);
    USART_Cmd(USART1, ENABLE);
}

static int platform_read_byte(void) {
    if (USART_GetFlagStatus(USART1, USART_FLAG_RXNE) != RESET) {
        return (int)(USART_ReceiveData(USART1) & 0xFFu);
    }
    return -1;
}

static void platform_write_bytes(const uint8_t *buf, size_t len) {
    size_t i;
    for (i = 0; i < len; ++i) {
        while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET) {}
        USART_SendData(USART1, (uint16_t)buf[i]);
    }
    while (USART_GetFlagStatus(USART1, USART_FLAG_TC) == RESET) {}
}

#include "../hil_mcu_common.h"

int main(void) {
    SystemCoreClockUpdate();
    platform_cycles_init();
    usart1_init_921600();
    hil_main_loop();
    return 0;
}
