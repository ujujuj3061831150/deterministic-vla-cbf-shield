cmake_minimum_required(VERSION 3.13)
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

project(vla_shield_rp2350_m33 C CXX ASM)
set(CMAKE_C_STANDARD 99)
set(PICO_PLATFORM rp2350-arm-s)

# Toggle: -DSHIELD_MODE_Q15=0 (FP32) or -DSHIELD_MODE_Q15=1 (Q15)
set(SHIELD_MODE_Q15 0 CACHE STRING "0=FP32, 1=Q15")

pico_sdk_init()

add_executable(vla_shield_rp2350_m33
    main.c
    ../../hil_protocol.c
    ../../shield_fp32.c
    ../../shield_q15.c
)

target_compile_definitions(vla_shield_rp2350_m33 PRIVATE SHIELD_MODE_Q15=${SHIELD_MODE_Q15})
target_compile_options(vla_shield_rp2350_m33 PRIVATE -O3 -Wall -Wextra)
target_link_libraries(vla_shield_rp2350_m33 pico_stdlib m)

pico_enable_stdio_usb(vla_shield_rp2350_m33 1)
pico_enable_stdio_uart(vla_shield_rp2350_m33 0)
pico_add_extra_outputs(vla_shield_rp2350_m33)
