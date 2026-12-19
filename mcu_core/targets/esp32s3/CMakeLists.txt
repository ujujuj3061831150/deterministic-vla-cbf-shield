idf_component_register(
    SRCS
        "main.c"
        "../../hil_protocol.c"
        "../../shield_fp32.c"
        "../../shield_q15.c"
    INCLUDE_DIRS
        "../.."
        ".."
)

# Toggle: 0 = FP32, 1 = Q15
target_compile_definitions(${COMPONENT_LIB} PRIVATE SHIELD_MODE_Q15=0)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
