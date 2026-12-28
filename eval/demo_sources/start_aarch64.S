/* SPDX-License-Identifier: MIT OR Apache-2.0 */
.section .text.boot, "ax"
.global _start
_start:
    ldr x0, =_stack_top
    mov sp, x0
    ldr x1, =_bss_start
    ldr x2, =_bss_end
0:  cmp x1, x2
    b.hs 1f
    str xzr, [x1], #8
    b 0b
1:  bl demo_main
2:  b 2b
