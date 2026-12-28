/* SPDX-License-Identifier: MIT OR Apache-2.0 */
.section .text.boot, "ax"
.global _start
_start:
    la sp, _stack_top
    la t0, _bss_start
    la t1, _bss_end
0:  bgeu t0, t1, 1f
    sd zero, 0(t0)
    addi t0, t0, 8
    j 0b
1:  call demo_main
2:  j 2b
