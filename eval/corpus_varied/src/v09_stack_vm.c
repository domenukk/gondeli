// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: interpreter */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

enum {
    OP_PUSH = 1,
    OP_ADD = 2,
    OP_SUB = 3,
    OP_MUL = 4,
    OP_XOR = 5,
    OP_DUP = 6,
    OP_SWAP = 7,
    OP_LOAD = 8,
    OP_STORE = 9,
    OP_JZ = 10,
    OP_JMP = 11,
    OP_HALT = 12
};

enum {
    VM_OK = 0,
    VM_ERR_OOB = -1,
    VM_ERR_UNDERFLOW = -2,
    VM_ERR_OVERFLOW = -3,
    VM_ERR_LOCAL = -4,
    VM_ERR_OPCODE = -5,
    VM_ERR_STEPS = -6
};

#define VM_STACK_CAP 64u
#define VM_LOCALS 16u

typedef struct {
    int32_t stack[VM_STACK_CAP];
    size_t sp;
    int32_t locals[VM_LOCALS];
    uint32_t steps;
    int32_t result;
} VmState;

NOINLINE int vm_exec(const int32_t *code, size_t code_len, uint32_t max_steps, VmState *vm) {
    memset(vm, 0, sizeof(*vm));
    size_t pc = 0;
    while (pc < code_len) {
        if (vm->steps >= max_steps) {
            return VM_ERR_STEPS;
        }
        vm->steps++;
        int32_t op = code[pc++];
        switch (op) {
            case OP_PUSH:
                if (pc >= code_len) return VM_ERR_OOB;
                if (vm->sp >= VM_STACK_CAP) return VM_ERR_OVERFLOW;
                vm->stack[vm->sp++] = code[pc++];
                break;
            case OP_ADD:
            case OP_SUB:
            case OP_MUL:
            case OP_XOR: {
                if (vm->sp < 2u) return VM_ERR_UNDERFLOW;
                uint32_t b = (uint32_t)vm->stack[--vm->sp];
                uint32_t a = (uint32_t)vm->stack[--vm->sp];
                uint32_t r = 0;
                if (op == OP_ADD) r = a + b;
                else if (op == OP_SUB) r = a - b;
                else if (op == OP_MUL) r = a * b;
                else r = a ^ b;
                vm->stack[vm->sp++] = (int32_t)r;
                break;
            }
            case OP_DUP:
                if (vm->sp < 1u) return VM_ERR_UNDERFLOW;
                if (vm->sp >= VM_STACK_CAP) return VM_ERR_OVERFLOW;
                vm->stack[vm->sp] = vm->stack[vm->sp - 1u];
                vm->sp++;
                break;
            case OP_SWAP: {
                if (vm->sp < 2u) return VM_ERR_UNDERFLOW;
                int32_t tmp = vm->stack[vm->sp - 1u];
                vm->stack[vm->sp - 1u] = vm->stack[vm->sp - 2u];
                vm->stack[vm->sp - 2u] = tmp;
                break;
            }
            case OP_LOAD: {
                if (pc >= code_len) return VM_ERR_OOB;
                int32_t slot = code[pc++];
                if (slot < 0 || (size_t)slot >= VM_LOCALS) return VM_ERR_LOCAL;
                if (vm->sp >= VM_STACK_CAP) return VM_ERR_OVERFLOW;
                vm->stack[vm->sp++] = vm->locals[slot];
                break;
            }
            case OP_STORE: {
                if (pc >= code_len) return VM_ERR_OOB;
                int32_t slot = code[pc++];
                if (slot < 0 || (size_t)slot >= VM_LOCALS) return VM_ERR_LOCAL;
                if (vm->sp < 1u) return VM_ERR_UNDERFLOW;
                vm->locals[slot] = vm->stack[--vm->sp];
                break;
            }
            case OP_JZ: {
                if (pc >= code_len) return VM_ERR_OOB;
                int32_t target = code[pc++];
                if (vm->sp < 1u) return VM_ERR_UNDERFLOW;
                int32_t cond = vm->stack[--vm->sp];
                if (cond == 0) {
                    if (target < 0 || (size_t)target >= code_len) return VM_ERR_OOB;
                    pc = (size_t)target;
                }
                break;
            }
            case OP_JMP: {
                if (pc >= code_len) return VM_ERR_OOB;
                int32_t target = code[pc++];
                if (target < 0 || (size_t)target >= code_len) return VM_ERR_OOB;
                pc = (size_t)target;
                break;
            }
            case OP_HALT:
                vm->result = (vm->sp > 0u) ? vm->stack[vm->sp - 1u] : 0;
                return VM_OK;
            default:
                return VM_ERR_OPCODE;
        }
    }
    return VM_ERR_OOB;
}

int main(void) {
    /* Compute sum_{k=1..15} ((k*k) ^ (k*3)) - 100 with explicit jump target patching */
    int32_t prog1[64];
    size_t n = 0;
    prog1[n++] = OP_PUSH; prog1[n++] = 15; prog1[n++] = OP_STORE; prog1[n++] = 0;
    prog1[n++] = OP_PUSH; prog1[n++] = 0;  prog1[n++] = OP_STORE; prog1[n++] = 1;
    int32_t lbl_loop = (int32_t)n;
    prog1[n++] = OP_LOAD; prog1[n++] = 0;
    prog1[n++] = OP_JZ;   size_t jz_patch = n++;
    prog1[n++] = OP_LOAD; prog1[n++] = 0; prog1[n++] = OP_DUP; prog1[n++] = OP_MUL;
    prog1[n++] = OP_LOAD; prog1[n++] = 0; prog1[n++] = OP_PUSH; prog1[n++] = 3; prog1[n++] = OP_MUL;
    prog1[n++] = OP_XOR;
    prog1[n++] = OP_LOAD; prog1[n++] = 1; prog1[n++] = OP_ADD; prog1[n++] = OP_STORE; prog1[n++] = 1;
    prog1[n++] = OP_LOAD; prog1[n++] = 0; prog1[n++] = OP_PUSH; prog1[n++] = 1; prog1[n++] = OP_SUB;
    prog1[n++] = OP_STORE; prog1[n++] = 0;
    prog1[n++] = OP_JMP;  prog1[n++] = lbl_loop;
    prog1[jz_patch] = (int32_t)n;
    prog1[n++] = OP_PUSH; prog1[n++] = 100;
    prog1[n++] = OP_LOAD; prog1[n++] = 1;
    prog1[n++] = OP_SWAP;
    prog1[n++] = OP_SUB;
    prog1[n++] = OP_HALT;

    static const int32_t prog_bad[] = {OP_PUSH, 1, OP_ADD, OP_HALT};
    static const int32_t prog_loop[] = {OP_JMP, 0};

    VmState vm1, vm2, vm3;
    int r1 = vm_exec(prog1, n, 1000u, &vm1);
    int r2 = vm_exec(prog_bad, sizeof(prog_bad) / sizeof(prog_bad[0]), 100u, &vm2);
    int r3 = vm_exec(prog_loop, sizeof(prog_loop) / sizeof(prog_loop[0]), 50u, &vm3);

    int32_t expected = 0;
    for (int32_t k = 1; k <= 15; k++) {
        expected += (k * k) ^ (k * 3);
    }
    expected = expected - 100;
    /* Note: OP_PUSH 100; OP_SWAP; OP_SUB => a=acc, b=100 => acc - 100 */
    int ok = (r1 == VM_OK && vm1.result == expected && r2 == VM_ERR_UNDERFLOW && r3 == VM_ERR_STEPS);
    printf("v09_stack_vm:ok=%d:res=%d:steps=%u:errs=%d,%d\n", ok, vm1.result, vm1.steps, r2, r3);
    return ok ? 0 : 1;
}
