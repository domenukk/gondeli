# QEMU TCG / Hardware vs. Ghidra SLEIGH Discrepancy Catalog

- **Scope:** Initial catalog of semantic gaps between upstream Ghidra SLEIGH/P-Code specifications and real hardware / QEMU TCG across `x86_64`, `aarch64`, `arm`/`thumb`, and `riscv64`.
- **Reference Baseline:** Upstream Ghidra `Ghidra/Processors` inspected at commit `c5dfd33` (Apache-2.0). Hardware behavior cross-checked against public ISA architecture manuals and black-box/conceptual QEMU TCG semantics (with static-pie `qemu-user` 11.1.4 serving as the external out-of-process T2 differential oracle). Zero copyleft source code is copied or linked.
- **Related Docs:** [CONTRACT_W1.md](../CONTRACT_W1.md) (`SystemOverlaySpec`, `ExecutionFidelity`), [HILLCLIMB.md](../HILLCLIMB.md) (T2/T4 verification pyramid), [dynamic_emu_jit_audit.md](../research/dynamic_emu_jit_audit.md).

---

## 1. Taxonomy & Conventions

### 1.1 Severity

| Severity | Definition |
| --- | --- |
| **CRITICAL** | Breaks boot, OS/kernel execution, concurrency correctness, fault recovery, or control flow (wrong PC, corrupted register on fault, silent bypass of atomicity/security boundary, or missing instruction). |
| **HIGH** | Causes frequent user-space or driver divergence on standard workloads (FPU modes, `CPUID`, flags read by real compilers, cache/SMC coherence, IT blocks, `CALLOTHER` traps). |
| **MEDIUM** | Affects edge cases, OS introspection, privilege checks, power/wait loops, or rare ISA extensions. |
| **LOW** | Microarchitectural hints, performance counters, or architecturally undefined bits rarely observed outside differential fuzzing or anti-emulation. |

### 1.2 Identifiers & Remediation Policy

- **Overlay ID:** `ovl.<arch>.<slug>` registered in `SystemOverlaySpec` (`gndli-sleigh`) with a target `ExecutionFidelity` (`Architectural`, `Behavioral`, `Stubbed`, `Unmodeled`).
- **T2 Test ID:** `T2-<ARCH>-<NNN>` in the differential test suite (compares `gndli-emu` Tier-0, `gndli-jit` Tier-1/2/Wasm against native CPU or `qemu-user` / QEMU system trace).
- **Fail-closed rule:** Every unregistered `CALLOTHER` userop defaults to `ExecutionFidelity::Unmodeled` and traps deterministically. Upstream `.sinc`/`.slaspec` files are **never** silently forked; overrides live strictly in versioned `SystemOverlaySpec` manifests contributing to `Decoder::spec_digest()`.

### 1.3 Upstream `define pcodeop` (`CALLOTHER`) Inventory (Ghidra `c5dfd33`, uncommented)

| Processor Dir | Unique `pcodeop`s | Dominant Categories |
| --- | ---: | --- |
| `x86` | **1,711** | AVX/AVX2/AVX-512/SSE intrinsics, AES/SHA, `cpuid*` (17 leaf ops), `rdmsr`/`wrmsr`, `LOCK`/`UNLOCK`, `invlpg`/`invpcid`, `clflush`, `smm_restore_state`, `syscall`/`sysret`, `vmx*`, `rdtsc`/`rdtscp`, `in`/`out`, `xsave`/`xrstor` |
| `AARCH64` | **647** | `TLBI_*` (32+ ops), `DC_*` (19+ ops), `IC_*`, `AT_*`, `CallSupervisor`/`CallHyperVisor`/`CallSecureMonitor`, `ExceptionReturn`, `ExclusiveMonitorPass`/`ExclusiveMonitorsStatus`/`ClearExclusiveLocal`, `WaitForInterrupt`/`WaitForEvent`/`SendEvent*`, `DataMemoryBarrier`/`DataSynchronizationBarrier`/`InstructionSynchronizationBarrier`, `Auth*`/`PAC*`, `crc32*`, SVE/AMX/NEON |
| `ARM` | **402** | `coproc_movefrom_*` / `coproc_moveto_*` (CP15 MMU/cache/TLB/SCTLR/TTBR/TZ), `ExclusiveAccess`/`hasExclusiveAccess`/`ClearExclusiveLocal`, `WaitForInterrupt`/`WaitForEvent`/`SendEvent`, `software_interrupt`, `SG`/`TT`/`TTA`/`TTT`/`TTAT` (TrustZone-M), NEON/VFP/AES |
| `RISCV` | **48** | `ecall`, `ebreak`, `trap`, `unimp`, `wfi`, `fence`, `fence.i`, `sfence.vma`, `sfence.vm`, `custom0..3*`, `fcvt.bf16.s`/`fcvt.s.bf16`, `vd4dot*`/`vfncvt*`/`vfpmad*`/`vfwcvt*`/`vle4.v`/`vln8` |
| **Sum (per-arch unique)** | **2,808** | Note: sum of the 4 per-architecture unique uncommented counts (a few names overlap across ISAs, e.g., `ClearExclusiveLocal`, `DataMemoryBarrier`; `x86` also has 5 commented `#define pcodeop` lines excluded). Counts are dominated by SIMD/crypto/coprocessor ops; only ~120–160 ops are needed to boot Tier-1 kernels and run full user-space corpora. |

---

## 2. Discrepancy Catalog

### 2.1 Privileged System Registers & CSRs

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-01` | `x86_64` | `RDMSR` / `WRMSR` | CRITICAL | Opaque `rdmsr` / `wrmsr` `CALLOTHER`s; no CPL0 check, no `#GP(0)` on unimplemented MSR, no side effects. | Reads/writes 64-bit MSR selected by `ECX` into `EDX:EAX`; traps `#GP(0)` if CPL != 0 or unknown/reserved MSR; `EFER`/`LSTAR`/`STAR`/`FS_BASE`/`GS_BASE`/`KERNEL_GS_BASE`/`PAT`/`MTRR` alter CPU state. | `ovl.x86.msr` (`Behavioral` / `Architectural` for core MSRs) | `T2-X86-001` |
| `D-02` | `x86_64` | `MOV CR0/CR2/CR3/CR4`, `XGETBV`/`XSETBV` | CRITICAL | Plain register copy (or missing mode switch); does not toggle paging (`CR0.PG`), protected mode (`CR0.PE`), PAE/SMEP/SMAP, or flush TLB on `CR3` write. | Privilege check (CPL0); `CR0.PG`/`CR4.PAE`/`EFER.LME` reconfigure paging mode; `CR3` write flushes non-global TLB entries (unless `CR4.PCIDE` + bit 63 set); `XSETBV` validates `XCR0` mask. | `ovl.x86.ctrl_regs` (`Architectural`) | `T2-X86-002` |
| `D-03` | `aarch64` | `MRS` / `MSR` (`SCTLR_EL1`, `TCR_EL1`, `TTBR0/1_EL1`, `MAIR_EL1`, `VBAR_EL1`, `TPIDR_EL*`, `DAIF`, `SPSel`, `ICC_*`, `DCZID_EL0`) | CRITICAL | Plain register copy (e.g., `CopReg` varnode) for known sysregs; zero EL/trap-bit (`HCR_EL2`, `SCR_EL3`, `SCTLR_EL1.UCT`) checks; no side effects on MMU, IRQ masking, stack pointer bank, or GICv3. | Checks current EL & trap controls (raises `EC=0x18` sync exception on trap); writing `SCTLR_EL1.M`/`TCR_EL1`/`TTBR*_EL1` switches translation; `SPSel` swaps `SP_EL0`/`SP_ELx`; `ICC_*` drives GICv3 CPU interface; `TPIDR_EL0` backs TLS. | `ovl.aarch64.sysreg` (`Architectural` for core EL0/EL1/EL2/EL3 regs) | `T2-A64-001` |
| `D-04` | `arm` | `MRC` / `MCR` / `MRRC` / `MCRR` (CP15) | CRITICAL | Emits ~100+ distinct `coproc_movefrom_*` / `coproc_moveto_*` `CALLOTHER`s (plus generic `coprocessor_movefromRt*`). | Routes `(cp, opc1, CRn, CRm, opc2)` to `SCTLR`, `TTBR0/1`, `TTBCR`, `DACR`, `DFSR`/`IFSR`, `DFAR`/`IFAR`, `TPIDRURO`, `SCR`, `NSACR`, timers, with PL1/Secure gating. | `ovl.arm.cp15` (`Architectural` for VMSA/core, `Stubbed` for ID regs) | `T2-ARM-001` |
| `D-05` | `riscv64` | `CSRRW` / `CSRRS` / `CSRRC` (and `*I`) | CRITICAL | `riscv.csr.sinc:87-92` performs a raw register copy (`oldcsr = csr; csr = rs1; rd = oldcsr`). Zero privilege check, zero read-only CSR (`csr[11:10] == 2'b11`) fault, zero WARL masking, zero `rd == x0` / `rs1 == x0` side-effect suppression, and zero side effects on `satp`/`mstatus`/`sstatus`/`mie`/`stvec`/`mtvec`/`frm`/`fcsr`. | Checks `priv >= csr[9:8]`, rejects writes to RO CSRs with illegal-instruction trap; `csrrw` with `rd == x0` suppresses read side effects; `csrrs`/`csrrc` with `rs1 == x0` suppress write side effects (allowing RO reads); `satp` write updates MMU mode/ASID; `sstatus` aliases subset of `mstatus`; `frm`/`fflags` alias `fcsr`. | `ovl.riscv.csr` (`Architectural`) | `T2-RV64-001` |

### 2.2 MMU Page Walks, Address Translation & TLB Shootdowns

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-06` | `all` | Virtual-to-physical translation (`LOAD`/`STORE`) | CRITICAL | SLEIGH operates purely on flat `ram` addresses; has no concept of page tables, ASID/PCID/VMID, stage-1/stage-2 walks, access/dirty (A/D) bits, or page faults. | Walks hardware page tables (x86 4/5-level, ARMv8 VMSAv8-64 S1+S2, ARMv7 short/long/LPAE, Cortex-M MPU, RISC-V Sv39/48/57), updates A/D bits, checks W/R/X/U/S/PXN/UXN/PAN/SMAP, injects architectural fault (`#PF`, Data/Prefetch Abort, Page Fault) populating `CR2`/`FAR_ELx`/`ESR_ELx`/`DFAR`/`stval`. | `ovl.sys.mmu` via `gndli-system::AddressTranslator` (`Architectural`) | `T2-ALL-010` |
| `D-07` | `x86_64` | `INVLPG`, `INVPCID` | HIGH | Opaque `invlpg` / `invpcid` `CALLOTHER`s. | CPL0 check; invalidates matching TLB entry (including global for `INVLPG`, per-PCID/all/non-global for `INVPCID`); `INVLPG` is a NOP on non-canonical addresses. | `ovl.x86.tlb` (`Architectural`) | `T2-X86-003` |
| `D-08` | `aarch64` | `TLBI_*` (`TLBI_VMALLE1IS`, `TLBI_VAE1IS`, `TLBI_ASIDE1IS`, `TLBI_VAAE1`, `TLBI_ALLE2`, etc.) | HIGH | 32+ separate opaque `TLBI_*` `CALLOTHER`s. | EL check; flushes local or inner-shareable (`*IS`) TLB entries by VA/ASID/VMID/EL (and clears `gndli-emu` SoftMMU TLB + cross-vCPU broadcast in MTTCG). | `ovl.aarch64.tlbi` (`Architectural`) | `T2-A64-002` |
| `D-09` | `aarch64` | `AT_S1E0R` .. `AT_S12E1W` | HIGH | 14+ opaque `AT_*` `CALLOTHER`s. | Performs address translation walk without raising a synchronous abort; writes result or fault syndrome (`PAR_EL1.F = 1`) into `PAR_EL1`. | `ovl.aarch64.at` (`Architectural`) | `T2-A64-003` |
| `D-10` | `arm` | `coproc_moveto_Invalidate_*_TLB*` | HIGH | Opaque CP15 `CALLOTHER`s. | Invalidates unified/I/D TLB by MVA/ASID/all; clears SoftMMU TLB and broadcasts on SMP. | `ovl.arm.tlbi` (`Architectural`) | `T2-ARM-002` |
| `D-11` | `riscv64` | `SFENCE.VMA`, `SFENCE.VM` | HIGH | Opaque `sfence.vma` / `sfence.vm` `CALLOTHER`s. | Privilege/TVM (`mstatus.TVM`) check; invalidates TLB entries matching `(rs1=vaddr, rs2=asid)` (`x0` = wildcard). | `ovl.riscv.sfence_vma` (`Architectural`) | `T2-RV64-002` |

### 2.3 Exceptions, IRQ Priorities & Security / Privilege Transitions

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-12` | `aarch64` | `SVC`, `HVC`, `SMC`, `ERET` | CRITICAL | Opaque `CallSupervisor`, `CallHyperVisor`, `CallSecureMonitor`, `ExceptionReturn` `CALLOTHER`s. | `SVC`/`HVC`/`SMC` save `ELR_ELx`/`SPSR_ELx`, populate `ESR_ELx` (EC+ISS), switch EL & `SPSel`, jump to `VBAR_ELx + offset`, mask `DAIF`, clear exclusive monitor. `ERET` restores `PC`/`PSTATE` and rejects illegal EL return (`SPSR.IL`). | `ovl.aarch64.exception` (`Architectural`) | `T2-A64-004` |
| `D-13` | `aarch64` | `GICv3` IRQ/FIQ delivery & priority | CRITICAL | Not modeled in SLEIGH. | Priority/group0/group1NS/group1S arbitration (`ICC_PMR_EL1`, `ICC_BPR*`, `ICC_IAR0/1_EL1`, `ICC_EOIR0/1_EL1`, `ICC_DIR_EL1`, `ICC_CTLR_EL1`, `ICC_SGI1R_EL1`), `PSTATE.I`/`F` & `HCR_EL2.IMO`/`FMO` & `SCR_EL3.IRQ`/`FIQ` routing, preemption via running priority. | `ovl.aarch64.gicv3` in `gndli-system` (`Architectural`) | `T2-A64-005` |
| `D-14` | `arm` | Cortex-M `NVIC`, `PRIMASK`/`FAULTMASK`/`BASEPRI`, `EXC_RETURN`, `CPSID`/`CPSIE` | CRITICAL | Not modeled in SLEIGH (`CPS*` partially stubbed; `software_interrupt` opaque; no hardware exception-frame stacking). | Auto-stacks/unstacks `{r0-r3, r12, lr, pc, xpsr}` (+ FPU frame when `FPCA=1`), evaluates preemption/subpriority against `BASEPRI`/`PRIMASK`/`FAULTMASK`/`PRIGROUP`, handles tail-chaining, sets `LR = 0xFFFF_FFxx` `EXC_RETURN` magic, switches `MSP`/`PSP`. | `ovl.arm.nvic_v7m` in `gndli-system` (`Architectural`) | `T2-ARM-003` |
| `D-15` | `arm` | Cortex-M TrustZone-M (`SAU`/`IDAU`, `SG`, `TT`/`TTA`/`TTT`/`TTAT`) | CRITICAL | Opaque `SG`, `TT`, `TTA`, `TTT`, `TTAT` `CALLOTHER`s; no Secure/NSC/Non-Secure state or SAU region check. | `SG` validates Non-Secure Callable (NSC) region and transitions NS -> S; `BXNS`/`BLXNS` transitions S -> NS with caller-saved register clearing (`FNC_RETURN`); `TT*` queries SAU+IDAU+MPU attribution. | `ovl.arm.tzm_sau` in `gndli-system` (`Architectural`) | `T2-ARM-004` |
| `D-16` | `x86_64` | `SYSCALL`/`SYSRET`, `SYSENTER`/`SYSEXIT`, `INT n`, `IRETQ`, `CLI`/`STI` | CRITICAL | Opaque `syscall`/`sysret`/`sysenter`/`sysexit`/`swi` `CALLOTHER`s; `STI` lacks 1-instruction interrupt shadow. | `SYSCALL` saves `RIP->RCX`, `RFLAGS->R11`, loads `LSTAR`/`CSTAR`, masks with `FMASK`, switches CS/SS from `STAR`, sets CPL0. `INT`/`IRETQ` walk IDT/GDT/TSS and stack/unstack 5-qword frame. `STI` defers maskable IRQ delivery until **after** the following instruction (interrupt shadow). | `ovl.x86.exception` (`Architectural`) | `T2-X86-004` |
| `D-17` | `x86_64` | `SMM` / `RSM` (`SMI`) | HIGH | `ia.sinc:4677`: `tmp:4 = smm_restore_state(); return [tmp];` — opaque `CALLOTHER` **and** truncates the return address to 4 bytes even in 64-bit mode; no `SMRAM` gating (`SMBASE`, `D_OPEN`/`D_LCK`). | `SMI` saves full arch state into SMRAM save-state map at `SMBASE + 0xFC00`/`0xFE00` and enters SMM; `RSM` restores full 64-bit/32-bit/16-bit state, closes SMRAM, and exits SMM (raises `#UD` outside SMM). | `ovl.x86.smm` (`Behavioral` / `Stubbed` unless SMM target enabled) | `T2-X86-005` |
| `D-18` | `riscv64` | `ECALL`, `EBREAK`, `MRET`, `SRET`, trap delegation (`medeleg`/`mideleg`) | CRITICAL | `ecall`, `ebreak`, `trap`, `unimp` are opaque `CALLOTHER`s; `mret`/`sret` miss privilege-mode stack restoration (`MPP`/`SPP`/`MPIE`/`SPIE`/`MIE`/`SIE`). | Checks delegation bits `medeleg`/`mideleg`, writes `mcause`/`scause`, `mepc`/`sepc`, `mtval`/`stval`, updates `*PIE`/`*IE`/`*PP`, jumps to `*tvec` (direct or vectored mode `4 * cause`). `MRET`/`SRET` restore mode and `IE`, clearing reservation. | `ovl.riscv.exception` (`Architectural`) | `T2-RV64-003` |

### 2.4 Floating Point (Rounding, NaN, FTZ/DAZ, Flags, Non-Native Widths)

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-19` | `all` | Rounding modes, FTZ/DAZ, default-NaN, sticky FP flags | HIGH | P-Code `FLOAT_*` ops take no rounding-mode operand, ignore `MXCSR` / `FPCR` / `FPSCR` / `fcsr` (`frm`), never flush subnormals (FTZ/DAZ), do not canonicalize NaNs per ISA, and do not set sticky flags (`IE`/`DE`/`ZE`/`OE`/`UE`/`PE` / `FPSR.IOC..IXC` / `fflags`). | Applies exact active rounding mode (RNE/RTZ/RDN/RUP/RMM; RISC-V per-insn `rm` vs dynamic `frm`), FTZ/DAZ (`MXCSR.FTZ`/`DAZ`, `FPCR.FZ`/`FZ16`, `FPSCR.FZ`), ISA-specific NaN payload rules (x86 preserves first NaN; ARM `DN=1` or RISC-V always emits canonical qNaN `0x7fc00000`/`0x7ff8000000000000`), sets exact sticky exception flags & raises unmasked traps on x86. | `ovl.sys.softfloat` (`Architectural` in Tier-0; `Behavioral` fast host-FP opt-in) | `T2-ALL-020` |
| `D-20` | `x86_64` | x87 80-bit extended precision (`f80`) & transcendentals | MEDIUM | Emits 10-byte `FLOAT_*` varnodes and opaque `fsin`/`fcos`/`fptan`/`f2xm1`/`fscale` `CALLOTHER`s; ignores x87 `FCW` precision/rounding control. | Full 80-bit IEEE-754 extended significand (64-bit) with explicit integer bit, `FCW.PC`/`RC`, tag word `FTW`, stack overflow/underflow `FSW.SF`. (Note: Icicle truncates `f80` to `f64` — Gondeli uses a true soft-`f80` helper.) | `ovl.x86.x87` (`Architectural` for arith, `Behavioral` for transcendentals) | `T2-X86-006` |
| `D-21` | `all` | `f16` / `bf16` / FMA (`fused` vs `mul+add`) | MEDIUM | `bf16` often emitted as opaque `CALLOTHER` (e.g. RISC-V `fcvt.bf16.s`); some SLEIGH specs decompose FMA into `FLOAT_MULT` + `FLOAT_ADD` (double rounding!). | Single-rounding FMA, IEEE-754 binary16 (incl. ARM `FPCR.AHP` alternative half-precision), bfloat16 rounding. | `ovl.sys.fp16_fma` (`Architectural`) | `T2-ALL-021` |

### 2.5 Power, Wait & Synchronization Hints

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-22` | `aarch64` / `arm` | `WFI`, `WFE`, `SEV`, `SEVL` | MEDIUM | Opaque `WaitForInterrupt`, `WaitForEvent`, `SendEvent`, `SendEventLocally` `CALLOTHER`s. | `WFI` suspends vCPU until pending unmasked wakeup IRQ (even if `PSTATE.I=1` on ARM/AArch64!) and advances virtual time to next event in `VirtualTimeDomain`; `WFE` checks/clears event register, sleeping only if clear; `SEV`/`SEVL` set event register on all/local cores. | `ovl.arm.wfi_wfe` (`Architectural`) | `T2-A64-006`, `T2-ARM-005` |
| `D-23` | `x86_64` | `HLT`, `PAUSE`, `MONITOR`, `MWAIT` | MEDIUM | Opaque `CALLOTHER`s (`monitor`, `mwait`, `software_hlt`); `PAUSE` maps to NOP. | `HLT` requires CPL0 and halts until enabled IRQ/NMI/SMI/reset; `MONITOR`/`MWAIT` arm address-range wake monitor; `PAUSE` yields briefly (breaks tight spinlocks cleanly in virtual time). | `ovl.x86.halt_wait` (`Architectural` for `HLT`, `Behavioral` for `MWAIT`) | `T2-X86-007` |
| `D-24` | `riscv64` | `WFI` | MEDIUM | Opaque `wfi` `CALLOTHER`. | Checks `mstatus.TW` (timeout wait trap to M-mode); suspends hart until `mip & mie != 0` (regardless of global `mstatus.MIE`). | `ovl.riscv.wfi` (`Architectural`) | `T2-RV64-004` |

### 2.6 Exclusive Monitors & Atomic RMW Operations

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-25` | `aarch64` | `LDXR` / `STXR` / `LDAXR` / `STLXR` / `LDXP` / `STXP` / `CLREX` | CRITICAL | `AARCH64base.sinc:3596-3600`: `ldxr` emits **only** `Rt_GPR64 = *addrReg;` with **no** monitor-registration `CALLOTHER`! `stxr` (`6255-6261`) calls `ExclusiveMonitorPass(addrReg, rsize)` with **hardcoded `rsize:1 = 16`** even for 64-bit `Rt_GPR64`! (`clrex` emits `ClearExclusiveLocal`.) | `LDXR*` marks `(phys_addr, granule)` + captured value in per-CPU exclusive monitor; any intervening store from another core/DMA, `CLREX`, or `ERET` clears the reservation; `STXR*` performs atomic store/CAS, writes `0` (success) or `1` (fail) to `Ws`, and always clears the local monitor. | `ovl.aarch64.exclusive` (`Architectural` — lift-time rewrite on `ldxr*` + monitor in SoftMMU) | `T2-A64-007` |
| `D-26` | `arm` | `LDREX*` / `STREX*` / `CLREX` | CRITICAL | Emits `ExclusiveAccess`, `hasExclusiveAccess`, `ClearExclusiveLocal` `CALLOTHER`s; no automatic clearing on peer-core stores or exception return. | Tracks local & global exclusive monitors; cleared by `CLREX`, exception entry/return (ARMv7+), or competing store to reservation granule. | `ovl.arm.exclusive` (`Architectural`) | `T2-ARM-006` |
| `D-27` | `riscv64` | `LR.W` / `SC.W` / `LR.D` / `SC.D` | CRITICAL | `riscv.rv32a.sinc:111-129` stores `RESERVE`, `RESERVE_ADDRESS`, `RESERVE_LENGTH` in plain per-CPU registers. Never cleared on intervening peer-hart/DMA store or exception/`MRET`/`SRET`, and on `sc` address/length mismatch jumps directly to `inst_next` **without** clearing `RESERVE`! | `LR` registers a reservation set; `SC` **always** invalidates the local reservation regardless of success or failure; intervening stores from another hart/DMA or exception handling invalidate it; atomic across harts. | `ovl.riscv.lr_sc` (`Architectural` — lift-time rewrite to SoftMMU monitor) | `T2-RV64-005` |
| `D-28` | `x86_64` | `LOCK CMPXCHG` / `LOCK XADD` / `LOCK XCHG` / `CMPXCHG16B` | CRITICAL | `LOCK`/`UNLOCK` are opaque `CALLOTHER`s bracketing plain non-atomic load-compute-store P-Code (`ia.sinc:3066+`). Fails atomicity under MTTCG and misses `#UD` when `LOCK` precedes a non-memory or disallowed opcode. | Executes atomic RMW (single-core: atomic w.r.t. IRQ/quantum; MTTCG: host atomic CAS/128-bit CAS or SoftMMU exclusive lock) with full memory barrier; `LOCK` on illegal destination raises `#UD`; `CMPXCHG16B` requires 16-byte alignment (`#GP(0)` otherwise). Note: `CMPXCHG` always writes either dest (if equal) or `EAX/RAX` (if unequal), zero-extending 32-bit dest in 64-bit mode. | `ovl.x86.lock_rmw` (`Architectural`) | `T2-X86-008` |

### 2.7 Cache Maintenance & Instruction-Stream Barriers

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-29` | `aarch64` | `IC_IALLU`, `IC_IALLUIS`, `IC_IVAU`, `DC_CIVAC`, `DC_CVAU`, `DC_ZVA`, `DC_GVA` | HIGH | Opaque `IC_*` / `DC_*` `CALLOTHER`s. | `DC ZVA` zeroes `4 << DCZID_EL0.BS` aligned bytes (subject to `SCTLR_EL1.DZE`, `DCZID_EL0.DZP`); `IC IVAU`/`IC IALLU*` flush/invalidate JIT translation cache for the VA/all (and cross-core for `*IS`); `DC CIVAC`/`CVAU` act as SMC coherence points (and flush dirty pages if cache modeling enabled). | `ovl.aarch64.cache` (`Behavioral` for D-cache, `Architectural` for `DC ZVA` & `IC_*` JIT flush) | `T2-A64-008` |
| `D-30` | `aarch64` / `arm` | `ISB`, `DMB`, `DSB` | HIGH | Opaque `InstructionSynchronizationBarrier`, `DataMemoryBarrier`, `DataSynchronizationBarrier` `CALLOTHER`s. | `ISB` terminates the translation block and flushes pipeline (ensuring preceding sysreg/`IC_*` changes take effect immediately); `DMB`/`DSB` emit host memory fences under MTTCG. (Note: unlike Icicle's no-op, Gondeli **must** end the basic block on `ISB`.) | `ovl.arm.barriers` (`Architectural`) | `T2-A64-009`, `T2-ARM-007` |
| `D-31` | `riscv64` | `FENCE`, `FENCE.I` | HIGH | Opaque `fence`, `fence.i` `CALLOTHER`s. | `FENCE` emits host memory ordering fence under MTTCG; `FENCE.I` terminates the block and synchronizes the instruction fetch stream (flushing stale JIT blocks for modified pages). | `ovl.riscv.fence` (`Architectural`) | `T2-RV64-006` |
| `D-32` | `x86_64` | `CLFLUSH`, `CLFLUSHOPT`, `CLWB`, `CLZERO`, `WBINVD`, `INVD`, `MFENCE`/`LFENCE`/`SFENCE` | MEDIUM | Opaque `CALLOTHER`s (or empty). | `CLZERO` zeroes 64-byte cache line; `WBINVD`/`INVD` require CPL0; `CLFLUSH*`/`CLWB` check read permission on address (fault `#PF` if unmapped); `MFENCE`/`SFENCE`/`LFENCE` emit host fences under MTTCG. | `ovl.x86.cache_fence` (`Behavioral`) | `T2-X86-009` |

### 2.8 Architecture-Specific `x86_64` Quirks

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-33` | `x86_64` | `REP`/`REPE`/`REPNE` string ops (`MOVSB/W/D/Q`, `STOS*`, `LODS*`, `CMPS*`, `SCAS*`) | CRITICAL | `ia.sinc:1456-1483, 1548-1556, 4194`: `rep` decrements `RCX`/`ECX`/`CX` **before** building `eseDI1`/`dseSI1` (which also advance `RDI`/`RSI` via `RDI = RDI + 1 - 2*zext(DF)`!) and **before** executing the memory load/store! Furthermore, `reptail` loops via `goto inst_start` without checking pending IRQs or `icount`. | On a page fault during iteration `i`, hardware reports `RIP` at the instruction with `RCX`, `RSI`, and `RDI` reflecting **unmodified** iteration `i` (so the OS can demand-page and resume cleanly). Pending IRQs are deliverable between iterations, and each iteration consumes `icount`. Also `REPE`/`REPNE` apply only to `CMPS*`/`SCAS*` (ignored/treated as `REP` on `MOVS*`/`STOS*`). | `ovl.x86.rep_string` (`Architectural` — lift-time rewrite: load/store first, update regs & `icount`, yield to IRQ/chunk loop) | `T2-X86-010` |
| `D-34` | `x86_64` | Auxiliary carry flag `AF` & parity flag `PF` | MEDIUM | `ia.sinc:2149-2154` `resultflags`: computes `PF = ((popcount(result & 0xff) & 1:1) == 0)` (correct), but explicitly omits `AF` (`# AF not implemented`). | `AF` reflects carry/borrow out of bit 3 on `ADD`/`SUB`/`ADC`/`SBB`/`CMP`/`INC`/`DEC`/`NEG` (observed via `PUSHF`/`LAHF`/`DAA`/`DAS`/`AAA`/`AAS` and differential T2 tests). | `ovl.x86.af_flag` (`Architectural` — compute `AF = ((a ^ b ^ res) & 0x10) != 0` in overlay; dead-flag DCE strips it when unread!) | `T2-X86-011` |
| `D-35` | `x86_64` | Undefined shift/rotate flags (`SHL`/`SHR`/`SAR`/`SHLD`/`SHRD`/`ROL`/`ROR`) | MEDIUM | `ia.sinc:2206-2209` `shlflags`: leaves `OF` unchanged when `count != 1`; for 8/16-bit shifts masks `count = CL & 0x1f`, so `count >= width` shifts `op1 << (count - 1)` yielding `0` (not always matching silicon). | When `count == 0`, all flags are unchanged. When `count == 1`, `OF` is architecturally defined. When `count > 1`, `OF` is architecturally undefined (Intel/AMD/QEMU diverge on exact values; `CF` is undefined when `count >= width` on 8/16-bit). | `ovl.x86.shift_flags` (`Behavioral` — mask undefined `OF`/`CF` bits in T2 oracle comparison unless pinning exact vendor profile) | `T2-X86-012` |
| `D-36` | `x86_64` | `CPUID` | HIGH | `ia.sinc:3156-3225` dispatches on `EAX` across 17 separate `cpuid_*_info` `CALLOTHER`s returning `tmpdata:16`, **ignoring `ECX` subleaf** (required for leaves `0x04`, `0x07`, `0x0b`, `0x0d`, `0x1f`). Older Ghidra versions returned via memory write. | Reads `(EAX, ECX)` and writes `(EAX, EBX, ECX, EDX)` according to emulated CPU model (e.g., deterministic baseline `x86-64-v2` / `v3` matching implemented SIMD overlays!). | `ovl.x86.cpuid` (`Architectural` — single `(eax, ecx)` profile handler wired to all 17 ops) | `T2-X86-013` |
| `D-37` | `x86_64` | `RDTSC`, `RDTSCP`, `RDRAND`, `RDSEED` | MEDIUM | Opaque `CALLOTHER`s. | `RDTSC`/`RDTSCP` return monotonic cycle counter derived from deterministic `SimTime` (and `IA32_TSC_AUX` in `ECX` for `RDTSCP`), subject to `CR4.TSD`. `RDRAND`/`RDSEED` draw from deterministic seeded CSPRNG (or log to TTD) and set `CF=1`. | `ovl.x86.tsc_rng` (`Behavioral`, deterministic) | `T2-X86-014` |
| `D-38` | `x86_64` | `FS`/`GS` base, `RDFSBASE`/`WRFSBASE`/`SWAPGS`, 32-bit zero-ext | HIGH | `FS_OFFSET`/`GS_OFFSET` are flat registers without `CR4.FSGSBASE` checks or CPL0 check on `SWAPGS`; in 32-bit/16-bit protected/real mode, segment limit/base checks are often omitted. | 64-bit mode uses full 64-bit `FS_BASE`/`GS_BASE` (TLS, per-CPU Linux struct) and `SWAPGS` swaps `GS_BASE <-> KERNEL_GS_BASE` (CPL0). 32-bit writes to GPRs zero-extend to 64 bits (including `CMOVcc` even when predicate is false!). | `ovl.x86.segments` (`Architectural`) | `T2-X86-015` |

### 2.9 Architecture-Specific `arm` / `thumb` Quirks

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-39` | `arm` / `thumb` | Thumb-2 `IT` (If-Then) blocks & `ITSTATE` | CRITICAL | `ARM.sinc:278-289` propagates `ItCond` statically via `globalset(inst_next, condit)` and uses `CheckInIT_*` to suppress flag updates inside `IT` blocks. However: (a) context is static, so `CPSR.IT`/`EPSR.IT` is not dynamically saved/restored across exceptions or resumed after a fault inside an `IT` block; (b) pre-v7/legacy constructors omit predicate checks if `itmode`/`cond_mask` context is lost across basic-block cache boundaries. | Dynamic 8-bit `ITSTATE` in `CPSR`/`EPSR` advances after every non-branch instruction (or clears to 0 on exit/branch), suppresses condition-flag writes for 16-bit ALU ops, and is saved/restored across interrupts/faults so execution resumes on the exact predicated slot. | `ovl.arm.it_block` (`Architectural` — embed `ITSTATE` in `ContextState` & `LiftKey`, advance/save on exception) | `T2-ARM-008` |
| `D-40` | `arm` / `thumb` | Thumb interworking (`TMode` / `TB` / `ISAModeSwitch`) | CRITICAL | Ghidra 12.1 removed the `ISAModeSwitch` register in ARM SLEIGH and replaced it with a `.pspec` alias (`TB -> ISAModeSwitch`, seen in `ARMt.pspec:46`, `ARMCortex.pspec:24`). `TMode` is a decode-time context bit (`ARM.sinc:90`). | `BX`/`BLX`/`LDR pc`/`POP {pc}` inspect bit 0 of the target address: `1` sets `CPSR.T = 1` (Thumb) and clears bit 0 (`target & !1`); `0` sets `CPSR.T = 0` (ARM, or raises `UsageFault::INVSTATE` on Cortex-M!). | `ovl.arm.interwork` (`Architectural` — sync `TB`/`CPSR.T` <-> `ContextState.TMode`, mask LSB, check Cortex-M `INVSTATE`) | `T2-ARM-009` |
| `D-41` | `arm` / `thumb` | `PC+4` (Thumb) / `PC+8` (ARM) read offset & `Align(PC, 4)` | CRITICAL | Some constructors read/write the `pc` varnode directly instead of `inst_start + 4/8` constants, breaking `pop {..., pc}` and `add r0, pc, #imm` if `pc` is not synced. | Reading `PC` yields `inst_addr + 8` in ARM state and `inst_addr + 4` in Thumb state; `LDR (literal)` / `ADR` / `ADD Rd, PC, #imm` in Thumb use `Align(inst_addr + 4, 4)`. | `ovl.arm.pc_offset` (`Architectural` — lift-time PC rewrite pass mirroring Icicle's `read_pc_patcher` + `Align(PC,4)`) | `T2-ARM-010` |
| `D-42` | `arm` / `thumb` | `LDM`/`STM` abort rollback, writeback & banked registers | HIGH | Emits sequential loads/stores updating `Rn` mid-sequence; banked `SP_*`/`LR_*`/`SPSR_*` across `USR`/`SYS`/`SVC`/`IRQ`/`FIQ`/`ABT`/`UND`/`MON` are not switched automatically on `CPSR.M` changes. | On data abort during `LDM`/`STM`, hardware restores base register `Rn` (Base Restored Abort Model in ARMv7); `LDM ^` / `STM ^` access user-mode registers; `CPSR.M` change swaps banked registers. | `ovl.arm.ldm_banked` (`Architectural`) | `T2-ARM-011` |

### 2.10 Architecture-Specific `riscv64` Quirks

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-43` | `riscv64` | `x0` (`zero`) register writes | HIGH | Some constructors emit writes to `zero` varnode instead of discarding them. | `x0` is hardwired to `0`; all writes are silently discarded while side effects (e.g., load page faults, `JAL` link suppression) still occur. | `ovl.riscv.zero_reg` (`Architectural` — lift-time rewrite discarding `zero` output) | `T2-RV64-007` |
| `D-44` | `riscv64` | Dynamic `FRM` & illegal rounding mode (`0b101`/`0b110`) | MEDIUM | Ignored; invalid `rm` encodings do not trap. | `rm == 0b111` selects `fcsr.frm`; `0b101`/`0b110` (in `rm` or `frm`) raise illegal-instruction exception. | `ovl.riscv.fp_rm` (`Architectural`) | `T2-RV64-008` |
| `D-45` | `riscv64` | `custom0..3*` & vector (`RVV`) `pcodeop`s | MEDIUM | Emitted as opaque `CALLOTHER`s (24 `custom*` + 8 vector/bf16 ops in `c5dfd33`). | Raise illegal-instruction trap unless vendor/RVV extension is enabled (and `mstatus.VS != Off` for RVV). | `ovl.riscv.ext` (`Unmodeled` by default; pluggable per SoC) | `T2-RV64-009` |
| `D-46` | `riscv64` | Misaligned loads/stores/jumps & `C` extension | MEDIUM | Assumes aligned or host-unaligned loads silently succeed without trapping; `IALIGN = 16` when `C` enabled, `32` otherwise. | Implementations without hardware misaligned support raise Load/Store Address Misaligned traps; `JALR` clears bit 0 and traps on bit 1 if `C` disabled. | `ovl.riscv.alignment` (`Architectural`, configurable policy) | `T2-RV64-010` |

### 2.11 Cross-Cutting `CALLOTHER` & Instruction-Set Gaps

| ID | Arch | Instructions / Op | Sev | SLEIGH Behavior (`c5dfd33`) | Hardware / QEMU TCG Behavior | Overlay ID & Target Fidelity | T2 Test ID |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `D-47` | `aarch64` / `x86_64` | Crypto, CRC32, and PAC (`crc32*`, `aes*`, `sha*`, `AuthIA`/`AuthDA`/`PAC*`) | HIGH | Emitted as opaque `CALLOTHER`s (`crc32b/w/x`, `aesenc*`, `AuthIA*`, etc.). | Standard ISA crypto/CRC/QARMA pointer-authentication behavior (required by glibc `strcmp`/hash, Linux kernel, and modern firmware). | `ovl.crypto_pac` (`Architectural` for CRC32/AES/SHA; `Architectural` or configurable key for PAC) | `T2-ALL-030` |
| `D-48` | `aarch64` / `arm` / `x86_64` | SLEIGH pseudo-temporary registers (`tmpCY`, `tmpOV`, `xmmTmp1`, etc.) | LOW | Declared in the `register` space rather than `unique`, causing naive emulators/JITs to persist them across blocks and pollute T2 state diffs. | Not architectural state; do not exist on hardware. | `ovl.sys.scratch_regs` (`Behavioral` — excluded from T2 diff and marked dead at instruction end) | `T2-ALL-031` |
| `D-49` | `all` | Unregistered `CALLOTHER` userop | CRITICAL | Emits `PcodeOp::CallOther(user_op)` with no body. | Executes real instruction or raises illegal-instruction exception. | Default fallback (`Unmodeled` — deterministic `UnmodeledOp` trap; zero silent NOPs) | `T2-ALL-032` |

---

## 3. Summary & Remediation Roadmap

| Category | Count | CRITICAL | HIGH | MEDIUM | LOW | Target Wave |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Privileged Sysregs / CSRs (`D-01..D-05`) | 5 | 5 | 0 | 0 | 0 | Wave 3 (EL0/user), Wave 4 (full EL1/M/S) |
| MMU & TLB (`D-06..D-11`) | 6 | 1 | 5 | 0 | 0 | Wave 3 (SoftMMU + VMSA/Sv39/x86) |
| Exceptions, IRQs & Security (`D-12..D-18`) | 7 | 6 | 1 | 0 | 0 | Wave 3 (syscalls/traps), Wave 4 (GICv3/NVIC/SAU/SMM) |
| Floating Point (`D-19..D-21`) | 3 | 0 | 1 | 2 | 0 | Wave 3 (softfloat + `f80`/`f16`/FMA) |
| Power / Wait Hints (`D-22..D-24`) | 3 | 0 | 0 | 3 | 0 | Wave 3 (`WFI`/`WFE`/`HLT` in `VirtualTimeDomain`) |
| Exclusive Monitors & Atomics (`D-25..D-28`) | 4 | 4 | 0 | 0 | 0 | Wave 3 (mandatory before running glibc/musl/kernels) |
| Cache & Barriers (`D-29..D-32`) | 4 | 0 | 3 | 1 | 0 | Wave 3 (`ISB`/`FENCE.I`/`IC_*`/`DC ZVA`) |
| `x86_64` Quirks (`D-33..D-38`) | 6 | 1 | 2 | 3 | 0 | Wave 1–3 (`REP`, `CPUID`, `AF`, `FS`/`GS` first) |
| `arm`/`thumb` Quirks (`D-39..D-42`) | 4 | 3 | 1 | 0 | 0 | Wave 1 (`TMode`/`TB`/`IT`/`PC`), Wave 3 (`LDM`/banked) |
| `riscv64` Quirks (`D-43..D-46`) | 4 | 0 | 1 | 3 | 0 | Wave 1 (`x0`), Wave 3 (`FRM`/alignment/ext) |
| `CALLOTHER` & Scratch (`D-47..D-49`) | 3 | 1 | 1 | 0 | 1 | Wave 1 (`Unmodeled` + scratch), Wave 3 (crypto/PAC) |
| **Total** | **49** | **21** | **15** | **12** | **1** | — |

### Priority Order for T2 Gate Activation

1. **Wave 1 (Lift & Decode):** `D-39` (`ITSTATE` in `ContextState`), `D-40` (`TMode`/`TB` fallback for Ghidra 12.1), `D-41` (ARM/Thumb `PC` offset), `D-43` (`x0` discard), `D-48` (scratch-reg list), `D-49` (fail-closed `Unmodeled`).
2. **Wave 3A (User-Space Oracle Parity vs `qemu-user` 11.1.4):** `D-25..D-28` (atomics), `D-29..D-31` (`DC ZVA`/`IC_*`/`ISB`/`FENCE.I`), `D-33..D-38` (`REP`, `AF`, `CPUID`, `RDTSC`, `FS`/`GS`), `D-19..D-21` (softfloat), `D-12`/`D-16`/`D-18` (syscalls), `D-47` (CRC32/AES).
3. **Wave 3B–4 (Full-System Kernel & Firmware):** `D-01..D-11` (sysregs/CSRs/MMU/TLB), `D-13..D-15` (GICv3, NVIC, TrustZone-M SAU), `D-17` (SMM), `D-22..D-24` (wait hints), `D-42` (banked ARM regs), `D-44..D-46` (RISC-V FP/ext/alignment).

---

## 4. Upstream `wazabin-sleigh` & `wazabin-pcode` Findings (Waves 1–2)

During Wave 1 4-ISA differential verification against `objdump` (commit `ff80ea7`) and Wave 2 decompiler/static-glibc runs, seven frontend/lowering discrepancies were discovered in upstream `wazabin-sleigh 0.1.15` (`MIT`) and `wazabin-pcode 0.1.4`. Unlike SLEIGH-spec semantic gaps in §2, these are parser/resolver/lowering defects in the SLEIGH compiler crate itself. Re-verify all seven whenever bumping `wazabin-sleigh` or `wazabin-pcode`.

### 4.1 Patched `wazabin-sleigh 0.1.15` Bugs (`third_party/wazabin-sleigh/`)

Vendored under `third_party/wazabin-sleigh/` (verbatim `MIT` `LICENSE` preserved, pinned `=0.1.15` via `[patch.crates-io]`, details in `third_party/wazabin-sleigh/PATCHES.md`):

| # | Sev | Location | Affected Instructions | Root Cause & Patch |
| --- | --- | --- | --- | --- |
| `W-01` | BLOCKER | `src/resolve.rs` (`resolve_pcode_expr`) | ARM Thumb `bl`, `blx`, `tbb` (`SetThumbMode(0/1)`) | PEG grammar parses `ident(int)` as `SubPieceMsb`. When `ident` is a declared `pcodeop`, `macro`, or builtin (not shadowed by a local), it remained `SubPieceMsb` over an implicit undefined temporary, dropping macro bodies and failing flat P-Code lowering as a discarded value expression. Patched to rewrite matching nodes into 1-arg `PcodeOp`/`MacroCall`/`FunctionCall` with `SizedInt`. |
| `W-02` | MAJOR | `src/resolve.rs` (`resolve_action`) | ARM Thumb-2 `ubfx`, `bfi`, `sbfx`, `bfc` | Disassembly-action assignments bound to read-only token fields (`FieldParent::Token(_)`) sharing the same identifier (e.g., `thLsbImm`'s `lsb = ...` collided with ARM32's 32-bit token field `lsb=(7,11)`), appending a 4-byte operand onto a 2-byte halfword and returning `NoMatch`. Patched to evaluate RHS before LHS and mint a constructor-scoped local in `action_locals` instead of binding to a token field. |
| `W-03` | MAJOR | `src/action.rs` (`Expr::eval_fallible`) | AArch64 64-bit `and`, `tst`, `ubfx` (`immr == 0`) | `DecodeWMask64`/`DecodeTMask64` evaluate `... << (64 - b_1621)`, producing shift distance `64` when `immr == 0`. Upstream returned `None` (`DecodeError::InvalidAction`) for shifts `>= 64`. Patched to saturate non-negative shifts `>= 64` deterministically (`0` for `Shl`, arithmetic `l >> 63` for `Shr`, preserving `None` for negative shifts), matching Ghidra's signed 64-bit `intb` semantics. |
| `W-04` | MAJOR | `src/runtime/pcode/collect.rs` (`resolve_field_value`) | ARM Thumb-2 `mrc`/`mcr`/`cdp` (`thcpn`, `thCRn`, `thCRm`, e.g. `mrc p15,0,r5,c13,c0,3`) | Upstream returned `None` for `FieldValue::String(_)` (`attach names` fields), leaving `Ident::Field` unresolved and failing flat P-Code lowering with `unresolved field reached p-code lowering`. Patched to return `Some(Resolved::Int { value: raw_value, size })`, matching Ghidra `NameSymbol` semantics where `attach names` affects only disassembly display text. |

### 4.2 `wazabin-pcode 0.1.4` Lowering Workarounds (`crates/gndli-sleigh/src/wazabin.rs`)

Handled on the fallback path of `WazabinBackend::lower_pcode` (zero cost when `insn.pcode_ops()` succeeds) via `normalize_ast_for_lowering` before retrying `lower_instruction`:

| # | Sev | Trigger | Affected Instructions | Root Cause & Workaround |
| --- | --- | --- | --- | --- |
| `P-01` | MAJOR | `AddressSizeMismatch` | RISC-V CSR ops (`export *[csreg]:8 csr_reg`) | `lower_load`/`lower_store` lower `load.ptr` with `requested_output = None`, leaving disassembly-action constants at 8-byte width instead of the target space's declared `addr_size` (2 bytes for `csreg`). Workaround truncates constant pointer widths to the target space's `addr_size` before lowering. |
| `P-02` | MAJOR | `InvalidRange` | `x86_64` AVX2 `vextracti128` (`YmmReg1[0,128]`, `[128,128]`) | `validate_range` rejects bit-range slices strictly wider than 64 bits even when byte-aligned. Workaround rewrites byte-aligned `> 64`-bit `Range` nodes into `SubPieceLsb`/`SubPieceMsb`. |
| `P-03` | MAJOR | `InvalidRange` | `x86_64` SSE2/MMX `pshuflw`/`pshufw` (`imm8:8`, e.g. `f2 0f 70 c2 00` / `f2 0f 70 c8 00`) | `lower_expr` rejects `SubPieceLsb { src, count }` when `count > input.size` (`invalid bit range [0, 64] for 8-bit storage`). In Ghidra SLEIGH, `imm8:8` on a 1-byte unsigned immediate token field specifies an 8-byte (zero-extended) constant. Workaround widens `SubPieceLsb` over narrower `SizedInt` (or explicit-size expressions via `zext`) to `count` bytes. |

---

## 5. Additional Wave 2B SLEIGH & Static-glibc Findings

Discovered during Wave 2B T2 differential testing against `qemu-user` 11.1.4 (11,024 vectors across 5 ISA modes) and static `gcc -static` ELF probing:

| # | Arch | SLEIGH Location / Instruction | Sev | Behavior & Status |
| --- | --- | --- | --- | --- |
| `D-50` | `x86_64` | `x86/data/languages/ia.sinc:2218,2223` (`shrflags`/`shrdflags`) | HIGH | `conditionalAssign(OF, count==1, 0, ...)` has swapped branches and writes `0` instead of preserving `OF`, clobbering `OF` on `count == 0` and clearing `OF` on `count == 1`. Compensated in `gndli-emu` (`710b0cd`) and `gndli-jit` (`fdfba9f`). |
| `D-51` | `arm` | `ARM/data/languages/ARMinstructions.sinc:2949-2977` (ARM32 `ldrex*`) | HIGH | Omits `ExclusiveAccess(Rn)` on ARM32 `ldrex{,b,h,d}` (Thumb-2 emits it), while `strex*` calls `hasExclusiveAccess(Rn)`. Compensated in `gndli-emu` (`710b0cd`) and `gndli-jit` (`fdfba9f`). |
| `D-52` | `arm` / `thumb` | `ARM/data/languages/ARMinstructions.sinc:5011,6053` (`sdiv`/`udiv`) | MEDIUM | Omits the ARMv7/v8 `b == 0 -> 0` guard (and `INT_MIN / -1 -> INT_MIN` wrapping matches hardware across ARM/AArch64/RISC-V). Compensated in `gndli-emu` (`710b0cd`) and `gndli-jit` (`fdfba9f`). |
| `D-53` | `x86_64` | `x86/data/languages/ia.sinc:3277-3625` (`DIV`/`IDIV`) | HIGH | Divides at `2 * width` and truncates without checking half-width quotient overflow (`#DE`). Compensated in `gndli-emu` (`710b0cd`) and `gndli-jit` (`fdfba9f`). |
| `D-54` | `aarch64` / `riscv64` | Static glibc probes (`NEON_umaxp`, `abort()`) | LOW (info) | On full `gcc -static` ELFs: `aarch64` hit `UnmodeledOp NEON_umaxp` after 5,034 insns; `riscv64` reached glibc `abort()` (exit 134) after 115,888 insns (likely missing `AT_PHDR`/`AT_PHNUM`/`AT_PHENT` auxv or `readlinkat`/`riscv_hwprobe`). Earlier `x86_64` `pshuflw` (133,055 insns) and Thumb-2 `mrc p15,0,r5,c13,c0,3` (1,350 insns) hits are resolved by `P-03` and `W-04` above. |
