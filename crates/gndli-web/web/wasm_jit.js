// SPDX-License-Identifier: MIT OR Apache-2.0
// Live Wasm-in-Wasm JIT runner executing inside the Web Worker alongside `gndli_web.wasm`.
// Instantiates JIT-emitted `.wasm` blocks directly against `gndli_web.wasm`'s exported memory
// and helper exports, with strict `regs_ptr`/`tlb_ptr` refresh and `smc_epoch` invalidation.
// `WasmJitCtx` byte offsets (matches `crates/gndli-jit/src/wasm_jit/mod.rs`).
const CTX_NEXT_PC = 0;
const CTX_INSNS_EXECUTED = 8;
const CTX_ICOUNT_BUDGET = 16;
const CTX_EXIT_REASON = 28;
const CTX_NEXT_CTX_W0 = 32;
const CTX_SMC_PENDING = 36;
// `JitExitReason` discriminants (matches `crates/gndli-jit/src/abi.rs`).
const EXIT_NEXT_BLOCK = 0;
const EXIT_BUDGET = 1;
const EXIT_BAILOUT = 2;
const EXIT_FAULT = 3;
const EXIT_HALT = 4;
const EXIT_SYSCALL = 5;
const EXIT_BREAKPOINT = 6;
const EXIT_SMC = 7;
const EXIT_PANIC = 8;
const DEFAULT_HOT_THRESHOLD = 4;
const MAX_CACHED_BLOCKS = 4096;
const MAX_HIT_ENTRIES = 32768;
const MAX_CHAIN_ITERS = 250_000;
const MAX_WEB_EMU_INSNS = 100_000_000;
const MASK_U32 = 0xffffffffn;
function hasNonEmptyHex(params) {
    const raw = params["hex"] ?? params["bytes_hex"];
    return typeof raw === "string" && raw.trim().length > 0;
}
export function shouldInvalidateJitForEmuParams(params) {
    return Boolean(params["reset"]) || hasNonEmptyHex(params);
}
export function clampMaxInsns(raw, fallback = 1000) {
    const num = Number(raw ?? fallback);
    if (!Number.isFinite(num))
        return fallback;
    return Math.max(0, Math.min(MAX_WEB_EMU_INSNS, Math.trunc(num)));
}
function readEmuActiveAndIcount(wasm) {
    const info = wasm.dispatch("info", {});
    if (!info?.emu_active)
        return { active: false, icount: 0 };
    const regs = wasm.dispatch("emu_regs", {});
    return { active: true, icount: Number(regs.icount ?? 0) };
}
export function runTier0WithDelta(wasm, params, compiledBlocks, bailouts = 0, smcFlushes = 0) {
    const fresh = shouldInvalidateJitForEmuParams(params);
    const before = fresh ? 0 : readEmuActiveAndIcount(wasm).icount;
    const t0 = performance.now();
    const data = wasm.dispatch("emu_run", params);
    const elapsedMs = Math.max(0.001, performance.now() - t0);
    const after = Number(data.icount ?? before);
    const delta = Math.max(0, after - before);
    return {
        ...data,
        jit: {
            active: false,
            mips: delta / (elapsedMs * 1000),
            compiledBlocks,
            insns: delta,
            elapsedMs,
            exit: data.exit ?? "ok",
            bailouts,
            smcFlushes,
        },
    };
}
function exitLabel(code) {
    switch (code) {
        case EXIT_NEXT_BLOCK:
            return "next";
        case EXIT_BUDGET:
            return "budget";
        case EXIT_BAILOUT:
            return "bailout";
        case EXIT_FAULT:
            return "fault";
        case EXIT_HALT:
            return "halt";
        case EXIT_SYSCALL:
            return "syscall";
        case EXIT_BREAKPOINT:
            return "breakpoint";
        case EXIT_SMC:
            return "smc";
        case EXIT_PANIC:
            return "panic";
        default:
            return `exit(${code})`;
    }
}
function blockKey(pcLo, pcHi, ctxW0) {
    return `${pcLo >>> 0}:${pcHi >>> 0}:${ctxW0 >>> 0}`;
}
export class WasmJitRunner {
    wasm;
    blocks = new Map();
    rejected = new Set();
    hits = new Map();
    lastSmcEpoch = 0;
    smcFlushes = 0;
    bailouts = 0;
    constructor(wasm) {
        this.wasm = wasm;
    }
    isAvailable() {
        return this.wasm.capabilities.hasJit;
    }
    compiledCount() {
        return this.blocks.size;
    }
    invalidate(countAsSmc = false) {
        if (this.blocks.size > 0 || this.rejected.size > 0) {
            if (countAsSmc)
                this.smcFlushes += 1;
        }
        this.blocks.clear();
        this.rejected.clear();
        this.hits.clear();
    }
    reset() {
        this.invalidate(false);
        this.lastSmcEpoch = 0;
        this.smcFlushes = 0;
        this.bailouts = 0;
        this.wasm.exports.gndli_jit_reset?.();
    }
    readInfo() {
        const infoFn = this.wasm.exports.gndli_jit_info_ptr;
        if (typeof infoFn !== "function") {
            throw new Error("gndli_jit_info_ptr export missing");
        }
        const base = infoFn() >>> 0;
        const dv = new DataView(this.wasm.memory.buffer, base, 40);
        return {
            ctxPtr: dv.getUint32(0, true),
            regsPtr: dv.getUint32(4, true),
            uniquePtr: dv.getUint32(8, true),
            tlbPtr: dv.getUint32(12, true),
            regsLen: dv.getUint32(16, true),
            tlbGen: dv.getUint32(20, true),
            pcLo: dv.getUint32(24, true),
            pcHi: dv.getUint32(28, true),
            ctxW0: dv.getUint32(32, true),
            smcEpoch: dv.getUint32(36, true),
        };
    }
    makeImports() {
        const ex = this.wasm.exports;
        const memLoad = ex.gndli_jit_mem_load;
        const memStore = ex.gndli_jit_mem_store;
        const bailout = ex.gndli_jit_bailout;
        if (!memLoad || !memStore || !bailout) {
            throw new Error("gndli_jit helper exports missing");
        }
        return {
            env: {
                memory: this.wasm.memory,
                mem_load: memLoad,
                mem_store: memStore,
                bailout,
            },
        };
    }
    async compileBlock(pcLo, pcHi, ctxW0) {
        const compileFn = this.wasm.exports.gndli_jit_compile;
        if (typeof compileFn !== "function")
            return null;
        const packed = compileFn(pcLo >>> 0, pcHi >>> 0, ctxW0 >>> 0);
        const bytes = this.wasm.readPackedBytes(packed);
        if (!bytes || bytes.byteLength === 0)
            return null;
        const imports = this.makeImports();
        let instance;
        try {
            const mod = new WebAssembly.Module(bytes);
            instance = new WebAssembly.Instance(mod, imports);
        }
        catch (err) {
            // Main-thread fallback when synchronous compilation/instantiation exceeds the 4 KiB cap.
            if (err instanceof RangeError) {
                const mod = await WebAssembly.compile(bytes);
                instance = await WebAssembly.instantiate(mod, imports);
            }
            else {
                console.warn("Wasm JIT block compilation rejected by runtime", err);
                return null;
            }
        }
        const run = instance.exports["run"];
        if (typeof run !== "function") {
            console.warn("Wasm JIT block missing exported `run` function");
            return null;
        }
        return run;
    }
    syncOut() {
        const outFn = this.wasm.exports.gndli_jit_sync_out;
        if (typeof outFn !== "function") {
            throw new Error("gndli_jit_sync_out export missing");
        }
        const packed = outFn();
        const val = typeof packed === "bigint" ? packed : BigInt(packed);
        if (val === 0n)
            return {};
        return this.wasm.parseEnvelope(packed, "jit_sync_out");
    }
    checkSmc(epoch) {
        if (epoch !== this.lastSmcEpoch) {
            this.lastSmcEpoch = epoch;
            this.invalidate(true);
        }
    }
    async runUser(params, hotThreshold = DEFAULT_HOT_THRESHOLD) {
        const maxInsns = clampMaxInsns(params["max_insns"], 1000);
        const resetRequested = Boolean(params["reset"]);
        const hasHex = hasNonEmptyHex(params);
        const recordTtd = Boolean(params["record_ttd"]);
        if (resetRequested || hasHex) {
            this.invalidate(false);
        }
        // Fall back cleanly to Tier-0 when JIT ABI is absent, TTD is recording, or budget is 0.
        if (!this.isAvailable() || recordTtd || maxInsns === 0) {
            return runTier0WithDelta(this.wasm, params, this.blocks.size, this.bailouts, this.smcFlushes);
        }
        const syncInFn = this.wasm.exports.gndli_jit_sync_in;
        if (typeof syncInFn !== "function") {
            return runTier0WithDelta(this.wasm, params, this.blocks.size, this.bailouts, this.smcFlushes);
        }
        const hasInlineOverrides = params["entry"] !== undefined
            || params["regs"] !== undefined
            || params["base"] !== undefined
            || (typeof params["stdin_hex"] === "string" && params["stdin_hex"].trim().length > 0);
        const threshold = Math.max(1, Math.floor(hotThreshold));
        const t0 = performance.now();
        let remaining = BigInt(maxInsns);
        let totalRetired = 0n;
        let lastExit = "ok";
        const startBailouts = this.bailouts;
        const startSmc = this.smcFlushes;
        let initialized = false;
        // `emu.rs` only treats `max_insns: 0` as a 0-insn no-op when `reset: true`.
        if (resetRequested || hasHex) {
            this.wasm.dispatch("emu_run", { ...params, reset: true, max_insns: 0 });
            initialized = true;
        }
        else if (hasInlineOverrides) {
            const beforeState = readEmuActiveAndIcount(this.wasm);
            if (!beforeState.active) {
                this.wasm.dispatch("emu_run", { ...params, reset: true, max_insns: 0 });
                initialized = true;
            }
            else {
                // Apply entry/regs overrides on an existing emulator and account for the 1-insn step.
                const stepData = this.wasm.dispatch("emu_run", {
                    ...params,
                    reset: false,
                    max_insns: 1,
                });
                initialized = true;
                const delta = Math.max(0, Number(stepData.icount ?? beforeState.icount) - beforeState.icount);
                totalRetired += BigInt(delta);
                remaining = remaining > BigInt(delta) ? remaining - BigInt(delta) : 0n;
                lastExit = stepData.exit ?? "ok";
                const exitLow = lastExit.toLowerCase();
                const isStepLimit = exitLow.includes("budget") || exitLow.includes("limit") || exitLow.includes("step");
                if (remaining === 0n || !isStepLimit) {
                    const elapsedMs = Math.max(0.001, performance.now() - t0);
                    return {
                        ...stepData,
                        exit: lastExit,
                        jit: {
                            active: false,
                            mips: Number(totalRetired) / (elapsedMs * 1000),
                            compiledBlocks: this.blocks.size,
                            insns: Number(totalRetired),
                            elapsedMs,
                            exit: lastExit,
                            bailouts: 0,
                            smcFlushes: 0,
                        },
                    };
                }
            }
        }
        for (let outer = 0; outer < MAX_CHAIN_ITERS && remaining > 0n; outer += 1) {
            let rc = syncInFn(0, remaining);
            if (rc === -1 && !initialized) {
                // Lazily initialize emulator with `reset: true, max_insns: 0` (no extra step).
                this.wasm.dispatch("emu_run", { ...params, reset: true, max_insns: 0 });
                initialized = true;
                rc = syncInFn(0, remaining);
            }
            if (rc === -3) {
                // TTD or shadow taint became active; finish remaining budget without wiping emu state.
                const beforeFb = readEmuActiveAndIcount(this.wasm).icount;
                const fallback = this.wasm.dispatch("emu_run", {
                    max_insns: Number(remaining),
                    reset: false,
                    record_ttd: recordTtd,
                });
                const fbDelta = Math.max(0, Number(fallback.icount ?? beforeFb) - beforeFb);
                const totalInsns = Number(totalRetired) + fbDelta;
                const elapsedMs = Math.max(0.001, performance.now() - t0);
                return {
                    ...fallback,
                    jit: {
                        active: false,
                        mips: totalInsns / (elapsedMs * 1000),
                        compiledBlocks: this.blocks.size,
                        insns: totalInsns,
                        elapsedMs,
                        exit: fallback.exit ?? "ok",
                        bailouts: this.bailouts - startBailouts,
                        smcFlushes: this.smcFlushes - startSmc,
                    },
                };
            }
            if (rc < 0) {
                lastExit = rc === -2 ? "halted" : `sync_in(${rc})`;
                break;
            }
            let info = this.readInfo();
            this.checkSmc(info.smcEpoch);
            let pcLo = info.pcLo;
            let pcHi = info.pcHi;
            let ctxW0 = info.ctxW0;
            let exitCode = EXIT_NEXT_BLOCK;
            // Tight block-chaining loop while blocks remain hot and compiled in-memory.
            for (let chain = 0; chain < 4096; chain += 1) {
                const key = blockKey(pcLo, pcHi, ctxW0);
                let fn = this.blocks.get(key);
                if (!fn && !this.rejected.has(key)) {
                    const hits = (this.hits.get(key) ?? 0) + 1;
                    if (this.hits.size >= MAX_HIT_ENTRIES)
                        this.hits.clear();
                    this.hits.set(key, hits);
                    if (hits >= threshold) {
                        // Snapshot smcEpoch before awaiting compile; discard block if epoch advanced.
                        const preEpoch = info.smcEpoch;
                        const compiled = await this.compileBlock(pcLo, pcHi, ctxW0);
                        info = this.readInfo();
                        if (info.smcEpoch !== preEpoch) {
                            this.checkSmc(info.smcEpoch);
                            exitCode = EXIT_SMC;
                            const dv = new DataView(this.wasm.memory.buffer, info.ctxPtr, 40);
                            dv.setUint32(CTX_EXIT_REASON, EXIT_SMC, true);
                            break;
                        }
                        if (compiled) {
                            if (this.blocks.size >= MAX_CACHED_BLOCKS) {
                                this.blocks.clear();
                            }
                            this.blocks.set(key, compiled);
                            fn = compiled;
                        }
                        else {
                            this.rejected.add(key);
                        }
                    }
                }
                if (!fn) {
                    exitCode = EXIT_BAILOUT;
                    const dv = new DataView(this.wasm.memory.buffer, info.ctxPtr, 40);
                    dv.setUint32(CTX_EXIT_REASON, EXIT_BAILOUT, true);
                    break;
                }
                const blockRc = fn(info.regsPtr, info.ctxPtr) | 0;
                const dv = new DataView(this.wasm.memory.buffer, info.ctxPtr, 40);
                exitCode = blockRc || dv.getUint32(CTX_EXIT_REASON, true);
                const smcPending = dv.getUint32(CTX_SMC_PENDING, true);
                if (smcPending !== 0) {
                    this.invalidate(true);
                    exitCode = EXIT_SMC;
                    break;
                }
                const nextPc = dv.getBigUint64(CTX_NEXT_PC, true);
                pcLo = Number(nextPc & MASK_U32) >>> 0;
                pcHi = Number((nextPc >> 32n) & MASK_U32) >>> 0;
                ctxW0 = dv.getUint32(CTX_NEXT_CTX_W0, true);
                const budgetLeft = dv.getBigUint64(CTX_ICOUNT_BUDGET, true);
                if (exitCode !== EXIT_NEXT_BLOCK || budgetLeft === 0n) {
                    break;
                }
            }
            const preDv = new DataView(this.wasm.memory.buffer, info.ctxPtr, 40);
            const jitRetired = preDv.getBigUint64(CTX_INSNS_EXECUTED, true);
            if (exitCode === EXIT_BAILOUT) {
                this.bailouts += 1;
            }
            const out = this.syncOut();
            if (typeof out.smc_epoch === "number") {
                this.checkSmc(out.smc_epoch);
            }
            let retired;
            if (typeof out.budget_remaining === "number" && Number.isFinite(out.budget_remaining)) {
                const nextRem = BigInt(Math.max(0, Math.floor(out.budget_remaining)));
                retired = remaining > nextRem ? remaining - nextRem : 0n;
                remaining = nextRem;
            }
            else {
                const exec = typeof out.insns_executed === "number"
                    ? BigInt(Math.max(0, Math.floor(out.insns_executed)))
                    : jitRetired;
                const step = out.stepped ? 1n : (exitCode === EXIT_BAILOUT ? 1n : 0n);
                retired = exec + step;
                remaining = remaining > retired ? remaining - retired : 0n;
            }
            totalRetired += retired;
            lastExit = out.exit ?? exitLabel(exitCode);
            if (out.done || out.halted || remaining === 0n)
                break;
            if (exitCode === EXIT_HALT
                || exitCode === EXIT_FAULT
                || exitCode === EXIT_BREAKPOINT
                || exitCode === EXIT_PANIC) {
                break;
            }
            // On zero-progress BudgetExhausted, sync_out steps 1 Tier-0 insn; stop if no progress at all.
            if (retired === 0n && exitCode !== EXIT_SMC) {
                break;
            }
        }
        const elapsedMs = Math.max(0.001, performance.now() - t0);
        const insnsNum = Number(totalRetired);
        const mips = insnsNum / (elapsedMs * 1000);
        const regsData = this.wasm.dispatch("emu_regs", {});
        const telemetry = {
            active: true,
            mips,
            compiledBlocks: this.blocks.size,
            insns: insnsNum,
            elapsedMs,
            exit: lastExit,
            bailouts: this.bailouts - startBailouts,
            smcFlushes: this.smcFlushes - startSmc,
        };
        return { ...regsData, exit: lastExit, jit: telemetry };
    }
}
