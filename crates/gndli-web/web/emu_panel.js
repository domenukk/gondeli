// SPDX-License-Identifier: MIT OR Apache-2.0
// Controller for the Emu / TTD tab: Tier-0, Wasm-in-Wasm JIT, reverse stepping (`bs`),
// reverse continue (`bc`) with breakpoints, TTD scrubber, and built-in runnable demos.
import { EMU_DEMOS } from "./demos.js";
import { clearNode, el } from "./dom.js";
import { renderEmuState } from "./render.js";
import { errorMessage } from "./wasm.js";
function parseBreakpointsInput(raw) {
    return raw
        .split(/[\s,]+/)
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
}
export function resetEmuDisplay(dom) {
    dom.emuScrub.min = "0";
    dom.emuScrub.max = "0";
    dom.emuScrub.value = "0";
    dom.emuScrub.disabled = true;
    dom.emuRev.disabled = true;
    if (dom.emuRevCont)
        dom.emuRevCont.disabled = true;
    dom.emuStatus.textContent = "idle · pc — · 0/0";
    if (dom.emuJitStats) {
        dom.emuJitStats.textContent = "0.00 MIPS · 0 blocks · 0 insns · idle";
    }
    clearNode(dom.emuRegs);
    dom.emuRegs.appendChild(el("div", "empty-state", "Load an ISA and binary (or choose a demo / raw hex), then run."));
    dom.emuStdout.textContent = "";
}
export async function refreshEmuRegs(state, dom, setStatus) {
    if (!state.wasm || !state.info?.emu_active)
        return;
    try {
        renderEmuState(dom, await state.wasm.dispatch("emu_regs", {}));
    }
    catch (err) {
        setStatus(`emu_regs: ${errorMessage(err)}`, true);
    }
}
export function wireEmuPanel(state, dom, hooks) {
    let demoLinuxUser = null;
    const invokeEmu = async (op, params, allowJit = false) => {
        if (!state.wasm)
            return;
        try {
            const useJit = allowJit
                && !hooks.isJitLocked()
                && state.jitEnabled
                && !dom.emuTtd.checked
                && state.wasm.capabilities.hasJit;
            const data = op === "emu_run"
                ? await state.wasm.emuRunJit(params, useJit)
                : await state.wasm.dispatch(op, params);
            renderEmuState(dom, data);
            hooks.setStatus(`${op}: ${data.exit ?? "ok"} @ ${data.pc ?? "—"} (${data.icount ?? 0})`);
        }
        catch (err) {
            hooks.setStatus(`${op} failed: ${errorMessage(err)}`, true);
        }
    };
    if (dom.emuDemoSelect) {
        clearNode(dom.emuDemoSelect);
        const placeholder = el("option", undefined, "Demo…");
        placeholder.value = "";
        dom.emuDemoSelect.appendChild(placeholder);
        for (const demo of EMU_DEMOS) {
            const opt = el("option", undefined, demo.label);
            opt.value = demo.id;
            dom.emuDemoSelect.appendChild(opt);
        }
        dom.emuDemoSelect.addEventListener("change", () => {
            const id = dom.emuDemoSelect?.value ?? "";
            const demo = EMU_DEMOS.find((d) => d.id === id);
            if (!demo)
                return;
            void (async () => {
                if (state.isaIndex.length > 0) {
                    await hooks.ensureIsaForBoard(demo.board);
                }
                dom.emuHex.value = demo.hex;
                dom.emuMax.value = String(demo.maxInsns);
                demoLinuxUser = demo.linuxUser;
                await state.wasm?.jitReset();
                await invokeEmu("emu_run", {
                    hex: demo.hex,
                    linux_user: demo.linuxUser,
                    record_ttd: dom.emuTtd.checked,
                    max_insns: demo.maxInsns,
                    reset: true,
                }, true);
            })();
        });
    }
    dom.emuHex.addEventListener("input", () => {
        demoLinuxUser = null;
        if (dom.emuDemoSelect)
            dom.emuDemoSelect.value = "";
    });
    if (dom.emuJit) {
        dom.emuJit.checked = !hooks.isJitLocked() && state.jitEnabled;
        dom.emuJit.disabled = hooks.isJitLocked();
        dom.emuJit.addEventListener("change", () => {
            if (hooks.isJitLocked()) {
                if (dom.emuJit) {
                    dom.emuJit.checked = false;
                    dom.emuJit.disabled = true;
                }
                state.jitEnabled = false;
                hooks.updateRuntimeBadge();
                return;
            }
            state.jitEnabled = Boolean(dom.emuJit?.checked);
            hooks.updateRuntimeBadge();
        });
    }
    const buildBaseParams = (reset) => {
        const hex = dom.emuHex.value.trim();
        const maxInsns = Math.max(1, Math.min(100_000_000, Math.trunc(Number.parseInt(dom.emuMax.value, 10) || 1000)));
        const params = {
            record_ttd: dom.emuTtd.checked,
            max_insns: maxInsns,
            reset,
        };
        if (hex) {
            params["hex"] = hex;
            if (demoLinuxUser !== null) {
                params["linux_user"] = demoLinuxUser;
            }
        }
        if (dom.emuBp) {
            params["breakpoints"] = parseBreakpointsInput(dom.emuBp.value);
        }
        return params;
    };
    dom.emuRun.addEventListener("click", () => {
        void invokeEmu("emu_run", buildBaseParams(false), true);
    });
    dom.emuStep.addEventListener("click", () => {
        const hex = dom.emuHex.value.trim();
        if (hex && dom.emuScrub.max === "0") {
            const p = buildBaseParams(true);
            p["max_insns"] = 1;
            void invokeEmu("emu_run", p);
        }
        else {
            void invokeEmu("emu_step", { count: 1, record_ttd: dom.emuTtd.checked });
        }
    });
    dom.emuRev.addEventListener("click", () => {
        void invokeEmu("ttd_seek", { action: "reverse_step", count: 1 });
    });
    dom.emuRevCont?.addEventListener("click", () => {
        const bps = parseBreakpointsInput(dom.emuBp?.value ?? "");
        void invokeEmu("ttd_seek", { action: "reverse_continue", breakpoints: bps });
    });
    dom.emuReset.addEventListener("click", () => {
        const params = buildBaseParams(true);
        params["max_insns"] = 0;
        void state.wasm?.jitReset().then(() => invokeEmu("emu_run", params));
    });
    dom.emuScrub.addEventListener("change", () => {
        const target = Number.parseInt(dom.emuScrub.value, 10) || 0;
        void invokeEmu("ttd_seek", { action: "seek", icount: target });
    });
}
