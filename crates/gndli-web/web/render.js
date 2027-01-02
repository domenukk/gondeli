// SPDX-License-Identifier: MIT OR Apache-2.0
// Pure DOM rendering helpers for sidebar, disassembly, decompiled source, query, and emulator.
import { HEX_ADDR_RE, clearNode, el, normAddr } from "./dom.js";
export function renderSidebar(state, dom, cb) {
    clearNode(dom.sideList);
    const needle = state.filter.trim().toLowerCase();
    if (state.sideTab === "functions") {
        const items = state.functions.filter((f) => !needle || f.name.toLowerCase().includes(needle) || f.addr.toLowerCase().includes(needle));
        if (items.length === 0) {
            dom.sideList.appendChild(el("div", "empty-state", state.info?.loaded ? "No matches." : "No binary loaded."));
            return;
        }
        const frag = document.createDocumentFragment();
        for (const fn of items) {
            const row = el("div", "side-item");
            if (state.currentTarget && normAddr(state.currentTarget.addr) === normAddr(fn.addr)) {
                row.classList.add("selected");
            }
            const top = el("div", "side-row-top");
            top.appendChild(el("span", "side-name mono", fn.name));
            top.appendChild(el("span", "muted mono tabular", fn.addr));
            row.appendChild(top);
            const tags = [];
            if (fn.size)
                tags.push(`${fn.size} B`);
            if (fn.is_thunk)
                tags.push("thunk");
            if (fn.is_noreturn)
                tags.push("noreturn");
            if (tags.length > 0)
                row.appendChild(el("div", "side-sub mono tabular", tags.join(" · ")));
            row.addEventListener("click", () => cb.selectTarget(fn.name, fn.addr));
            frag.appendChild(row);
        }
        dom.sideList.appendChild(frag);
        return;
    }
    if (state.sideTab === "symbols") {
        const items = state.symbols.filter((s) => !needle || s.name.toLowerCase().includes(needle) || s.addr.toLowerCase().includes(needle));
        if (items.length === 0) {
            dom.sideList.appendChild(el("div", "empty-state", "No symbols."));
            return;
        }
        const frag = document.createDocumentFragment();
        for (const sym of items) {
            const row = el("div", "side-item");
            const top = el("div", "side-row-top");
            top.appendChild(el("span", "side-name mono", sym.name));
            top.appendChild(el("span", "muted mono tabular", sym.addr));
            row.appendChild(top);
            row.appendChild(el("div", "side-sub mono tabular", `${sym.kind}${sym.size ? ` · ${sym.size} B` : ""}`));
            row.addEventListener("click", () => cb.selectTarget(sym.name, sym.addr));
            frag.appendChild(row);
        }
        dom.sideList.appendChild(frag);
        return;
    }
    if (state.sideTab === "segments") {
        const items = state.segments.filter((g) => !needle || g.name.toLowerCase().includes(needle) || g.start.toLowerCase().includes(needle));
        if (items.length === 0) {
            dom.sideList.appendChild(el("div", "empty-state", "No segments."));
            return;
        }
        const frag = document.createDocumentFragment();
        for (const seg of items) {
            const row = el("div", "side-item");
            const top = el("div", "side-row-top");
            top.appendChild(el("span", "side-name mono", seg.name || "(unnamed)"));
            top.appendChild(el("span", "pill muted mono", seg.perms));
            row.appendChild(top);
            row.appendChild(el("div", "side-sub mono tabular", `${seg.start} .. ${seg.end} (${seg.size} B)`));
            row.addEventListener("click", () => cb.selectTarget(seg.name || seg.start, seg.start));
            frag.appendChild(row);
        }
        dom.sideList.appendChild(frag);
        return;
    }
    const items = state.findings.filter((f) => !needle
        || f.rule_id.toLowerCase().includes(needle)
        || f.title.toLowerCase().includes(needle)
        || f.site_addr.toLowerCase().includes(needle));
    if (items.length === 0) {
        dom.sideList.appendChild(el("div", "empty-state", "No findings. Run CWE Scan to inspect."));
        return;
    }
    const frag = document.createDocumentFragment();
    for (const fd of items) {
        const row = el("div", "side-item");
        const top = el("div", "side-row-top");
        top.appendChild(el("span", "side-name mono", fd.rule_id));
        top.appendChild(el("span", `sev sev-${fd.severity}`, `${fd.severity} · ${fd.fidelity}`));
        row.appendChild(top);
        row.appendChild(el("div", "side-sub", fd.title));
        row.appendChild(el("div", "side-sub mono tabular", `${fd.func_addr} · ${fd.site_addr}`));
        row.addEventListener("click", () => {
            const owner = state.functions.find((fn) => normAddr(fn.addr) === normAddr(fd.func_addr));
            cb.selectTarget(owner ? owner.name : fd.func_addr, fd.func_addr, fd.site_addr);
        });
        frag.appendChild(row);
    }
    dom.sideList.appendChild(frag);
}
export function rebuildSourceMap(state, spans) {
    state.lineToAddrs.clear();
    state.addrToLines.clear();
    if (!Array.isArray(spans))
        return;
    for (const sp of spans) {
        const line = Number(sp.line);
        const addr = normAddr(sp.addr);
        if (!line || !addr)
            continue;
        let addrSet = state.lineToAddrs.get(line);
        if (!addrSet) {
            addrSet = new Set();
            state.lineToAddrs.set(line, addrSet);
        }
        addrSet.add(addr);
        let lineSet = state.addrToLines.get(addr);
        if (!lineSet) {
            lineSet = new Set();
            state.addrToLines.set(addr, lineSet);
        }
        lineSet.add(line);
    }
}
export function applyHighlights(state, dom, scrollTarget) {
    const activeAddr = state.activeAddr ? normAddr(state.activeAddr) : null;
    const syncedAddrs = state.activeLine ? (state.lineToAddrs.get(state.activeLine) ?? new Set()) : new Set();
    const syncedLines = activeAddr ? (state.addrToLines.get(activeAddr) ?? new Set()) : new Set();
    let firstDisasm = null;
    for (const row of dom.disasmBody.querySelectorAll(".disasm-row")) {
        const a = row.dataset.addr ?? "";
        const isAct = activeAddr !== null && a === activeAddr;
        const isSync = !isAct && syncedAddrs.has(a);
        row.classList.toggle("active-addr", isAct);
        row.classList.toggle("synced-addr", isSync);
        if ((isAct || isSync) && !firstDisasm)
            firstDisasm = row;
    }
    let firstLine = null;
    for (const row of dom.sourceBody.querySelectorAll(".src-line")) {
        const ln = Number(row.dataset.line ?? "0");
        const isAct = state.activeLine !== null && ln === state.activeLine;
        const isSync = !isAct && syncedLines.has(ln);
        row.classList.toggle("active-line", isAct);
        row.classList.toggle("synced-line", isSync);
        if ((isAct || isSync) && !firstLine)
            firstLine = row;
    }
    if (scrollTarget === "disasm" && firstDisasm) {
        firstDisasm.scrollIntoView({ block: "center" });
    }
    else if (scrollTarget === "source" && firstLine) {
        firstLine.scrollIntoView({ block: "center" });
    }
    const hasAddr = Boolean(state.activeAddr);
    dom.btnRename.disabled = !hasAddr;
    dom.btnComment.disabled = !hasAddr;
}
export function renderDisasm(state, dom, cb) {
    clearNode(dom.disasmBody);
    const data = state.disasmData;
    if (!data || !data.instructions || data.instructions.length === 0) {
        dom.disasmBody.appendChild(el("div", "empty-state", "No disassembly available."));
        return;
    }
    const frag = document.createDocumentFragment();
    for (const ins of data.instructions) {
        const row = el("div", "disasm-row");
        row.dataset.addr = normAddr(ins.addr);
        row.appendChild(el("span", "col-addr tabular", ins.addr));
        row.appendChild(el("span", "col-bytes tabular", ins.bytes_hex));
        row.appendChild(el("span", "col-mnem", ins.mnemonic));
        const opsSpan = el("span", "col-ops", ins.operands);
        if (ins.comment) {
            opsSpan.appendChild(el("span", "inline-comment", `; ${ins.comment}`));
        }
        row.appendChild(opsSpan);
        row.addEventListener("click", () => cb.selectAddress(ins.addr, true));
        frag.appendChild(row);
    }
    dom.disasmBody.appendChild(frag);
    applyHighlights(state, dom, "disasm");
}
export function renderSource(state, dom, cb) {
    clearNode(dom.sourceBody);
    clearNode(dom.metricsBar);
    const data = state.sourceData;
    if (!data) {
        dom.sourceBody.appendChild(el("div", "empty-state", "No decompiled output."));
        dom.metricsBar.classList.add("hidden");
        return;
    }
    rebuildSourceMap(state, data.source_map);
    const m = data.metrics ?? {};
    const parts = [
        data.format.toUpperCase(),
        `${m.loc ?? 0} loc`,
        `${m.goto_count ?? 0} goto`,
        `cc ${m.cyclomatic_complexity ?? 0}`,
        `${m.cast_count ?? 0} cast`,
        `${(data.source_map ?? []).length} spans`,
    ];
    for (const part of parts) {
        dom.metricsBar.appendChild(el("span", "tabular", part));
    }
    dom.metricsBar.classList.remove("hidden");
    const lines = String(data.code ?? "").split("\n");
    const frag = document.createDocumentFragment();
    for (let i = 0; i < lines.length; i += 1) {
        const lineNo = i + 1;
        const row = el("div", "src-line");
        row.dataset.line = String(lineNo);
        if (state.lineToAddrs.has(lineNo)) {
            row.classList.add("mapped");
        }
        row.appendChild(el("span", "src-gutter tabular", lineNo));
        row.appendChild(el("span", "src-text", lines[i] ?? ""));
        row.addEventListener("click", () => cb.selectSourceLine(lineNo));
        frag.appendChild(row);
    }
    dom.sourceBody.appendChild(frag);
    applyHighlights(state, dom, null);
}
export function renderQueryResults(state, dom, data, cb) {
    clearNode(dom.queryResults);
    if (!data || !Array.isArray(data.columns) || data.columns.length === 0) {
        dom.queryResults.appendChild(el("div", "empty-state", "No columns returned."));
        return;
    }
    const table = el("table", "res-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    for (const col of data.columns) {
        hr.appendChild(el("th", "", col));
    }
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = document.createElement("tbody");
    for (const row of data.rows) {
        const tr = document.createElement("tr");
        for (const cell of row) {
            const td = document.createElement("td");
            const text = cell === null || cell === undefined ? "" : String(cell);
            if (HEX_ADDR_RE.test(text)) {
                const link = el("span", "addr-link tabular", text);
                link.addEventListener("click", () => {
                    const owner = state.functions.find((fn) => normAddr(fn.addr) === normAddr(text));
                    cb.selectTarget(owner ? owner.name : text, text);
                });
                td.appendChild(link);
            }
            else {
                td.textContent = text;
            }
            tr.appendChild(td);
        }
        tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    dom.queryResults.appendChild(table);
}
export function renderEmuState(dom, data) {
    const minI = Number(data.min_icount ?? 0);
    const maxI = Number(data.max_icount ?? data.icount ?? 0);
    const curI = Number(data.icount ?? 0);
    dom.emuScrub.min = String(minI);
    dom.emuScrub.max = String(maxI);
    dom.emuScrub.value = String(curI);
    dom.emuScrub.disabled = !data.ttd_active || maxI <= minI;
    dom.emuRev.disabled = !data.ttd_active || curI <= minI;
    if (dom.emuRevCont)
        dom.emuRevCont.disabled = !data.ttd_active || curI <= minI;
    dom.emuStatus.textContent = `${data.exit ?? "ok"} · pc ${data.pc ?? "—"} · ${curI}/${maxI}`;
    if (dom.emuJitStats) {
        const j = data.jit;
        if (j && j.active) {
            dom.emuJitStats.textContent = `${j.mips.toFixed(2)} MIPS · ${j.compiledBlocks} blocks · ${j.insns} insns · ${j.exit}`;
        }
        else if (j) {
            const tier0Mips = j.elapsedMs > 0 ? j.insns / (j.elapsedMs * 1000) : 0;
            dom.emuJitStats.textContent = `${tier0Mips.toFixed(2)} MIPS · tier-0 · ${j.insns} insns · ${j.exit}`;
        }
    }
    clearNode(dom.emuRegs);
    const entries = Object.entries(data.regs ?? {});
    if (entries.length === 0) {
        dom.emuRegs.appendChild(el("div", "empty-state", "No registers."));
    }
    else {
        const frag = document.createDocumentFragment();
        for (const [name, val] of entries) {
            const row = el("div", "emu-reg-row");
            row.appendChild(el("span", "muted", name));
            row.appendChild(el("span", "tabular", String(val)));
            frag.appendChild(row);
        }
        dom.emuRegs.appendChild(frag);
    }
    const out = data.stdout ?? "";
    const err = data.stderr ? `\n[stderr]\n${data.stderr}` : "";
    dom.emuStdout.textContent = `${out}${err}`;
}
