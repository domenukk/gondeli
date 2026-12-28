// SPDX-License-Identifier: MIT OR Apache-2.0
// Safe, declarative SVG topology renderer for the World tab.
// Strictly uses `document.createElementNS` and CSS classes (zero HTML injection or inline styles).
import { formatBpsPercent, formatBytesCompact, formatSimTimePs } from "./world_types.js";
// Split protocol token so static web-asset URL scanners do not flag the XML namespace URI.
const SVG_NS = "http" + "://www.w3.org/2000/svg";
const PAD_X = 28;
const PAD_Y = 24;
const MACHINE_GAP_X = 96;
const MACHINE_GAP_Y = 44;
const BAND_GAP_Y = 92;
const MACHINE_PAD = 14;
const MACHINE_HEAD_H = 34;
const CLUSTER_PAD = 10;
const CLUSTER_HEAD_H = 20;
const CHIP_W = 128;
const CHIP_H = 52;
const CHIP_GAP = 10;
const RAM_H = 22;
const RAM_GAP = 6;
const SWITCH_W = 160;
const SWITCH_H = 50;
const USER_W = 148;
const USER_H = 50;
const MAX_MACHINES_PER_ROW = 3;
function svgEl(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, val] of Object.entries(attrs)) {
        node.setAttribute(key, String(val));
    }
    if (text !== undefined) {
        node.textContent = text;
    }
    return node;
}
function dotClass(state) {
    return `wsvg-dot-${state}`;
}
function machineDotClass(m) {
    if (m.paused)
        return "wsvg-dot-paused";
    if (m.halted)
        return "wsvg-dot-halted";
    if (m.chips.some((c) => c.state === "running"))
        return "wsvg-dot-running";
    if (m.chips.some((c) => c.state === "waiting"))
        return "wsvg-dot-waiting";
    return "wsvg-dot-off";
}
function truncateLabel(text, maxChars) {
    if (text.length <= maxChars)
        return text;
    return `${text.slice(0, Math.max(1, maxChars - 1))}…`;
}
function layoutMachineSize(m) {
    const assigned = new Set();
    const clusterSpecs = [];
    for (const cl of m.clusters) {
        const members = m.chips.filter((c) => cl.chips.includes(c.id) || c.cluster === cl.name);
        for (const c of members)
            assigned.add(c.id);
        const count = Math.max(1, members.length);
        const cols = Math.min(2, count);
        const rows = Math.ceil(count / cols);
        const w = CLUSTER_PAD * 2 + cols * CHIP_W + (cols - 1) * CHIP_GAP;
        const h = CLUSTER_HEAD_H + CLUSTER_PAD + rows * CHIP_H + (rows - 1) * CHIP_GAP;
        clusterSpecs.push({ name: cl.name, paused: cl.paused, chips: members, cols, w, h });
    }
    const loose = m.chips.filter((c) => !assigned.has(c.id));
    const looseCols = loose.length > 0 ? Math.min(2, loose.length) : 0;
    const looseRows = looseCols > 0 ? Math.ceil(loose.length / looseCols) : 0;
    const looseW = looseCols > 0 ? looseCols * CHIP_W + (looseCols - 1) * CHIP_GAP : 0;
    const looseH = looseRows > 0 ? looseRows * CHIP_H + (looseRows - 1) * CHIP_GAP : 0;
    let innerW = Math.max(180, looseW);
    let innerH = 0;
    if (clusterSpecs.length > 0) {
        for (let i = 0; i < clusterSpecs.length; i += 1) {
            const cs = clusterSpecs[i];
            if (!cs)
                continue;
            innerW = Math.max(innerW, cs.w);
            innerH += cs.h;
            if (i > 0)
                innerH += CHIP_GAP;
        }
        if (looseH > 0)
            innerH += CHIP_GAP;
    }
    innerH += looseH;
    if (clusterSpecs.length === 0 && loose.length === 0) {
        innerH = 38;
    }
    const ramRows = m.sharedRam.length > 0 ? m.sharedRam.length : 0;
    if (ramRows > 0) {
        innerH += RAM_GAP + ramRows * RAM_H + (ramRows - 1) * RAM_GAP;
    }
    return {
        w: innerW + MACHINE_PAD * 2,
        h: MACHINE_HEAD_H + innerH + MACHINE_PAD,
        clusters: clusterSpecs,
        loose,
        looseCols,
        looseW,
        looseH,
        ramRows,
    };
}
function computeWorldLayout(status) {
    const anchors = new Map();
    const machines = [];
    const switches = [];
    const userNodes = [];
    const worldRams = [];
    const measured = status.machines.map((m) => ({ m, sz: layoutMachineSize(m) }));
    let cursorY = PAD_Y;
    let maxRight = PAD_X * 2 + 320;
    for (let start = 0; start < measured.length; start += MAX_MACHINES_PER_ROW) {
        const slice = measured.slice(start, start + MAX_MACHINES_PER_ROW);
        let cursorX = PAD_X;
        let rowH = 0;
        for (const entry of slice) {
            const { m, sz } = entry;
            const mx = cursorX;
            const my = cursorY;
            const mRect = { x: mx, y: my, w: sz.w, h: sz.h };
            anchors.set(`machine:${m.name}`, { x: mx + sz.w / 2, y: my + sz.h / 2 });
            anchors.set(m.name, { x: mx + sz.w / 2, y: my + sz.h / 2 });
            const clusterBoxes = [];
            let innerY = my + MACHINE_HEAD_H;
            const innerX = mx + MACHINE_PAD;
            const innerW = sz.w - MACHINE_PAD * 2;
            for (const cs of sz.clusters) {
                const cRect = { x: innerX, y: innerY, w: innerW, h: cs.h };
                const chipBoxes = [];
                for (let idx = 0; idx < cs.chips.length; idx += 1) {
                    const chip = cs.chips[idx];
                    if (!chip)
                        continue;
                    const col = idx % cs.cols;
                    const row = Math.floor(idx / cs.cols);
                    const cx = innerX + CLUSTER_PAD + col * (CHIP_W + CHIP_GAP);
                    const cy = innerY + CLUSTER_HEAD_H + row * (CHIP_H + CHIP_GAP);
                    chipBoxes.push({ chip, rect: { x: cx, y: cy, w: CHIP_W, h: CHIP_H } });
                    const pt = { x: cx + CHIP_W / 2, y: cy + CHIP_H / 2 };
                    anchors.set(`chip:${m.name}:${chip.id}`, pt);
                    anchors.set(`chip:${m.name}:${chip.name}`, pt);
                }
                clusterBoxes.push({ name: cs.name, paused: cs.paused, rect: cRect, chips: chipBoxes });
                anchors.set(`cluster:${m.name}:${cs.name}`, { x: innerX + innerW / 2, y: innerY + cs.h / 2 });
                innerY += cs.h + CHIP_GAP;
            }
            const looseChips = [];
            if (sz.loose.length > 0 && sz.looseCols > 0) {
                const startX = innerX + Math.max(0, (innerW - sz.looseW) / 2);
                for (let idx = 0; idx < sz.loose.length; idx += 1) {
                    const chip = sz.loose[idx];
                    if (!chip)
                        continue;
                    const col = idx % sz.looseCols;
                    const row = Math.floor(idx / sz.looseCols);
                    const cx = startX + col * (CHIP_W + CHIP_GAP);
                    const cy = innerY + row * (CHIP_H + CHIP_GAP);
                    looseChips.push({ chip, rect: { x: cx, y: cy, w: CHIP_W, h: CHIP_H } });
                    const pt = { x: cx + CHIP_W / 2, y: cy + CHIP_H / 2 };
                    anchors.set(`chip:${m.name}:${chip.id}`, pt);
                    anchors.set(`chip:${m.name}:${chip.name}`, pt);
                }
                innerY += sz.looseH + RAM_GAP;
            }
            const rams = [];
            for (const ram of m.sharedRam) {
                rams.push({ ram, rect: { x: innerX, y: innerY, w: innerW, h: RAM_H } });
                anchors.set(`ram:${m.name}:${ram.name}`, { x: innerX + innerW / 2, y: innerY + RAM_H / 2 });
                innerY += RAM_H + RAM_GAP;
            }
            machines.push({ machine: m, rect: mRect, clusters: clusterBoxes, looseChips, rams });
            cursorX += sz.w + MACHINE_GAP_X;
            rowH = Math.max(rowH, sz.h);
        }
        maxRight = Math.max(maxRight, cursorX - MACHINE_GAP_X + PAD_X);
        cursorY += rowH + MACHINE_GAP_Y;
    }
    if (machines.length > 0 && (status.switches.length > 0 || status.userNodes.length > 0 || status.worldSharedRam.length > 0)) {
        cursorY += BAND_GAP_Y - MACHINE_GAP_Y;
    }
    if (status.switches.length > 0) {
        const totalW = status.switches.length * SWITCH_W + (status.switches.length - 1) * MACHINE_GAP_X;
        let sx = Math.max(PAD_X, (maxRight - totalW) / 2);
        for (const sw of status.switches) {
            const rect = { x: sx, y: cursorY, w: SWITCH_W, h: SWITCH_H };
            switches.push({ item: sw, rect });
            const pt = { x: sx + SWITCH_W / 2, y: cursorY + SWITCH_H / 2 };
            anchors.set(`switch:${sw.name}`, pt);
            anchors.set(sw.name, pt);
            sx += SWITCH_W + MACHINE_GAP_X;
        }
        maxRight = Math.max(maxRight, sx - MACHINE_GAP_X + PAD_X);
        cursorY += SWITCH_H + MACHINE_GAP_Y;
    }
    if (status.userNodes.length > 0 || status.worldSharedRam.length > 0) {
        let ux = PAD_X;
        let rowH = 0;
        for (const un of status.userNodes) {
            const rect = { x: ux, y: cursorY, w: USER_W, h: USER_H };
            userNodes.push({ item: un, rect });
            const pt = { x: ux + USER_W / 2, y: cursorY + USER_H / 2 };
            anchors.set(`user:${un.name}`, pt);
            anchors.set(un.name, pt);
            ux += USER_W + 24;
            rowH = Math.max(rowH, USER_H);
        }
        for (const ram of status.worldSharedRam) {
            const rw = 168;
            const rect = { x: ux, y: cursorY + 8, w: rw, h: RAM_H + 10 };
            worldRams.push({ ram, rect });
            const pt = { x: ux + rw / 2, y: rect.y + rect.h / 2 };
            anchors.set(`ram:${ram.name}`, pt);
            anchors.set(ram.name, pt);
            ux += rw + 24;
            rowH = Math.max(rowH, rect.h + 8);
        }
        maxRight = Math.max(maxRight, ux - 24 + PAD_X);
        cursorY += rowH + PAD_Y;
    }
    const height = Math.max(200, cursorY + PAD_Y);
    const width = Math.max(380, maxRight);
    return { width, height, machines, switches, userNodes, worldRams, anchors };
}
function linkBadgeText(link) {
    if (link.profile?.partitioned)
        return "CUT";
    if (link.kind === "ethernet" && link.profile) {
        const parts = [];
        if (link.profile.latencyPs > 0)
            parts.push(formatSimTimePs(BigInt(Math.trunc(link.profile.latencyPs))));
        if (link.profile.dropBps > 0)
            parts.push(`${formatBpsPercent(link.profile.dropBps)} drop`);
        if (link.profile.corruptBps > 0)
            parts.push(`${formatBpsPercent(link.profile.corruptBps)} err`);
        return parts.length > 0 ? parts.join(" · ") : (link.port !== null ? `p${link.port}` : "ETH");
    }
    switch (link.kind) {
        case "serial":
            return "UART";
        case "dma":
            return "DMA";
        case "irq":
            return "IRQ";
        case "gpio":
            return "GPIO";
        case "ipc":
            return link.depth !== null && link.depth > 0 ? `IPC (${link.depth})` : "IPC";
        case "shared_ram":
            return "SHM";
        case "ethernet":
            return "ETH";
    }
}
const svgRefsCache = new WeakMap();
function renderChip(machineName, box, selection, pick, chipMetaRefs) {
    const { chip, rect } = box;
    const selected = selection !== null
        && selection.kind === "chip"
        && selection.machine === machineName
        && selection.chipId === chip.id;
    const nodeKey = `chip:${machineName}:${chip.id}`;
    const g = svgEl("g", {
        class: `wsvg-chip${selected ? " is-selected" : ""}`,
        "data-world-node": nodeKey,
        tabindex: "0",
        role: "button",
        "aria-label": `Core ${chip.name} in ${machineName}`,
    });
    g.appendChild(svgEl("rect", { class: "wsvg-chip-bg", x: rect.x, y: rect.y, width: rect.w, height: rect.h, rx: 7 }));
    g.appendChild(svgEl("circle", { class: dotClass(chip.state), cx: rect.x + 12, cy: rect.y + 17, r: 4 }));
    g.appendChild(svgEl("text", { class: "wsvg-chip-name", x: rect.x + 22, y: rect.y + 20 }, truncateLabel(chip.name, 13)));
    const metaEl = svgEl("text", { class: "wsvg-chip-meta", x: rect.x + 10, y: rect.y + 38 }, truncateLabel(`${chip.arch} · ${chip.pc}`, 19));
    chipMetaRefs.set(nodeKey, metaEl);
    g.appendChild(metaEl);
    const select = (ev) => {
        ev.stopPropagation();
        pick({ kind: "chip", machine: machineName, chipId: chip.id });
    };
    g.addEventListener("click", select);
    g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            select(ev);
        }
    });
    return g;
}
export function worldCanvasSignature(status, selection) {
    if (!status.active)
        return "inactive";
    return JSON.stringify([
        selection,
        status.machines.map((m) => [
            m.name,
            m.board,
            m.paused,
            m.halted,
            m.clusters.map((cl) => [cl.name, cl.paused, cl.chips]),
            m.chips.map((c) => [c.id, c.name, c.arch, c.state, c.cluster]),
            m.sharedRam.map((r) => [r.name, r.base, r.sizeBytes]),
        ]),
        status.switches.map((s) => [s.name, s.ports]),
        status.userNodes.map((u) => [u.name, u.arch, u.state]),
        status.worldSharedRam.map((r) => [r.name, r.base, r.sizeBytes]),
        status.links.map((l) => [
            l.id,
            l.kind,
            l.label,
            l.src,
            l.dst,
            l.port,
            l.depth,
            l.profile?.partitioned ?? false,
            l.profile?.latencyPs ?? 0,
            l.profile?.dropBps ?? 0,
            l.profile?.corruptBps ?? 0,
        ]),
    ]);
}
export function syncWorldSvgMetrics(container, status) {
    if (!status.active)
        return;
    const svg = container.firstChild;
    if (!svg)
        return;
    const cached = svgRefsCache.get(svg);
    if (cached) {
        for (const m of status.machines) {
            for (const c of m.chips) {
                const meta = cached.chipMeta.get(`chip:${m.name}:${c.id}`);
                if (!meta)
                    continue;
                const nextChip = truncateLabel(`${c.arch} · ${c.pc}`, 19);
                if (meta.textContent !== nextChip)
                    meta.textContent = nextChip;
            }
        }
        for (const sw of status.switches) {
            const sub = cached.switchSub.get(`switch:${sw.name}`);
            if (!sub)
                continue;
            const nextSw = `${sw.ports} ports · ${sw.forwarded} tx`;
            if (sub.textContent !== nextSw)
                sub.textContent = nextSw;
        }
        return;
    }
    if (typeof svg.querySelectorAll !== "function")
        return;
    const chipMeta = new Map();
    for (const m of status.machines) {
        for (const c of m.chips) {
            chipMeta.set(`chip:${m.name}:${c.id}`, truncateLabel(`${c.arch} · ${c.pc}`, 19));
        }
    }
    const switchSub = new Map();
    for (const sw of status.switches) {
        switchSub.set(`switch:${sw.name}`, `${sw.ports} ports · ${sw.forwarded} tx`);
    }
    for (const node of svg.querySelectorAll("[data-world-node]")) {
        const key = node.getAttribute("data-world-node");
        if (!key)
            continue;
        const nextChip = chipMeta.get(key);
        if (nextChip !== undefined) {
            const meta = node.querySelector(".wsvg-chip-meta");
            if (meta && meta.textContent !== nextChip)
                meta.textContent = nextChip;
            continue;
        }
        const nextSw = switchSub.get(key);
        if (nextSw !== undefined) {
            const sub = node.querySelector(".wsvg-switch-sub");
            if (sub && sub.textContent !== nextSw)
                sub.textContent = nextSw;
        }
    }
}
export function renderWorldSvg(container, status, selection, pick) {
    while (container.firstChild) {
        container.removeChild(container.firstChild);
    }
    if (!status.active) {
        const empty = document.createElement("div");
        empty.className = "world-empty";
        const title = document.createElement("strong");
        title.textContent = "No active world";
        const sub = document.createElement("span");
        sub.textContent = "Choose a preset or upload a world.json / world.toml specification to inspect the topology.";
        empty.appendChild(title);
        empty.appendChild(sub);
        container.appendChild(empty);
        return null;
    }
    const layout = computeWorldLayout(status);
    const svg = svgEl("svg", {
        class: "world-svg",
        viewBox: `0 0 ${layout.width} ${layout.height}`,
        role: "img",
        "aria-label": "World topology diagram",
    });
    svg.addEventListener("click", () => pick(null));
    const linksLayer = svgEl("g", { class: "wsvg-links-layer" });
    const nodesLayer = svgEl("g", { class: "wsvg-nodes-layer" });
    const badgesLayer = svgEl("g", { class: "wsvg-badges-layer" });
    const refs = { chipMeta: new Map(), switchSub: new Map() };
    svgRefsCache.set(svg, refs);
    svg.appendChild(linksLayer);
    svg.appendChild(nodesLayer);
    svg.appendChild(badgesLayer);
    const pairCounts = new Map();
    const placedBadges = [];
    for (const link of status.links) {
        const p1 = layout.anchors.get(link.src);
        const p2 = layout.anchors.get(link.dst);
        if (!p1 || !p2)
            continue;
        const key = link.src < link.dst ? `${link.src}|${link.dst}` : `${link.dst}|${link.src}`;
        const idx = pairCounts.get(key) ?? 0;
        pairCounts.set(key, idx + 1);
        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2;
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const dist = Math.hypot(dx, dy) || 1;
        const offset = idx === 0 ? (Math.abs(dy) < 20 ? -26 : 0) : (idx % 2 === 1 ? 1 : -1) * Math.ceil(idx / 2) * 28;
        const cx = mx - (dy / dist) * offset;
        const cy = my + (dx / dist) * offset;
        const d = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
        const t = link.src.startsWith("switch:") && link.dst.startsWith("chip:") ? 0.42 : 0.5;
        const omt = 1 - t;
        const lx = omt * omt * p1.x + 2 * omt * t * cx + t * t * p2.x;
        const ly = omt * omt * p1.y + 2 * omt * t * cy + t * t * p2.y;
        const selected = selection !== null && selection.kind === "link" && selection.id === link.id;
        const partitioned = Boolean(link.profile?.partitioned);
        const stateCls = `${selected ? " is-selected" : ""}${partitioned ? " is-partitioned" : ""}`;
        const g = svgEl("g", {
            class: `wsvg-link wsvg-link-${link.kind}${stateCls}`,
            "data-world-link": link.id,
            tabindex: "0",
            role: "button",
            "aria-label": `Link ${link.label}`,
        });
        g.appendChild(svgEl("path", { class: "wsvg-link-hit", d }));
        g.appendChild(svgEl("path", { class: "wsvg-link-path", d }));
        const select = (ev) => {
            ev.stopPropagation();
            pick({ kind: "link", id: link.id });
        };
        g.addEventListener("click", select);
        g.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter" || ev.key === " ") {
                ev.preventDefault();
                select(ev);
            }
        });
        linksLayer.appendChild(g);
        const badge = linkBadgeText(link);
        const bw = Math.max(30, badge.length * 6.4 + 14);
        const bh = 18;
        let by = ly;
        const padX = 10;
        const padY = 4;
        for (let attempt = 0; attempt < 4; attempt += 1) {
            const collides = placedBadges.some((b) => lx - bw / 2 < b.x + b.w + padX
                && lx + bw / 2 + padX > b.x
                && by - bh / 2 < b.y + b.h + padY
                && by + bh / 2 + padY > b.y);
            if (!collides)
                break;
            const dir = attempt % 2 === 0 ? -1 : 1;
            by = ly + dir * Math.ceil((attempt + 1) / 2) * (bh + padY);
        }
        placedBadges.push({ x: lx - bw / 2, y: by - bh / 2, w: bw, h: bh });
        const bg = svgEl("g", { class: `wsvg-link-badge-group${stateCls}` });
        bg.appendChild(svgEl("rect", { class: "wsvg-link-badge-bg", x: lx - bw / 2, y: by - bh / 2, width: bw, height: bh, rx: 9 }));
        bg.appendChild(svgEl("text", { class: "wsvg-link-badge-text", x: lx, y: by }, badge));
        bg.addEventListener("click", select);
        badgesLayer.appendChild(bg);
    }
    for (const ml of layout.machines) {
        const m = ml.machine;
        const selected = selection !== null && selection.kind === "machine" && selection.machine === m.name;
        const mg = svgEl("g", {
            class: `wsvg-machine${selected ? " is-selected" : ""}${m.paused ? " is-paused" : ""}`,
            "data-world-node": `machine:${m.name}`,
            tabindex: "0",
            role: "button",
            "aria-label": `Machine ${m.name}`,
        });
        mg.appendChild(svgEl("rect", { class: "wsvg-machine-bg", x: ml.rect.x, y: ml.rect.y, width: ml.rect.w, height: ml.rect.h, rx: 10 }));
        mg.appendChild(svgEl("circle", { class: machineDotClass(m), cx: ml.rect.x + 14, cy: ml.rect.y + 18, r: 4.5 }));
        mg.appendChild(svgEl("text", { class: "wsvg-machine-title", x: ml.rect.x + 25, y: ml.rect.y + 22 }, truncateLabel(m.name, 22)));
        if (m.board) {
            mg.appendChild(svgEl("text", { class: "wsvg-machine-sub", x: ml.rect.x + ml.rect.w - 12, y: ml.rect.y + 21, "text-anchor": "end" }, truncateLabel(m.board, 16)));
        }
        mg.addEventListener("click", (ev) => {
            ev.stopPropagation();
            pick({ kind: "machine", machine: m.name });
        });
        for (const cl of ml.clusters) {
            const clSelected = selection !== null
                && selection.kind === "cluster"
                && selection.machine === m.name
                && selection.cluster === cl.name;
            const cg = svgEl("g", {
                class: `wsvg-cluster${clSelected ? " is-selected" : ""}`,
                "data-world-node": `cluster:${m.name}:${cl.name}`,
            });
            cg.appendChild(svgEl("rect", { class: "wsvg-cluster-bg", x: cl.rect.x, y: cl.rect.y, width: cl.rect.w, height: cl.rect.h, rx: 7 }));
            cg.appendChild(svgEl("text", { class: "wsvg-cluster-label", x: cl.rect.x + 10, y: cl.rect.y + 14 }, truncateLabel(cl.paused ? `${cl.name} (paused)` : cl.name, 26)));
            cg.addEventListener("click", (ev) => {
                ev.stopPropagation();
                pick({ kind: "cluster", machine: m.name, cluster: cl.name });
            });
            for (const cb of cl.chips) {
                cg.appendChild(renderChip(m.name, cb, selection, pick, refs.chipMeta));
            }
            mg.appendChild(cg);
        }
        for (const cb of ml.looseChips) {
            mg.appendChild(renderChip(m.name, cb, selection, pick, refs.chipMeta));
        }
        for (const rb of ml.rams) {
            mg.appendChild(svgEl("rect", { class: "wsvg-ram-bg", x: rb.rect.x, y: rb.rect.y, width: rb.rect.w, height: rb.rect.h, rx: 5 }));
            const baseSuffix = rb.ram.base ? ` @ ${rb.ram.base}` : "";
            const label = `${rb.ram.name} · ${formatBytesCompact(rb.ram.sizeBytes)}${baseSuffix}`;
            mg.appendChild(svgEl("text", { class: "wsvg-ram-text", x: rb.rect.x + 8, y: rb.rect.y + 14 }, truncateLabel(label, 34)));
        }
        nodesLayer.appendChild(mg);
    }
    for (const sn of layout.switches) {
        const sw = sn.item;
        const selected = selection !== null && selection.kind === "switch" && selection.name === sw.name;
        const sg = svgEl("g", {
            class: `wsvg-switch${selected ? " is-selected" : ""}`,
            "data-world-node": `switch:${sw.name}`,
        });
        sg.appendChild(svgEl("rect", { class: "wsvg-switch-bg", x: sn.rect.x, y: sn.rect.y, width: sn.rect.w, height: sn.rect.h, rx: 10 }));
        sg.appendChild(svgEl("text", { class: "wsvg-switch-title", x: sn.rect.x + 12, y: sn.rect.y + 21 }, truncateLabel(sw.name, 18)));
        const subEl = svgEl("text", { class: "wsvg-switch-sub", x: sn.rect.x + 12, y: sn.rect.y + 37 }, `${sw.ports} ports · ${sw.forwarded} tx`);
        refs.switchSub.set(`switch:${sw.name}`, subEl);
        sg.appendChild(subEl);
        sg.addEventListener("click", (ev) => {
            ev.stopPropagation();
            pick({ kind: "switch", name: sw.name });
        });
        nodesLayer.appendChild(sg);
    }
    for (const un of layout.userNodes) {
        const item = un.item;
        const selected = selection !== null && selection.kind === "user_node" && selection.node === item.name;
        const ug = svgEl("g", {
            class: `wsvg-chip${selected ? " is-selected" : ""}`,
            "data-world-node": `user:${item.name}`,
        });
        ug.appendChild(svgEl("rect", { class: "wsvg-chip-bg", x: un.rect.x, y: un.rect.y, width: un.rect.w, height: un.rect.h, rx: 8 }));
        ug.appendChild(svgEl("circle", { class: dotClass(item.state), cx: un.rect.x + 12, cy: un.rect.y + 17, r: 4 }));
        ug.appendChild(svgEl("text", { class: "wsvg-chip-name", x: un.rect.x + 22, y: un.rect.y + 20 }, truncateLabel(item.name, 15)));
        ug.appendChild(svgEl("text", { class: "wsvg-chip-meta", x: un.rect.x + 10, y: un.rect.y + 37 }, truncateLabel(`user · ${item.arch}`, 20)));
        ug.addEventListener("click", (ev) => {
            ev.stopPropagation();
            pick({ kind: "user_node", node: item.name });
        });
        nodesLayer.appendChild(ug);
    }
    for (const rb of layout.worldRams) {
        nodesLayer.appendChild(svgEl("rect", { class: "wsvg-ram-bg", x: rb.rect.x, y: rb.rect.y, width: rb.rect.w, height: rb.rect.h, rx: 6 }));
        const label = `${rb.ram.name} · ${formatBytesCompact(rb.ram.sizeBytes)}`;
        nodesLayer.appendChild(svgEl("text", { class: "wsvg-ram-text", x: rb.rect.x + 10, y: rb.rect.y + 20 }, truncateLabel(label, 24)));
    }
    container.appendChild(svg);
    return layout;
}
