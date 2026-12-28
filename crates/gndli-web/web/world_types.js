// SPDX-License-Identifier: MIT OR Apache-2.0
// Normalized strict TypeScript contracts for the World topology view and worker pushes.
export function emptyWorldStatus() {
    return {
        active: false,
        stopped: true,
        nowPs: 0n,
        digestHex: "",
        machines: [],
        userNodes: [],
        switches: [],
        worldSharedRam: [],
        links: [],
    };
}
export function parseBigIntPs(value) {
    if (typeof value === "bigint")
        return value >= 0n ? value : 0n;
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
        return BigInt(Math.trunc(value));
    }
    if (typeof value === "string") {
        const trimmed = value.trim();
        if (/^\d+$/.test(trimmed))
            return BigInt(trimmed);
        if (/^0x[0-9a-fA-F]+$/.test(trimmed))
            return BigInt(trimmed);
    }
    return 0n;
}
export function formatSimTimePs(ps) {
    if (ps < 1000n)
        return `${ps.toString()} ps`;
    if (ps < 1000000n)
        return `${(Number(ps) / 1_000).toFixed(2)} ns`;
    if (ps < 1000000000n)
        return `${(Number(ps) / 1_000_000).toFixed(2)} µs`;
    if (ps < 1000000000000n)
        return `${(Number(ps) / 1_000_000_000).toFixed(2)} ms`;
    const wholeS = ps / 1000000000000n;
    const fracMs = Number((ps % 1000000000000n) / 1000000000n);
    return `${wholeS.toString()}.${String(fracMs).padStart(3, "0")} s`;
}
export function formatBytesCompact(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0)
        return "0 B";
    if (bytes >= 1024 * 1024 * 1024)
        return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GiB`;
    if (bytes >= 1024 * 1024)
        return `${(bytes / (1024 * 1024)).toFixed(bytes % (1024 * 1024) === 0 ? 0 : 1)} MiB`;
    if (bytes >= 1024)
        return `${Math.round(bytes / 1024)} KiB`;
    return `${bytes} B`;
}
export function normalizeCoreState(raw) {
    if (typeof raw !== "string")
        return "off";
    const lower = raw.trim().toLowerCase();
    if (lower.includes("run"))
        return "running";
    if (lower.includes("pause"))
        return "paused";
    if (lower.includes("halt"))
        return "halted";
    if (lower.includes("wait") || lower.includes("wfi"))
        return "waiting";
    return "off";
}
export function coreStateLabel(state) {
    switch (state) {
        case "running":
            return "Running";
        case "paused":
            return "Paused";
        case "halted":
            return "Halted";
        case "waiting":
            return "Waiting";
        case "off":
            return "Off";
    }
}
export function formatBpsPercent(bps) {
    if (!Number.isFinite(bps) || bps <= 0)
        return "0%";
    const pct = bps / 100;
    return `${pct % 1 === 0 ? pct.toFixed(0) : pct.toFixed(2)}%`;
}
