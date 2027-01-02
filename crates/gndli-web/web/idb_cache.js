// SPDX-License-Identifier: MIT OR Apache-2.0
// IndexedDB `.gisa` cache (keyed by language_id + etag) with in-memory fallback,
// plus `/isa/index.json` and `/kernels/index.json` catalog loaders.
const DB_NAME = "gndli-isa-cache-v1";
const STORE_NAME = "gisa_blobs";
const DB_VERSION = 1;
const MAX_MEMORY_ENTRIES = 8;
function cacheKey(languageId, etag) {
    return `${languageId}::${etag}`;
}
const SAFE_FILENAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$/;
function isSafeFilename(name) {
    return SAFE_FILENAME_RE.test(name) && !name.includes("..");
}
export class IsaBlobCache {
    dbPromise = null;
    mem = new Map();
    latestEtag = new Map();
    idbDisabled = false;
    openDb() {
        if (this.idbDisabled)
            return Promise.resolve(null);
        if (typeof indexedDB === "undefined") {
            this.idbDisabled = true;
            return Promise.resolve(null);
        }
        if (this.dbPromise)
            return this.dbPromise;
        this.dbPromise = new Promise((resolve) => {
            try {
                const req = indexedDB.open(DB_NAME, DB_VERSION);
                req.addEventListener("upgradeneeded", () => {
                    const db = req.result;
                    if (!db.objectStoreNames.contains(STORE_NAME)) {
                        const store = db.createObjectStore(STORE_NAME, { keyPath: "key" });
                        store.createIndex("languageId", "languageId", { unique: false });
                    }
                });
                req.addEventListener("success", () => resolve(req.result));
                req.addEventListener("error", () => {
                    console.warn("IndexedDB unavailable for .gisa cache; using memory fallback", req.error);
                    this.idbDisabled = true;
                    resolve(null);
                });
                req.addEventListener("blocked", () => {
                    console.warn("IndexedDB upgrade blocked for .gisa cache; using memory fallback");
                    this.idbDisabled = true;
                    resolve(null);
                });
            }
            catch (err) {
                console.warn("IndexedDB open threw; using memory fallback", err);
                this.idbDisabled = true;
                resolve(null);
            }
        });
        return this.dbPromise;
    }
    putMemory(record) {
        this.mem.delete(record.key);
        this.mem.set(record.key, record);
        this.latestEtag.set(record.languageId, record.etag);
        while (this.mem.size > MAX_MEMORY_ENTRIES) {
            const oldest = this.mem.keys().next().value;
            if (oldest === undefined)
                break;
            this.mem.delete(oldest);
        }
    }
    async get(languageId, etag) {
        const key = cacheKey(languageId, etag);
        const inMem = this.mem.get(key);
        if (inMem) {
            return inMem.bytes.slice(0);
        }
        const db = await this.openDb();
        if (!db)
            return null;
        return new Promise((resolve) => {
            try {
                const tx = db.transaction(STORE_NAME, "readonly");
                const req = tx.objectStore(STORE_NAME).get(key);
                req.addEventListener("success", () => {
                    const rec = req.result;
                    if (rec && rec.bytes instanceof ArrayBuffer) {
                        this.putMemory(rec);
                        resolve(rec.bytes.slice(0));
                    }
                    else {
                        resolve(null);
                    }
                });
                req.addEventListener("error", () => {
                    console.warn("IndexedDB get failed; falling back to network", req.error);
                    resolve(null);
                });
            }
            catch (err) {
                console.warn("IndexedDB get transaction threw", err);
                resolve(null);
            }
        });
    }
    async getLatest(languageId) {
        const memEtag = this.latestEtag.get(languageId);
        if (memEtag !== undefined) {
            const hit = this.mem.get(cacheKey(languageId, memEtag));
            if (hit)
                return { etag: hit.etag, bytes: hit.bytes.slice(0) };
        }
        const db = await this.openDb();
        if (!db)
            return null;
        return new Promise((resolve) => {
            try {
                const tx = db.transaction(STORE_NAME, "readonly");
                const idx = tx.objectStore(STORE_NAME).index("languageId");
                const req = idx.getAll(IDBKeyRange.only(languageId));
                req.addEventListener("success", () => {
                    const rows = req.result ?? [];
                    let best = null;
                    for (const row of rows) {
                        if (!best || row.storedAt > best.storedAt)
                            best = row;
                    }
                    if (best && best.bytes instanceof ArrayBuffer) {
                        this.putMemory(best);
                        resolve({ etag: best.etag, bytes: best.bytes.slice(0) });
                    }
                    else {
                        resolve(null);
                    }
                });
                req.addEventListener("error", () => {
                    console.warn("IndexedDB getLatest failed", req.error);
                    resolve(null);
                });
            }
            catch (err) {
                console.warn("IndexedDB getLatest transaction threw", err);
                resolve(null);
            }
        });
    }
    async put(languageId, etag, bytes) {
        const copy = bytes.slice(0);
        const record = {
            key: cacheKey(languageId, etag),
            languageId,
            etag,
            bytes: copy,
            storedAt: Date.now(),
        };
        this.putMemory(record);
        const db = await this.openDb();
        if (!db)
            return;
        await new Promise((resolve) => {
            try {
                const tx = db.transaction(STORE_NAME, "readwrite");
                const store = tx.objectStore(STORE_NAME);
                store.put(record);
                tx.addEventListener("complete", () => resolve());
                tx.addEventListener("error", () => {
                    console.warn("IndexedDB put failed (quota or private mode)", tx.error);
                    resolve();
                });
            }
            catch (err) {
                console.warn("IndexedDB put transaction threw", err);
                resolve();
            }
        });
    }
}
function unwrapIndexArray(raw) {
    if (Array.isArray(raw))
        return raw;
    if (raw !== null && typeof raw === "object") {
        const rec = raw;
        if (Array.isArray(rec.items))
            return rec.items;
        if (Array.isArray(rec.isas))
            return rec.isas;
        if (Array.isArray(rec.kernels))
            return rec.kernels;
    }
    return [];
}
export async function fetchIsaIndex(url = "./isa/index.json") {
    try {
        const res = await fetch(url, { cache: "no-cache" });
        if (!res.ok)
            return [];
        const raw = await res.json();
        return unwrapIndexArray(raw).filter((item) => typeof item.language_id === "string"
            && item.language_id.length > 0
            && typeof item.filename === "string"
            && isSafeFilename(item.filename));
    }
    catch (err) {
        console.warn("Optional /isa/index.json unavailable", err);
        return [];
    }
}
export async function fetchKernelIndex(url = "./kernels/index.json") {
    try {
        const res = await fetch(url, { cache: "no-cache" });
        if (!res.ok)
            return [];
        const raw = await res.json();
        return unwrapIndexArray(raw).filter((item) => typeof item.filename === "string" && isSafeFilename(item.filename));
    }
    catch (err) {
        console.warn("Optional /kernels/index.json unavailable", err);
        return [];
    }
}
function normalizeArch(arch) {
    const s = (arch ?? "").trim().toLowerCase().replace(/[^a-z0-9]/g, "");
    if (s === "amd64" || s === "x8664" || s === "x64")
        return "x8664";
    if (s === "arm64" || s === "aarch64")
        return "aarch64";
    if (s === "rv64" || s === "riscv64")
        return "riscv64";
    if (s === "rv32" || s === "riscv32")
        return "riscv32";
    if (s === "arm32" || s === "arm" || s === "armel" || s === "armhf" || s === "thumb")
        return "arm";
    if (s === "x86" || s === "i386" || s === "i686" || s === "x8632")
        return "x86";
    return s;
}
export function matchIsaForProbe(index, probe) {
    if (index.length === 0)
        return null;
    const wantedId = (probe.language_id ?? probe.recommended_language_id ?? "").trim();
    if (wantedId) {
        const exact = index.find((e) => e.language_id === wantedId);
        if (exact)
            return exact;
        const lower = wantedId.toLowerCase();
        const ci = index.find((e) => e.language_id.toLowerCase() === lower);
        if (ci)
            return ci;
    }
    const wantedArch = normalizeArch(probe.arch);
    if (!wantedArch)
        return null;
    const wantedEndian = (probe.endian ?? "").trim().toUpperCase().startsWith("B") ? "BE" : "LE";
    const wantedBits = typeof probe.bits === "number" ? probe.bits : 0;
    let best = null;
    let bestScore = -1;
    for (const entry of index) {
        const eArch = normalizeArch(entry.arch ?? entry.language_id.split(":")[0]);
        const matchesArch = eArch === wantedArch
            || (wantedArch === "x8664" && eArch === "x86" && (entry.bits === 64 || entry.language_id.includes(":64:")))
            || (wantedArch === "riscv64" && eArch === "riscv" && (entry.bits === 64 || entry.language_id.includes(":64:")))
            || (wantedArch === "riscv32" && eArch === "riscv" && (entry.bits === 32 || entry.language_id.includes(":32:")));
        if (!matchesArch)
            continue;
        let score = 10;
        if (wantedBits > 0 && entry.bits === wantedBits)
            score += 5;
        if (wantedBits > 0 && entry.bits && entry.bits !== wantedBits)
            continue;
        const eEndian = (entry.endian ?? entry.language_id.split(":")[1] ?? "").toUpperCase();
        if (eEndian.startsWith(wantedEndian))
            score += 3;
        if (score > bestScore) {
            bestScore = score;
            best = entry;
        }
    }
    return best;
}
export function matchIsaForBoard(index, board) {
    if (board === "cortex_m33_tz") {
        for (const langId of ["ARM:LE:32:v8-m", "ARM:LE:32:Cortex", "ARM:LE:32:v8"]) {
            const exact = index.find((e) => e.language_id.toLowerCase() === langId.toLowerCase());
            if (exact)
                return exact;
        }
        return matchIsaForProbe(index, { language_id: "ARM:LE:32:Cortex", arch: "arm", bits: 32, endian: "LE" });
    }
    const probeMap = {
        aarch64_virt: { language_id: "AARCH64:LE:64:v8A", arch: "aarch64", bits: 64, endian: "LE" },
        riscv64_virt: { language_id: "RISCV:LE:64:default", arch: "riscv64", bits: 64, endian: "LE" },
        arm_virt: { language_id: "ARM:LE:32:v8", arch: "arm", bits: 32, endian: "LE" },
        x86_64_pc: { language_id: "x86:LE:64:default", arch: "x86_64", bits: 64, endian: "LE" },
    };
    const probe = probeMap[board];
    return probe ? matchIsaForProbe(index, probe) : null;
}
export async function fetchIsaWithCache(cache, entry) {
    if (!isSafeFilename(entry.filename)) {
        throw new Error(`Unsafe ISA filename: ${entry.filename}`);
    }
    if (entry.etag) {
        const cached = await cache.get(entry.language_id, entry.etag);
        if (cached) {
            return { entry, bytes: cached, fromCache: true };
        }
    }
    const latest = await cache.getLatest(entry.language_id);
    const headers = new Headers();
    if (latest?.etag) {
        headers.set("If-None-Match", latest.etag);
    }
    const url = `./isa/${encodeURIComponent(entry.filename)}`;
    const res = await fetch(url, { headers, cache: "no-cache" });
    if (res.status === 304 && latest) {
        return { entry, bytes: latest.bytes, fromCache: true };
    }
    if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching ISA ${entry.filename}`);
    }
    const bytes = await res.arrayBuffer();
    const etag = res.headers.get("ETag") ?? entry.etag ?? `size:${bytes.byteLength}`;
    await cache.put(entry.language_id, etag, bytes);
    return { entry, bytes, fromCache: false };
}
export async function fetchKernelBlob(filename) {
    if (!isSafeFilename(filename)) {
        throw new Error(`Unsafe kernel filename: ${filename}`);
    }
    const url = `./kernels/${encodeURIComponent(filename)}`;
    const res = await fetch(url);
    if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching ${filename}`);
    }
    return res.arrayBuffer();
}
