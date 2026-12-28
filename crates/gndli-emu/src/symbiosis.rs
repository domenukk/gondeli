//! Dynamic-to-static symbiosis: trace collection and atomic commit into `gndli-core::ProgramDb`.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Annotation, Confidence, IndirectEdge, Perms, ProgramDb,
    ProgramError, Provenance, ProvenanceKind, RevisionId, Segment,
};
use serde::{Deserialize, Serialize};

use crate::mem::{PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, SoftMmu};

/// Records executed code ranges, resolved indirect edges, and SMC-modified code pages/bytes
/// during emulation, then commits them transactionally into [`ProgramDb`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceCollector {
    /// Executed instruction spans stored as `(space, start) -> max_end`, coalesced on query.
    insn_spans: BTreeMap<(AddressSpaceId, u64), u64>,
    /// Resolved dynamic indirect branch/call edges `(from, to)`.
    indirect_edges: BTreeSet<(Address, Address)>,
    /// Page frame numbers touched by non-idempotent self-modifying code.
    smc_pages: BTreeSet<(AddressSpaceId, u64)>,
    /// Captured post-SMC raw bytes keyed by `(space, byte_offset)` (last-writer-wins).
    smc_bytes: BTreeMap<(AddressSpaceId, u64), u8>,
    /// Source note attached to emitted `ProvenanceKind::DynamicTrace` facts.
    source_note: String,
    /// Total dynamic instructions observed.
    total_insns: u64,
}

impl TraceCollector {
    /// Create an empty trace collector with the default provenance note `"gndli-emu"`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_source_note("gndli-emu")
    }

    /// Create an empty trace collector with a custom provenance note.
    #[must_use]
    pub fn with_source_note(note: impl Into<String>) -> Self {
        Self {
            insn_spans: BTreeMap::new(),
            indirect_edges: BTreeSet::new(),
            smc_pages: BTreeSet::new(),
            smc_bytes: BTreeMap::new(),
            source_note: note.into(),
            total_insns: 0,
        }
    }

    /// Record execution of a single instruction covering `[addr, addr + len)`.
    pub fn record_insn(&mut self, addr: Address, len: u8) {
        self.total_insns = self.total_insns.saturating_add(1);
        let end = addr.offset.saturating_add(u64::from(len.max(1)));
        let entry = self
            .insn_spans
            .entry((addr.space, addr.offset))
            .or_insert(end);
        if end > *entry {
            *entry = end;
        }
    }

    /// Record a dynamically resolved indirect branch or call edge `from -> to`.
    pub fn record_indirect_edge(&mut self, from: Address, to: Address) {
        self.indirect_edges.insert((from, to));
    }

    /// Record an SMC-modified address range (without byte payload).
    pub fn record_smc_range(&mut self, range: AddrRange) {
        if range.is_empty() {
            return;
        }
        let first_pfn = range.start >> PAGE_SHIFT;
        let last_pfn = (range.end - 1) >> PAGE_SHIFT;
        for pfn in first_pfn..=last_pfn {
            self.smc_pages.insert((range.space, pfn));
        }
    }

    /// Record an explicit SMC byte patch starting at `addr`.
    pub fn record_smc_bytes(&mut self, addr: Address, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let range = AddrRange {
            space: addr.space,
            start: addr.offset,
            end: addr.offset.saturating_add(bytes.len() as u64),
        };
        self.record_smc_range(range);
        for (i, &b) in bytes.iter().enumerate() {
            if let Some(off) = addr.offset.checked_add(i as u64) {
                self.smc_bytes.insert((addr.space, off), b);
            }
        }
    }

    /// Snapshot the live bytes for every SMC range in `ranges` directly from `mmu`.
    pub fn capture_smc_from_mmu(&mut self, mmu: &SoftMmu, ranges: &[AddrRange]) {
        for &range in ranges {
            self.record_smc_range(range);
            let Ok(len) = usize::try_from(range.len()) else {
                continue;
            };
            let mut buf = vec![0u8; len];
            let mut ok = true;
            let mut cursor = range.start;
            let mut dst = 0usize;
            while dst < len {
                let pfn = cursor >> PAGE_SHIFT;
                let off = (cursor & PAGE_MASK) as usize;
                let take = (len - dst).min(PAGE_SIZE - off);
                if let Some(page) = mmu.page_data_slice(range.space, pfn) {
                    buf[dst..dst + take].copy_from_slice(&page[off..off + take]);
                } else {
                    ok = false;
                    break;
                }
                cursor += take as u64;
                dst += take;
            }
            if ok {
                for (i, &b) in buf.iter().enumerate() {
                    if let Some(off) = range.start.checked_add(i as u64) {
                        self.smc_bytes.insert((range.space, off), b);
                    }
                }
            }
        }
    }

    /// Return the coalesced, sorted list of contiguous executed code ranges.
    #[must_use]
    pub fn executed_block_ranges(&self) -> Vec<AddrRange> {
        let mut merged: Vec<AddrRange> = Vec::new();
        for (&(space, start), &end) in &self.insn_spans {
            if let Some(last) = merged.last_mut()
                && last.space == space
                && start <= last.end
            {
                if end > last.end {
                    last.end = end;
                }
            } else {
                merged.push(AddrRange { space, start, end });
            }
        }
        merged
    }

    /// Return all recorded indirect edges `(from, to)` in deterministic order.
    #[must_use]
    pub const fn indirect_edges(&self) -> &BTreeSet<(Address, Address)> {
        &self.indirect_edges
    }

    /// Return all SMC-modified `(space, pfn)` pairs in deterministic order.
    #[must_use]
    pub const fn smc_pages(&self) -> &BTreeSet<(AddressSpaceId, u64)> {
        &self.smc_pages
    }

    /// Return the total number of executed instructions recorded.
    #[must_use]
    pub const fn total_insns(&self) -> u64 {
        self.total_insns
    }

    /// Clear all collected trace state.
    pub fn clear(&mut self) {
        self.insn_spans.clear();
        self.indirect_edges.clear();
        self.smc_pages.clear();
        self.smc_bytes.clear();
        self.total_insns = 0;
    }

    /// Atomically commit collected SMC bytes, resolved indirect edges, and executed-range
    /// annotations into `db` in a single transaction with [`ProvenanceKind::DynamicTrace`].
    pub fn commit_to_program_db(&self, db: &mut ProgramDb) -> Result<RevisionId, ProgramError> {
        let next_rev = db.revision().seq.saturating_add(1);
        let prov = Provenance::new(
            ProvenanceKind::DynamicTrace,
            Confidence::MAX,
            next_rev,
            self.source_note.clone(),
        )?;
        let mut tx = db.begin();

        // 1. Coalesce per-byte SMC writes into contiguous runs and apply to ProgramDb.
        let mut runs: Vec<(AddressSpaceId, u64, Vec<u8>)> = Vec::new();
        for (&(space, off), &byte) in &self.smc_bytes {
            if let Some(last) = runs.last_mut()
                && last.0 == space
                && last.1.checked_add(last.2.len() as u64) == Some(off)
            {
                last.2.push(byte);
            } else {
                runs.push((space, off, vec![byte]));
            }
        }
        for (space, start, bytes) in runs {
            let addr = Address::new(space, start);
            let range = AddrRange::from_len(space, start, bytes.len() as u64)?;
            let mapped = tx
                .snapshot()
                .memory
                .segment_at(addr)
                .is_some_and(|seg| seg.range.contains_range(range));
            if !mapped {
                let seg = Segment::initialized(
                    range,
                    Perms::RX,
                    format!("dynamic_smc_{start:#x}"),
                    None,
                    bytes,
                    prov.clone(),
                )?;
                tx.add_segment(seg)?;
            } else {
                tx.patch_bytes(addr, &bytes)?;
            }
        }

        // 2. Annotate SMC-modified pages for static re-lifting pipelines.
        for &(space, pfn) in &self.smc_pages {
            let page_addr = Address::new(space, pfn << PAGE_SHIFT);
            tx.put_annotation(Annotation {
                addr: page_addr,
                key: "dynamic.smc_page".to_string(),
                text: format!("modified page pfn={pfn:#x}"),
                provenance: prov.clone(),
            })?;
        }

        // 3. Record resolved indirect control-flow edges.
        for &(from, to) in &self.indirect_edges {
            tx.put_indirect_edge(IndirectEdge {
                from,
                to,
                provenance: prov.clone(),
            })?;
        }

        // 4. Annotate executed code ranges.
        for range in self.executed_block_ranges() {
            tx.put_annotation(Annotation {
                addr: range.start_addr(),
                key: "dynamic.executed_range".to_string(),
                text: format!("[{:#x}, {:#x})", range.start, range.end),
                provenance: prov.clone(),
            })?;
        }

        tx.commit()
    }
}
