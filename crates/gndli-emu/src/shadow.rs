// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room lock-free-friendly atomic shadow-tag plane (`G23`), label DAG, and [`ShadowState`].
//!
//! Strictly `#![forbid(unsafe_code)]`, `Send + Sync`, deterministic, and
//! `wasm32-unknown-unknown`-compatible.
//!
//! - [`ShadowTagMode::Off`]: zero heap allocations and constant-time no-ops.
//! - [`ShadowTagMode::BitExact`]: `1` bit per guest byte (`512` bytes per 4 KiB page),
//!   updated atomically with span-resolved page lookups.
//! - [`ShadowTagMode::LabelU32`] / [`ShadowTagMode::ConcolicSymId`]: `4` bytes (`u32`) per
//!   guest byte (`16 KiB` per 4 KiB page), stored in lazily initialized `OnceLock` pages.
//! - [`ShadowLabelDag`]: deduplicated commutative union DAG backed by [`FastMap`] + [`Vec`],
//!   capped at [`MAX_SHADOW_LABELS`] (`1_048_576`).
//! - [`ShadowState`]: combines an `Arc<AtomicShadowPlane>`, [`ShadowLabelDag`], per-byte
//!   register shadow vector, and `reg_shadow_nonzero_mask: u64` (`0` = entire register file
//!   is clean, enabling `O(1)` JIT untainted whole-block fast paths).

use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AddressSpaceKind, FastMap, ShadowTagMode, Varnode, new_fast_map,
};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::interp::is_zero_reg_for_isa;
pub use crate::shadow_dag::{MAX_SHADOW_LABELS, ShadowLabelDag, ShadowLabelNode};
pub use crate::shadow_plane::{
    AtomicShadowPlane, BITEXACT_PAGE_BYTES, BitExactPageSlot, LABEL_PAGE_WORDS, ShadowPageSnapshot,
    ShadowPlaneSnapshot,
};

/// Snapshot of a full [`ShadowState`].
#[derive(Clone, Debug)]
pub struct ShadowSnapshot {
    mode: ShadowTagMode,
    plane: ShadowPlaneSnapshot,
    dag_nodes: Vec<ShadowLabelNode>,
    dag_max_labels: usize,
    reg_shadow: Vec<u32>,
}

impl ShadowSnapshot {
    /// Return the mode recorded in this snapshot.
    #[must_use]
    pub const fn mode(&self) -> ShadowTagMode {
        self.mode
    }
}

/// Unified per-vCPU shadow state (`mode`, `plane`, `dag`, `reg_shadow`, and 64-bit bucket mask).
#[derive(Clone, Debug)]
pub struct ShadowState {
    /// Active shadow-tag operating mode.
    pub mode: ShadowTagMode,
    /// Shared sparse atomic memory shadow plane.
    pub plane: Arc<AtomicShadowPlane>,
    /// Deduplicated label DAG used by [`ShadowTagMode::LabelU32`] / `ConcolicSymId`.
    pub dag: ShadowLabelDag,
    /// Per-byte architectural register shadow tags (empty when `mode == Off`).
    pub reg_shadow: Vec<u32>,
    /// 64-bit nonzero summary mask: 1 bit per 8-byte register bucket (bit 63 aggregates
    /// byte offsets `>= 504`). `0` guarantees the entire register file is clean.
    pub reg_shadow_nonzero_mask: u64,
    /// Per-instruction scratch (`unique` space) shadow tags, cleared on each instruction start.
    unique_shadow: FastMap<u64, u32>,
    undo_active: bool,
    undo_reg: Vec<(usize, u32)>,
    undo_mem: Vec<(u64, u32)>,
}

impl Default for ShadowState {
    fn default() -> Self {
        Self::new(ShadowTagMode::Off)
    }
}

impl ShadowState {
    /// Construct a new [`ShadowState`] in `mode` (zero register allocation when `Off`).
    #[must_use]
    pub fn new(mode: ShadowTagMode) -> Self {
        Self::with_shared_plane(Arc::new(AtomicShadowPlane::new(mode)))
    }

    /// Construct a [`ShadowState`] backed by an existing shared [`AtomicShadowPlane`].
    #[must_use]
    pub fn with_shared_plane(plane: Arc<AtomicShadowPlane>) -> Self {
        Self {
            mode: plane.mode(),
            plane,
            dag: ShadowLabelDag::new(),
            reg_shadow: Vec::new(),
            reg_shadow_nonzero_mask: 0,
            unique_shadow: new_fast_map(),
            undo_active: false,
            undo_reg: Vec::new(),
            undo_mem: Vec::new(),
        }
    }

    /// Return the active [`ShadowTagMode`].
    #[must_use]
    pub const fn mode(&self) -> ShadowTagMode {
        self.mode
    }

    /// Switch the operating mode, clearing prior register/unique/memory tags.
    pub fn set_mode(&mut self, mode: ShadowTagMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        self.plane = Arc::new(AtomicShadowPlane::new(mode));
        self.dag.clear();
        self.reg_shadow.clear();
        self.reg_shadow_nonzero_mask = 0;
        self.unique_shadow.clear();
        self.commit_undo();
    }

    /// Return the 64-bit register nonzero bucket mask (`0` = all registers clean).
    #[inline]
    #[must_use]
    pub const fn reg_shadow_nonzero_mask(&self) -> u64 {
        self.reg_shadow_nonzero_mask
    }

    /// Recompute `reg_shadow_nonzero_mask` after bulk updates to `reg_shadow`.
    #[inline]
    pub fn recompute_reg_mask(&mut self) {
        self.reg_shadow_nonzero_mask = compute_reg_mask(&self.reg_shadow);
    }

    /// Clear transient per-instruction `unique` shadow tags.
    #[inline]
    pub fn clear_unique(&mut self) {
        if !self.unique_shadow.is_empty() {
            self.unique_shadow.clear();
        }
    }

    /// Begin recording per-instruction register/memory shadow mutations for fault rollback.
    #[inline]
    pub fn begin_undo(&mut self) {
        self.clear_unique();
        self.undo_reg.clear();
        self.undo_mem.clear();
        self.undo_active = self.mode.is_enabled();
    }

    /// Commit recorded per-instruction shadow mutations (discarding undo entries).
    #[inline]
    pub fn commit_undo(&mut self) {
        self.undo_active = false;
        self.undo_reg.clear();
        self.undo_mem.clear();
    }

    /// Revert all register/memory shadow mutations recorded since [`Self::begin_undo`].
    pub fn rollback_undo(&mut self) {
        self.undo_active = false;
        while let Some((addr, prev)) = self.undo_mem.pop() {
            self.plane.store(addr, prev);
        }
        while let Some((off, prev)) = self.undo_reg.pop() {
            self.set_reg_byte(off, prev);
        }
        self.clear_unique();
    }

    /// Read the shadow tag for register byte `offset`.
    #[inline]
    #[must_use]
    pub fn get_reg_byte(&self, offset: usize) -> u32 {
        if !self.mode.is_enabled() {
            return 0;
        }
        self.reg_shadow.get(offset).copied().unwrap_or(0)
    }

    /// Write `tag` to register byte `offset`, maintaining `reg_shadow_nonzero_mask` exactly.
    pub fn set_reg_byte(&mut self, offset: usize, tag: u32) {
        if !self.mode.is_enabled() {
            return;
        }
        let eff = self.normalize_tag(tag);
        let prev = self.reg_shadow.get(offset).copied().unwrap_or(0);
        if prev == eff {
            return;
        }
        if self.undo_active {
            self.undo_reg.push((offset, prev));
        }
        let bucket = (offset / 8).min(63);
        let bit = 1u64 << bucket;
        if eff == 0 {
            self.reg_shadow[offset] = 0;
            if (self.reg_shadow_nonzero_mask & bit) != 0 && !self.bucket_has_nonzero(bucket) {
                self.reg_shadow_nonzero_mask &= !bit;
            }
            return;
        }
        if offset >= self.reg_shadow.len() {
            self.reg_shadow.resize(offset + 1, 0);
        }
        self.reg_shadow[offset] = eff;
        self.reg_shadow_nonzero_mask |= bit;
    }

    /// Read the combined shadow tag across register bytes `[offset, offset + size)`.
    pub fn get_reg_range(&mut self, offset: usize, size: usize) -> u32 {
        if !self.mode.is_enabled() || size == 0 || self.reg_shadow_nonzero_mask == 0 {
            return 0;
        }
        let mut acc = 0u32;
        for i in 0..size {
            let t = self.get_reg_byte(offset + i);
            acc = self.merge_tags(acc, t);
        }
        acc
    }

    /// Set `tag` on all register bytes `[offset, offset + size)`.
    pub fn set_reg_range(&mut self, offset: usize, size: usize, tag: u32) {
        if !self.mode.is_enabled() || size == 0 {
            return;
        }
        let eff = self.normalize_tag(tag);
        if eff == 0 && self.reg_shadow.is_empty() {
            return;
        }
        for i in 0..size {
            self.set_reg_byte(offset + i, eff);
        }
    }

    /// Set `tag` on all bytes of memory `[addr, addr + len)`.
    pub fn set_mem_range(&self, addr: u64, len: usize, tag: u32) {
        self.plane.store_range(addr, len, self.normalize_tag(tag));
    }

    /// Read the combined shadow tag across memory bytes `[addr, addr + len)`.
    pub fn get_mem_range(&mut self, addr: u64, len: usize) -> u32 {
        if !self.mode.is_enabled() || len == 0 {
            return 0;
        }
        let mut acc = 0u32;
        let mut buf = [0u32; 64];
        let mut done = 0usize;
        while done < len {
            let Some(cur) = addr.checked_add(done as u64) else {
                break;
            };
            let take = (len - done).min(buf.len());
            self.plane.load_range_into(cur, &mut buf[..take]);
            for &t in &buf[..take] {
                acc = self.merge_tags(acc, t);
            }
            done += take;
        }
        acc
    }

    /// Combine two shadow tags according to `self.mode` (saturating to `a.min(b)` if full).
    pub fn merge_tags(&mut self, a: u32, b: u32) -> u32 {
        let a = self.normalize_tag(a);
        let b = self.normalize_tag(b);
        if a == 0 {
            return b;
        }
        if b == 0 || a == b {
            return a;
        }
        match self.mode {
            ShadowTagMode::Off => 0,
            ShadowTagMode::BitExact => 1,
            ShadowTagMode::LabelU32 | ShadowTagMode::ConcolicSymId => match self.dag.union(a, b) {
                Ok(lbl) => lbl,
                Err(_full) => a.min(b),
            },
        }
    }

    /// Capture a snapshot of this [`ShadowState`].
    #[must_use]
    pub fn snapshot(&self) -> ShadowSnapshot {
        ShadowSnapshot {
            mode: self.mode,
            plane: self.plane.snapshot(),
            dag_nodes: self.dag.nodes.clone(),
            dag_max_labels: self.dag.max_labels,
            reg_shadow: self.reg_shadow.clone(),
        }
    }

    /// Restore this [`ShadowState`] from `snap`.
    pub fn restore(&mut self, snap: &ShadowSnapshot) {
        self.mode = snap.mode;
        let mut new_plane = AtomicShadowPlane::new(snap.mode);
        if let Err(err) = new_plane.restore(&snap.plane) {
            debug_assert!(false, "invalid internal shadow snapshot: {err}");
            new_plane.set_mode(snap.mode);
        }
        self.plane = Arc::new(new_plane);
        let mut dag = ShadowLabelDag::with_capacity_limit(snap.dag_max_labels);
        dag.nodes = snap.dag_nodes.clone();
        for (idx, &node) in dag.nodes.iter().enumerate() {
            if let ShadowLabelNode::Union { left, right } = node {
                dag.dedup.insert((left, right), (idx + 1) as u32);
            }
        }
        self.dag = dag;
        self.reg_shadow = snap.reg_shadow.clone();
        self.reg_shadow_nonzero_mask = compute_reg_mask(&self.reg_shadow);
        self.unique_shadow.clear();
        self.commit_undo();
    }

    /// Propagate shadow tags across one P-Code operation, including Kleene cancellations
    /// (`x ^ x -> 0`, `x - x -> 0`, `x & 0 -> 0`, `x | ~0 -> 0`, `x * 0 -> 0`).
    ///
    /// Architectural hardwired zero registers (`xzr`/`wzr`, RISC-V `zero`/`x0`) always read
    /// untainted (`0`) and ignore writes.
    pub fn propagate_op(
        &mut self,
        isa: &IsaInfo,
        inst: &PcodeInst,
        effective_addr: Option<Address>,
    ) {
        if !self.mode.is_enabled() {
            return;
        }
        let mut buf = [0u32; 64];
        match inst.op {
            PcodeOp::Copy | PcodeOp::IntZExt => {
                if let (Some(out), Some(&src)) = (inst.output, inst.inputs.first()) {
                    let n = self.read_vn_tags_into(isa, src, &mut buf);
                    self.write_vn_tags(isa, out, &buf[..n]);
                }
            }
            PcodeOp::IntSExt => {
                if let (Some(out), Some(&src)) = (inst.output, inst.inputs.first()) {
                    let src_n = self.read_vn_tags_into(isa, src, &mut buf);
                    let sign = if src_n > 0 { buf[src_n - 1] } else { 0 };
                    let out_n = (out.size as usize).min(64);
                    if src_n < out_n {
                        buf[src_n..out_n].fill(sign);
                    }
                    self.write_vn_tags(isa, out, &buf[..out_n]);
                }
            }
            PcodeOp::SubPiece => {
                if let (Some(out), Some(&src), Some(&off_vn)) =
                    (inst.output, inst.inputs.first(), inst.inputs.get(1))
                {
                    let n = self.read_vn_tags_into(isa, src, &mut buf);
                    let skip = off_vn.offset as usize;
                    let sliced = if skip < n { &buf[skip..n] } else { &[] };
                    self.write_vn_tags(isa, out, sliced);
                }
            }
            PcodeOp::Piece => {
                if let (Some(out), Some(&hi), Some(&lo)) =
                    (inst.output, inst.inputs.first(), inst.inputs.get(1))
                {
                    let lo_n = self.read_vn_tags_into(isa, lo, &mut buf);
                    let mut combined = [0u32; 64];
                    combined[..lo_n].copy_from_slice(&buf[..lo_n]);
                    let hi_n = self.read_vn_tags_into(isa, hi, &mut buf);
                    let copy_hi = hi_n.min(64 - lo_n);
                    combined[lo_n..lo_n + copy_hi].copy_from_slice(&buf[..copy_hi]);
                    self.write_vn_tags(isa, out, &combined[..lo_n + copy_hi]);
                }
            }
            PcodeOp::Load => {
                if let Some(out) = inst.output {
                    if let Some(target) = effective_addr {
                        let n = (out.size as usize).min(64);
                        if target.space == isa.register_space || target.space == isa.unique_space {
                            let vn = Varnode {
                                space: target.space,
                                offset: target.offset,
                                size: n as u32,
                            };
                            let got = self.read_vn_tags_into(isa, vn, &mut buf);
                            self.write_vn_tags(isa, out, &buf[..got]);
                        } else {
                            self.plane.load_range_into(target.offset, &mut buf[..n]);
                            self.write_vn_tags(isa, out, &buf[..n]);
                        }
                    } else {
                        self.fill_vn_tag(isa, out, 0);
                    }
                }
            }
            PcodeOp::Store => {
                if let (Some(&val_vn), Some(target)) = (inst.inputs.get(2), effective_addr) {
                    let n = self.read_vn_tags_into(isa, val_vn, &mut buf);
                    if target.space == isa.register_space || target.space == isa.unique_space {
                        let vn = Varnode {
                            space: target.space,
                            offset: target.offset,
                            size: n as u32,
                        };
                        self.write_vn_tags(isa, vn, &buf[..n]);
                    } else {
                        for (i, &t) in buf[..n].iter().enumerate() {
                            if let Some(a) = target.offset.checked_add(i as u64) {
                                self.store_mem_byte(a, t);
                            }
                        }
                    }
                }
            }
            PcodeOp::IntXor | PcodeOp::BoolXor | PcodeOp::IntSub => {
                if let (Some(out), Some(&a), Some(&b)) =
                    (inst.output, inst.inputs.first(), inst.inputs.get(1))
                {
                    if a == b {
                        self.fill_vn_tag(isa, out, 0);
                    } else {
                        let ta = self.merge_vn_tags(isa, a);
                        let tb = self.merge_vn_tags(isa, b);
                        let merged = self.merge_tags(ta, tb);
                        self.fill_vn_tag(isa, out, merged);
                    }
                }
            }
            PcodeOp::IntAnd | PcodeOp::IntMult | PcodeOp::BoolAnd => {
                if let (Some(out), Some(&a), Some(&b)) =
                    (inst.output, inst.inputs.first(), inst.inputs.get(1))
                {
                    let is_zero = |v: Varnode| is_const(isa, v.space) && v.offset == 0;
                    if is_zero(a) || is_zero(b) {
                        self.fill_vn_tag(isa, out, 0);
                    } else {
                        let ta = self.merge_vn_tags(isa, a);
                        let tb = self.merge_vn_tags(isa, b);
                        let merged = self.merge_tags(ta, tb);
                        self.fill_vn_tag(isa, out, merged);
                    }
                }
            }
            PcodeOp::IntOr | PcodeOp::BoolOr => {
                if let (Some(out), Some(&a), Some(&b)) =
                    (inst.output, inst.inputs.first(), inst.inputs.get(1))
                {
                    let is_ones = |v: Varnode| {
                        if !is_const(isa, v.space) {
                            return false;
                        }
                        if inst.op == PcodeOp::BoolOr {
                            return v.offset != 0;
                        }
                        let mask = width_mask_u64(v.size);
                        v.size <= 8 && (v.offset & mask) == mask
                    };
                    if is_ones(a) || is_ones(b) {
                        self.fill_vn_tag(isa, out, 0);
                    } else {
                        let ta = self.merge_vn_tags(isa, a);
                        let tb = self.merge_vn_tags(isa, b);
                        let merged = self.merge_tags(ta, tb);
                        self.fill_vn_tag(isa, out, merged);
                    }
                }
            }
            PcodeOp::Branch
            | PcodeOp::CBranch
            | PcodeOp::BranchInd
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::Return => {}
            _ => {
                if let Some(out) = inst.output {
                    let skip = usize::from(inst.op == PcodeOp::CallOther);
                    let mut acc = 0u32;
                    for &inp in inst.inputs.iter().skip(skip) {
                        let t = self.merge_vn_tags(isa, inp);
                        acc = self.merge_tags(acc, t);
                    }
                    self.fill_vn_tag(isa, out, acc);
                }
            }
        }
    }

    #[inline]
    const fn normalize_tag(&self, tag: u32) -> u32 {
        match self.mode {
            ShadowTagMode::Off => 0,
            ShadowTagMode::BitExact => {
                if tag != 0 {
                    1
                } else {
                    0
                }
            }
            ShadowTagMode::LabelU32 | ShadowTagMode::ConcolicSymId => tag,
        }
    }

    fn bucket_has_nonzero(&self, bucket: usize) -> bool {
        let start = bucket * 8;
        if start >= self.reg_shadow.len() {
            return false;
        }
        let end = if bucket == 63 {
            self.reg_shadow.len()
        } else {
            (start + 8).min(self.reg_shadow.len())
        };
        self.reg_shadow[start..end].iter().any(|&v| v != 0)
    }

    fn read_vn_tags_into(&self, isa: &IsaInfo, vn: Varnode, out: &mut [u32; 64]) -> usize {
        let n = (vn.size as usize).min(64);
        out[..n].fill(0);
        if vn.space == isa.register_space {
            if self.reg_shadow_nonzero_mask == 0 || is_zero_reg_for_isa(isa, vn) {
                return n;
            }
            for (i, slot) in out[..n].iter_mut().enumerate() {
                if let Ok(off) = usize::try_from(vn.offset.wrapping_add(i as u64)) {
                    *slot = self.get_reg_byte(off);
                }
            }
        } else if vn.space == isa.unique_space {
            if self.unique_shadow.is_empty() {
                return n;
            }
            for (i, slot) in out[..n].iter_mut().enumerate() {
                if let Some(off) = vn.offset.checked_add(i as u64) {
                    *slot = self.unique_shadow.get(&off).copied().unwrap_or(0);
                }
            }
        } else if !is_const(isa, vn.space) {
            self.plane.load_range_into(vn.offset, &mut out[..n]);
        }
        n
    }

    fn merge_vn_tags(&mut self, isa: &IsaInfo, vn: Varnode) -> u32 {
        let mut buf = [0u32; 64];
        let n = self.read_vn_tags_into(isa, vn, &mut buf);
        let mut acc = 0u32;
        for &t in &buf[..n] {
            acc = self.merge_tags(acc, t);
        }
        acc
    }

    fn write_vn_tags(&mut self, isa: &IsaInfo, vn: Varnode, tags: &[u32]) {
        if vn.space == isa.register_space {
            if is_zero_reg_for_isa(isa, vn) {
                return;
            }
            let n = (vn.size as usize).min(64);
            for i in 0..n {
                let t = tags.get(i).copied().unwrap_or(0);
                if let Ok(idx) = usize::try_from(vn.offset.wrapping_add(i as u64)) {
                    self.set_reg_byte(idx, t);
                }
            }
        } else if vn.space == isa.unique_space {
            let n = (vn.size as usize).min(64);
            for i in 0..n {
                let eff = self.normalize_tag(tags.get(i).copied().unwrap_or(0));
                let off = vn.offset.wrapping_add(i as u64);
                if eff == 0 {
                    let _removed = self.unique_shadow.remove(&off);
                } else {
                    let _prev = self.unique_shadow.insert(off, eff);
                }
            }
        } else if !is_const(isa, vn.space) {
            let n = (vn.size as usize).min(64);
            for i in 0..n {
                let t = tags.get(i).copied().unwrap_or(0);
                self.store_mem_byte(vn.offset.wrapping_add(i as u64), t);
            }
        }
    }

    fn fill_vn_tag(&mut self, isa: &IsaInfo, vn: Varnode, tag: u32) {
        let eff = self.normalize_tag(tag);
        let n = (vn.size as usize).min(64);
        if vn.space == isa.register_space {
            if is_zero_reg_for_isa(isa, vn) || (eff == 0 && self.reg_shadow_nonzero_mask == 0) {
                return;
            }
            for i in 0..n {
                if let Ok(idx) = usize::try_from(vn.offset.wrapping_add(i as u64)) {
                    self.set_reg_byte(idx, eff);
                }
            }
        } else if vn.space == isa.unique_space {
            if eff == 0 && self.unique_shadow.is_empty() {
                return;
            }
            for i in 0..n {
                let off = vn.offset.wrapping_add(i as u64);
                if eff == 0 {
                    let _removed = self.unique_shadow.remove(&off);
                } else {
                    let _prev = self.unique_shadow.insert(off, eff);
                }
            }
        } else if !is_const(isa, vn.space) {
            for i in 0..n {
                self.store_mem_byte(vn.offset.wrapping_add(i as u64), eff);
            }
        }
    }

    fn store_mem_byte(&mut self, addr: u64, tag: u32) {
        let eff = self.normalize_tag(tag);
        if self.undo_active {
            let prev = self.plane.load(addr);
            if prev != eff {
                self.undo_mem.push((addr, prev));
            }
        }
        self.plane.store(addr, eff);
    }
}

fn compute_reg_mask(reg_shadow: &[u32]) -> u64 {
    let mut mask = 0u64;
    for (off, &tag) in reg_shadow.iter().enumerate() {
        if tag != 0 {
            mask |= 1u64 << (off / 8).min(63);
        }
    }
    mask
}

#[inline]
fn is_const(isa: &IsaInfo, space: AddressSpaceId) -> bool {
    space == isa.const_space
        || isa
            .space(space)
            .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
}

const fn width_mask_u64(size: u32) -> u64 {
    if size >= 8 {
        u64::MAX
    } else if size == 0 {
        0
    } else {
        (1u64 << (size * 8)) - 1
    }
}
