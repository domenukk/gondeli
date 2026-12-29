//! 100% pure-Rust, `wasm32`-clean deterministic bitvector solver ([`PureRustBvSolver`])
//! and automatic [`SolverBackend`] selection with fallback to pure-Rust solving.

use std::collections::{BTreeMap, BTreeSet};

use gndli_ir::{bit_mask, mask_u128, sext_u128};
use serde::{Deserialize, Serialize};

use crate::smt::{SolverResult, SymArena, SymBinaryOp, SymExpr, SymExprId, SymSolver, SymUnaryOp};
use crate::smt_blast::solve_bitblasted;
pub use crate::smt_sat::SatBudget;
use crate::smt_sat::{BitBlastOutcome, BlastDomainHint};

/// Selectable SMT / bitvector solver backend with automatic pure-Rust fallback.
// PUBLIC-SDK: allows callers to request automatic or explicit solver backends across host/wasm32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverBackend {
    /// Use external `z3` when available on host platforms, falling back automatically to
    /// [`PureRustBvSolver`] whenever `z3` is unavailable or on `wasm32`.
    #[default]
    Auto,
    /// Always use the built-in pure-Rust bit-blasting CDCL solver (100% deterministic, `wasm32`).
    PureRust,
    /// Prefer external `z3` CLI solver on host platforms, falling back to [`PureRustBvSolver`] if
    /// unavailable (always [`PureRustBvSolver`] on `wasm32`).
    Z3,
    /// Prefer external `bitwuzla` CLI solver on host platforms, falling back to
    /// [`PureRustBvSolver`] if unavailable (always [`PureRustBvSolver`] on `wasm32`).
    Bitwuzla,
}

impl SolverBackend {
    #[cfg(not(target_arch = "wasm32"))]
    fn is_executable_file(path: &std::path::Path) -> bool {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        if !meta.is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            const EXEC_ANY: u32 = 0o111;
            (meta.permissions().mode() & EXEC_ANY) != 0
        }
        #[cfg(not(unix))]
        {
            true
        }
    }

    #[cfg(all(not(target_arch = "wasm32"), windows))]
    fn find_in_dir(dir: &std::path::Path, binary: &str) -> bool {
        if Self::is_executable_file(&dir.join(binary)) {
            return true;
        }
        if let Some(exts) = std::env::var_os("PATHEXT") {
            return exts
                .to_string_lossy()
                .split(';')
                .filter(|e| !e.is_empty())
                .any(|ext| Self::is_executable_file(&dir.join(format!("{binary}{ext}"))));
        }
        false
    }

    #[cfg(all(not(target_arch = "wasm32"), not(windows)))]
    fn find_in_dir(dir: &std::path::Path, binary: &str) -> bool {
        Self::is_executable_file(&dir.join(binary))
    }

    /// Return `true` when `binary` can be located as an executable file on the host `PATH`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn is_cli_available(binary: &str) -> bool {
        let candidate = std::path::Path::new(binary);
        if candidate.is_absolute() || binary.contains(std::path::MAIN_SEPARATOR) {
            return Self::is_executable_file(candidate);
        }
        let Some(paths) = std::env::var_os("PATH") else {
            return false;
        };
        std::env::split_paths(&paths).any(|dir| Self::find_in_dir(&dir, binary))
    }

    /// Always returns `false` on `wasm32` where external subprocess solvers cannot run.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn is_cli_available(_binary: &str) -> bool {
        false
    }

    /// Construct a concrete [`SymSolver`] honoring this backend selection with automatic pure-Rust
    /// fallback whenever an external solver is missing or unsupported on the target.
    #[must_use]
    pub fn build_solver(self) -> Box<dyn SymSolver> {
        self.build_solver_with_pure(PureRustBvSolver::default())
    }

    /// Construct a concrete [`SymSolver`] using `pure` as the pure-Rust backend / fallback.
    #[must_use]
    pub fn build_solver_with_pure(self, pure: PureRustBvSolver) -> Box<dyn SymSolver> {
        match self {
            Self::PureRust => Box::new(pure),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Auto | Self::Z3 => {
                if Self::is_cli_available("z3") {
                    Box::new(FallbackSolver {
                        primary: Box::new(crate::smt_z3::Z3CliSolver::from_path()),
                        fallback: pure,
                    })
                } else {
                    Box::new(pure)
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Bitwuzla => {
                if Self::is_cli_available("bitwuzla") {
                    Box::new(FallbackSolver {
                        primary: Box::new(crate::smt_z3::BitwuzlaCliSolver::from_path()),
                        fallback: pure,
                    })
                } else {
                    Box::new(pure)
                }
            }
            #[cfg(target_arch = "wasm32")]
            Self::Auto | Self::Z3 | Self::Bitwuzla => Box::new(pure),
        }
    }

    /// Return the default automatic solver (`z3` + pure-Rust fallback on host, pure-Rust on wasm32).
    #[must_use]
    pub fn default_solver() -> Box<dyn SymSolver> {
        Self::Auto.build_solver()
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct FallbackSolver {
    primary: Box<dyn SymSolver>,
    fallback: PureRustBvSolver,
}

#[cfg(not(target_arch = "wasm32"))]
impl SymSolver for FallbackSolver {
    fn check_sat(
        &self,
        arena: &SymArena,
        constraints: &[SymExprId],
        timeout_ms: u64,
    ) -> SolverResult {
        match self.primary.check_sat(arena, constraints, timeout_ms) {
            SolverResult::Unknown(primary_reason) => {
                match self.fallback.check_sat(arena, constraints, timeout_ms) {
                    SolverResult::Unknown(fallback_reason) => SolverResult::Unknown(format!(
                        "primary: {primary_reason}; fallback: {fallback_reason}"
                    )),
                    decisive => decisive,
                }
            }
            decisive => decisive,
        }
    }
}

/// 100% pure-Rust, `wasm32`-clean deterministic bitvector solver.
///
/// Combines sound algebraic inversion, unsigned/signed interval and known-bits propagation,
/// coupled affine substitution, small-domain exhaustive search, a fuel-bounded bit-blaster +
/// two-watched-literal CDCL SAT solver, and bounded deterministic distance-guided local search.
#[derive(Clone, Copy, Debug)]
pub struct PureRustBvSolver {
    /// Deterministic PRNG seed for bounded stochastic search.
    pub seed: u64,
    /// Maximum random/local-search trials before returning `Unknown`.
    pub max_trials: usize,
    /// Deterministic variable/clause/conflict/propagation limits for the CDCL bit-blaster.
    pub sat_budget: SatBudget,
}

impl Default for PureRustBvSolver {
    fn default() -> Self {
        Self {
            seed: 0x676e_646c_695f_6276,
            max_trials: 4_096,
            sat_budget: SatBudget::default(),
        }
    }
}

#[derive(Clone, Debug)]
struct VarDomain {
    bits: u16,
    mask: u128,
    lo_u: u128,
    hi_u: u128,
    lo_s: i128,
    hi_s: i128,
    known_ones: u128,
    known_zeros: u128,
    forbidden: BTreeSet<u128>,
    candidates: BTreeSet<u128>,
}

impl VarDomain {
    fn new(bits: u16) -> Self {
        let w = bits.clamp(1, 128);
        let mask = bit_mask(w);
        let (lo_s, hi_s) = if w == 128 {
            (i128::MIN, i128::MAX)
        } else {
            let half = 1i128 << (w - 1);
            (-half, half - 1)
        };
        Self {
            bits: w,
            mask,
            lo_u: 0,
            hi_u: mask,
            lo_s,
            hi_s,
            known_ones: 0,
            known_zeros: 0,
            forbidden: BTreeSet::new(),
            candidates: BTreeSet::new(),
        }
    }

    fn set_eq(&mut self, val: u128) -> bool {
        let v = val & self.mask;
        self.lo_u = self.lo_u.max(v);
        self.hi_u = self.hi_u.min(v);
        let sv = sext_u128(v, self.bits);
        self.lo_s = self.lo_s.max(sv);
        self.hi_s = self.hi_s.min(sv);
        self.known_ones |= v;
        self.known_zeros |= (!v) & self.mask;
        self.candidates.insert(v);
        self.is_consistent()
    }

    fn set_bits(&mut self, ones: u128, zeros: u128) -> bool {
        self.known_ones |= ones & self.mask;
        self.known_zeros |= zeros & self.mask;
        if (self.known_ones | self.known_zeros) == self.mask {
            let v = self.known_ones;
            self.candidates.insert(v);
        }
        self.is_consistent()
    }

    fn fixed(&self) -> Option<u128> {
        if self.lo_u == self.hi_u {
            Some(self.lo_u)
        } else if self.lo_s == self.hi_s {
            Some((self.lo_s as u128) & self.mask)
        } else if (self.known_ones | self.known_zeros) == self.mask {
            Some(self.known_ones)
        } else {
            None
        }
    }

    fn contains(&self, val: u128) -> bool {
        let v = val & self.mask;
        if v < self.lo_u || v > self.hi_u {
            return false;
        }
        let sv = sext_u128(v, self.bits);
        if sv < self.lo_s || sv > self.hi_s {
            return false;
        }
        if (v & self.known_ones) != self.known_ones || (v & self.known_zeros) != 0 {
            return false;
        }
        !self.forbidden.contains(&v)
    }

    fn is_consistent(&self) -> bool {
        if self.lo_u > self.hi_u || self.lo_s > self.hi_s {
            return false;
        }
        if (self.known_ones & self.known_zeros) != 0 {
            return false;
        }
        // Known bits define a conservative unsigned envelope [known_ones, !known_zeros & mask].
        if self.known_ones > self.hi_u || ((!self.known_zeros) & self.mask) < self.lo_u {
            return false;
        }
        // Sound signed/unsigned interval overlap check:
        // Unsigned [lo_u, hi_u] can cover non-negative and/or negative two's-complement regions.
        let sign_bit = 1u128 << (self.bits - 1);
        let max_pos = sign_bit - 1;
        let has_pos_overlap = if self.lo_u <= max_pos && self.hi_s >= 0 {
            let p_lo = self.lo_u.max(self.lo_s.max(0) as u128);
            let p_hi = self.hi_u.min(max_pos).min(self.hi_s as u128);
            p_lo <= p_hi
        } else {
            false
        };
        let has_neg_overlap = if self.hi_u >= sign_bit && self.lo_s < 0 {
            let n_lo_u = self.lo_u.max(sign_bit);
            let n_hi_u = self.hi_u;
            let n_lo = sext_u128(n_lo_u, self.bits).max(self.lo_s);
            let n_hi = sext_u128(n_hi_u, self.bits).min(self.hi_s.min(-1));
            n_lo <= n_hi
        } else {
            false
        };
        if !has_pos_overlap && !has_neg_overlap {
            return false;
        }
        if let Some(f) = self.fixed() {
            return self.contains(f);
        }
        true
    }

    fn pick_sample(&self, rng: &mut u64) -> u128 {
        if let Some(f) = self.fixed() {
            return f;
        }
        let sign_bit = 1u128 << (self.bits - 1);
        let max_pos = sign_bit - 1;
        // Build the 1 or 2 valid unsigned sub-intervals intersecting [lo_u, hi_u] and [lo_s, hi_s].
        let mut ranges: [(u128, u128); 2] = [(0, 0); 2];
        let mut count = 0usize;
        if self.lo_u <= max_pos && self.hi_s >= 0 {
            let p_lo = self.lo_u.max(self.lo_s.max(0) as u128);
            let p_hi = self.hi_u.min(max_pos).min(self.hi_s as u128);
            if p_lo <= p_hi {
                ranges[count] = (p_lo, p_hi);
                count += 1;
            }
        }
        if self.hi_u >= sign_bit && self.lo_s < 0 {
            let n_lo_u = self.lo_u.max(sign_bit);
            let n_hi_u = self.hi_u;
            let n_lo = sext_u128(n_lo_u, self.bits).max(self.lo_s);
            let n_hi = sext_u128(n_hi_u, self.bits).min(self.hi_s.min(-1));
            if n_lo <= n_hi {
                ranges[count] = ((n_lo as u128) & self.mask, (n_hi as u128) & self.mask);
                count += 1;
            }
        }
        if count == 0 {
            return self.known_ones;
        }
        let (a, b) = ranges[(splitmix64(rng) as usize) % count];
        let span = b - a;
        let raw = if span == u128::MAX {
            rand_u128(rng)
        } else {
            a + (rand_u128(rng) % (span + 1))
        };
        let masked = (raw | self.known_ones) & (!self.known_zeros) & self.mask;
        if self.contains(masked) { masked } else { raw }
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_u128(state: &mut u64) -> u128 {
    let hi = u128::from(splitmix64(state));
    let lo = u128::from(splitmix64(state));
    (hi << 64) | lo
}

/// Compute modular inverse of odd `a` modulo `2^bits` (`1 <= bits <= 128`) via Newton-Raphson.
fn mod_inv_pow2(a: u128, bits: u16) -> u128 {
    debug_assert!(a & 1 == 1);
    let mut x = 1u128;
    // Doubles accurate bits per iteration: 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128.
    for _ in 0..7 {
        x = x.wrapping_mul(2u128.wrapping_sub(a.wrapping_mul(x)));
    }
    mask_u128(x, bits)
}

fn flatten_conjunction(arena: &SymArena, roots: &[SymExprId]) -> Vec<SymExprId> {
    let mut out = Vec::new();
    let mut stack: Vec<SymExprId> = roots.iter().rev().copied().collect();
    while let Some(id) = stack.pop() {
        match arena.get(id) {
            SymExpr::Binary {
                op: SymBinaryOp::BoolAnd,
                lhs,
                rhs,
                ..
            } => {
                stack.push(*rhs);
                stack.push(*lhs);
            }
            _ => out.push(id),
        }
    }
    out
}

/// Recursively propagate `expr == target` into `domains`. Returns `false` ONLY on sound `Unsat`.
fn propagate_eq(
    arena: &SymArena,
    expr: SymExprId,
    target: u128,
    domains: &mut BTreeMap<String, VarDomain>,
    depth: usize,
) -> bool {
    if depth > 64 {
        return true;
    }
    let w = arena.bits(expr);
    let t = mask_u128(target, w);
    match arena.get(expr) {
        SymExpr::Const { val, .. } => *val == t,
        SymExpr::Var { name, .. } => domains.get_mut(name).is_none_or(|d| d.set_eq(t)),
        SymExpr::Unary { op, arg, .. } => match op {
            SymUnaryOp::Neg => propagate_eq(
                arena,
                *arg,
                mask_u128(t.wrapping_neg(), w),
                domains,
                depth + 1,
            ),
            SymUnaryOp::BitNot => propagate_eq(arena, *arg, mask_u128(!t, w), domains, depth + 1),
            SymUnaryOp::BoolNot => {
                if t == 1 {
                    propagate_eq(arena, *arg, 0, domains, depth + 1)
                } else if arena.bits(*arg) == 1 {
                    propagate_eq(arena, *arg, 1, domains, depth + 1)
                } else {
                    true
                }
            }
        },
        SymExpr::ZExt { src, .. } => {
            let sb = arena.bits(*src);
            if t > bit_mask(sb) {
                return false;
            }
            propagate_eq(arena, *src, t, domains, depth + 1)
        }
        SymExpr::SExt { src, .. } => {
            let sb = arena.bits(*src);
            let low = mask_u128(t, sb);
            let reext = mask_u128(sext_u128(low, sb) as u128, w);
            if reext != t {
                return false;
            }
            propagate_eq(arena, *src, low, domains, depth + 1)
        }
        SymExpr::Extract { lo, bits, src } => {
            if let SymExpr::Var { name, .. } = arena.get(*src)
                && let Some(d) = domains.get_mut(name)
            {
                let slice_mask = bit_mask(*bits) << lo;
                let ones = (t & bit_mask(*bits)) << lo;
                let zeros = slice_mask & !ones;
                return d.set_bits(ones, zeros);
            }
            true
        }
        SymExpr::Concat { hi, lo, .. } => {
            let lb = arena.bits(*lo);
            let hb = arena.bits(*hi);
            let lo_t = mask_u128(t, lb);
            let hi_t = if lb >= 128 { 0 } else { mask_u128(t >> lb, hb) };
            propagate_eq(arena, *lo, lo_t, domains, depth + 1)
                && propagate_eq(arena, *hi, hi_t, domains, depth + 1)
        }
        SymExpr::Binary { op, lhs, rhs, .. } => {
            let lc = arena.as_const(*lhs).map(|(_, v)| v);
            let rc = arena.as_const(*rhs).map(|(_, v)| v);
            match (op, lc, rc) {
                (SymBinaryOp::Add, None, Some(c)) | (SymBinaryOp::Add, Some(c), None) => {
                    let other = if lc.is_none() { *lhs } else { *rhs };
                    propagate_eq(
                        arena,
                        other,
                        mask_u128(t.wrapping_sub(c), w),
                        domains,
                        depth + 1,
                    )
                }
                (SymBinaryOp::Sub, None, Some(c)) => propagate_eq(
                    arena,
                    *lhs,
                    mask_u128(t.wrapping_add(c), w),
                    domains,
                    depth + 1,
                ),
                (SymBinaryOp::Sub, Some(c), None) => propagate_eq(
                    arena,
                    *rhs,
                    mask_u128(c.wrapping_sub(t), w),
                    domains,
                    depth + 1,
                ),
                (SymBinaryOp::BitXor, None, Some(c)) | (SymBinaryOp::BitXor, Some(c), None) => {
                    let other = if lc.is_none() { *lhs } else { *rhs };
                    propagate_eq(arena, other, mask_u128(t ^ c, w), domains, depth + 1)
                }
                (SymBinaryOp::Mul, None, Some(c)) | (SymBinaryOp::Mul, Some(c), None) => {
                    let other = if lc.is_none() { *lhs } else { *rhs };
                    if c == 0 {
                        return t == 0;
                    }
                    let tz = c.trailing_zeros();
                    if tz >= u32::from(w) {
                        return t == 0;
                    }
                    let low_mask = if tz == 0 { 0 } else { (1u128 << tz) - 1 };
                    if (t & low_mask) != 0 {
                        return false;
                    }
                    let red_w = w - (tz as u16);
                    let odd_c = c >> tz;
                    let red_t = t >> tz;
                    let inv = mod_inv_pow2(odd_c, red_w);
                    let sol = mask_u128(red_t.wrapping_mul(inv), red_w);
                    if tz == 0 {
                        propagate_eq(arena, other, sol, domains, depth + 1)
                    } else if let SymExpr::Var { name, .. } = arena.get(other)
                        && let Some(d) = domains.get_mut(name)
                    {
                        let rmask = bit_mask(red_w);
                        d.candidates.insert(sol);
                        d.set_bits(sol, rmask & !sol)
                    } else {
                        true
                    }
                }
                (SymBinaryOp::BitAnd, None, Some(m)) | (SymBinaryOp::BitAnd, Some(m), None) => {
                    let other = if lc.is_none() { *lhs } else { *rhs };
                    if (t & !m) != 0 {
                        return false;
                    }
                    if let SymExpr::Var { name, .. } = arena.get(other)
                        && let Some(d) = domains.get_mut(name)
                    {
                        return d.set_bits(t, m & !t);
                    }
                    true
                }
                (SymBinaryOp::BitOr, None, Some(m)) | (SymBinaryOp::BitOr, Some(m), None) => {
                    let other = if lc.is_none() { *lhs } else { *rhs };
                    if (t & m) != m {
                        return false;
                    }
                    if let SymExpr::Var { name, .. } = arena.get(other)
                        && let Some(d) = domains.get_mut(name)
                    {
                        let mask = bit_mask(w);
                        return d.set_bits(t & !m, (!t) & mask);
                    }
                    true
                }
                _ => true,
            }
        }
        SymExpr::Ite { .. }
        | SymExpr::ArrayVar { .. }
        | SymExpr::Select { .. }
        | SymExpr::Store { .. } => true,
    }
}

fn propagate_constraint(
    arena: &SymArena,
    cid: SymExprId,
    domains: &mut BTreeMap<String, VarDomain>,
) -> bool {
    match arena.get(cid) {
        SymExpr::Const { val, .. } => *val != 0,
        SymExpr::Unary {
            op: SymUnaryOp::BoolNot,
            arg,
            ..
        } => propagate_eq(arena, *arg, 0, domains, 0),
        SymExpr::Binary { op, lhs, rhs, .. } => {
            if *op == SymBinaryOp::Eq {
                if let Some((_, c)) = arena.as_const(*rhs) {
                    return propagate_eq(arena, *lhs, c, domains, 0);
                }
                if let Some((_, c)) = arena.as_const(*lhs) {
                    return propagate_eq(arena, *rhs, c, domains, 0);
                }
                if let (SymExpr::Var { name: a, .. }, SymExpr::Var { name: b, .. }) =
                    (arena.get(*lhs), arena.get(*rhs))
                {
                    if let Some(va) = domains.get(a).and_then(VarDomain::fixed) {
                        return domains.get_mut(b).is_none_or(|d| d.set_eq(va));
                    }
                    if let Some(vb) = domains.get(b).and_then(VarDomain::fixed) {
                        return domains.get_mut(a).is_none_or(|d| d.set_eq(vb));
                    }
                }
                return true;
            }
            if *op == SymBinaryOp::Ne {
                if let (SymExpr::Var { name, .. }, Some((_, c))) =
                    (arena.get(*lhs), arena.as_const(*rhs))
                    && let Some(d) = domains.get_mut(name)
                {
                    d.forbidden.insert(c & d.mask);
                    d.candidates.insert(c.wrapping_add(1) & d.mask);
                    d.candidates.insert(c.wrapping_sub(1) & d.mask);
                    return d.is_consistent();
                }
                if let (Some((_, c)), SymExpr::Var { name, .. }) =
                    (arena.as_const(*lhs), arena.get(*rhs))
                    && let Some(d) = domains.get_mut(name)
                {
                    d.forbidden.insert(c & d.mask);
                    d.candidates.insert(c.wrapping_add(1) & d.mask);
                    d.candidates.insert(c.wrapping_sub(1) & d.mask);
                    return d.is_consistent();
                }
                return true;
            }
            // Normalize `const cmp var` -> `var swap(cmp) const`.
            let (var_name, norm_op, c_val) = match (arena.get(*lhs), arena.as_const(*rhs)) {
                (SymExpr::Var { name, .. }, Some((_, c))) => (name.as_str(), *op, c),
                _ => match (arena.as_const(*lhs), arena.get(*rhs)) {
                    (Some((_, c)), SymExpr::Var { name, .. }) => match op.swap_cmp() {
                        Some(sw) => (name.as_str(), sw, c),
                        None => return true,
                    },
                    _ => return true,
                },
            };
            let Some(d) = domains.get_mut(var_name) else {
                return true;
            };
            let c = c_val & d.mask;
            let sc = sext_u128(c, d.bits);
            match norm_op {
                SymBinaryOp::ULt => {
                    if c == 0 {
                        return false;
                    }
                    d.hi_u = d.hi_u.min(c - 1);
                    d.candidates.insert(c - 1);
                }
                SymBinaryOp::ULe => {
                    d.hi_u = d.hi_u.min(c);
                    d.candidates.insert(c);
                }
                SymBinaryOp::UGt => {
                    if c == d.mask {
                        return false;
                    }
                    d.lo_u = d.lo_u.max(c + 1);
                    d.candidates.insert(c + 1);
                }
                SymBinaryOp::UGe => {
                    d.lo_u = d.lo_u.max(c);
                    d.candidates.insert(c);
                }
                SymBinaryOp::SLt => {
                    if sc == i128::MIN {
                        return false;
                    }
                    d.hi_s = d.hi_s.min(sc - 1);
                    d.candidates.insert(((sc - 1) as u128) & d.mask);
                }
                SymBinaryOp::SLe => {
                    d.hi_s = d.hi_s.min(sc);
                    d.candidates.insert(c);
                }
                SymBinaryOp::SGt => {
                    if sc == i128::MAX {
                        return false;
                    }
                    d.lo_s = d.lo_s.max(sc + 1);
                    d.candidates.insert(((sc + 1) as u128) & d.mask);
                }
                SymBinaryOp::SGe => {
                    d.lo_s = d.lo_s.max(sc);
                    d.candidates.insert(c);
                }
                _ => {}
            }
            d.is_consistent()
        }
        _ => true,
    }
}

/// Extract simple 2-variable linear equalities `(op, a, b, k, bits)` for coupled substitution.
fn collect_coupled_eqs(
    arena: &SymArena,
    flat: &[SymExprId],
) -> Vec<(SymBinaryOp, String, String, u128, u16)> {
    let mut eqs = Vec::new();
    for &cid in flat {
        let SymExpr::Binary {
            op: SymBinaryOp::Eq,
            lhs,
            rhs,
            ..
        } = arena.get(cid)
        else {
            continue;
        };
        let (expr, k) = match (arena.as_const(*lhs), arena.as_const(*rhs)) {
            (None, Some((_, c))) => (*lhs, c),
            (Some((_, c)), None) => (*rhs, c),
            _ => continue,
        };
        if let SymExpr::Binary {
            op,
            bits,
            lhs: a,
            rhs: b,
        } = arena.get(expr)
            && matches!(
                op,
                SymBinaryOp::Add | SymBinaryOp::Sub | SymBinaryOp::BitXor
            )
            && let (SymExpr::Var { name: na, .. }, SymExpr::Var { name: nb, .. }) =
                (arena.get(*a), arena.get(*b))
            && na != nb
        {
            eqs.push((*op, na.clone(), nb.clone(), k, *bits));
        }
    }
    eqs
}

fn solve_coupled_partner(op: SymBinaryOp, a_val: u128, k: u128, bits: u16) -> u128 {
    let m = bit_mask(bits);
    match op {
        SymBinaryOp::Add => k.wrapping_sub(a_val) & m,
        SymBinaryOp::Sub => a_val.wrapping_sub(k) & m,
        SymBinaryOp::BitXor => (k ^ a_val) & m,
        _ => 0,
    }
}

fn propagate_coupled(
    eqs: &[(SymBinaryOp, String, String, u128, u16)],
    domains: &mut BTreeMap<String, VarDomain>,
) -> bool {
    for (op, a, b, k, bits) in eqs {
        let m = bit_mask(*bits);
        if let Some(va) = domains.get(a).and_then(VarDomain::fixed) {
            let vb = solve_coupled_partner(*op, va, *k, *bits);
            if !domains.get_mut(b).is_none_or(|d| d.set_eq(vb)) {
                return false;
            }
        } else if let Some(vb) = domains.get(b).and_then(VarDomain::fixed) {
            let va = match op {
                SymBinaryOp::Add => k.wrapping_sub(vb) & m,
                SymBinaryOp::Sub => k.wrapping_add(vb) & m,
                SymBinaryOp::BitXor => (k ^ vb) & m,
                _ => continue,
            };
            if !domains.get_mut(a).is_none_or(|d| d.set_eq(va)) {
                return false;
            }
        }
    }
    true
}

fn collect_vars_checked(
    arena: &SymArena,
    roots: &[SymExprId],
) -> Result<BTreeMap<String, u16>, String> {
    let mut visited: BTreeSet<SymExprId> = BTreeSet::new();
    let mut stack: Vec<SymExprId> = roots.to_vec();
    let mut vars: BTreeMap<String, u16> = BTreeMap::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match arena.get(id) {
            SymExpr::Var { name, bits, .. } => {
                let w = (*bits).clamp(1, 128);
                if let Some(&prev) = vars.get(name) {
                    if prev != w {
                        return Err(format!(
                            "variable `{name}` used with conflicting widths {prev} and {w}"
                        ));
                    }
                } else {
                    let _prev = vars.insert(name.clone(), w);
                }
            }
            other => other.for_each_child(|c| stack.push(c)),
        }
    }
    Ok(vars)
}

impl SymSolver for PureRustBvSolver {
    fn check_sat(
        &self,
        arena: &SymArena,
        constraints: &[SymExprId],
        _timeout_ms: u64,
    ) -> SolverResult {
        let flat = flatten_conjunction(arena, constraints);
        if flat.is_empty() {
            return SolverResult::Sat(BTreeMap::new());
        }
        if arena.has_array_nodes(&flat) {
            return SolverResult::Unknown(
                "QF_ABV array nodes require an array-capable SMT solver".to_string(),
            );
        }
        let vars = match collect_vars_checked(arena, &flat) {
            Ok(v) => v,
            Err(reason) => return SolverResult::Unknown(reason),
        };
        if vars.is_empty() {
            let empty = BTreeMap::new();
            return if arena.verify_model(&flat, &empty) {
                SolverResult::Sat(empty)
            } else {
                SolverResult::Unsat
            };
        }

        let mut domains: BTreeMap<String, VarDomain> = vars
            .iter()
            .map(|(name, &bits)| (name.clone(), VarDomain::new(bits)))
            .collect();
        let coupled = collect_coupled_eqs(arena, &flat);

        // Iteratively propagate sound algebraic and interval constraints.
        for _round in 0..8 {
            for &cid in &flat {
                if !propagate_constraint(arena, cid, &mut domains) {
                    return SolverResult::Unsat;
                }
            }
            if !propagate_coupled(&coupled, &mut domains) {
                return SolverResult::Unsat;
            }
        }

        // Fast-path: check if every variable is fixed.
        let mut model: BTreeMap<String, u128> = BTreeMap::new();
        let mut all_fixed = true;
        for (name, d) in &domains {
            if let Some(v) = d.fixed() {
                model.insert(name.clone(), v);
            } else {
                all_fixed = false;
                model.insert(name.clone(), d.known_ones.clamp(d.lo_u, d.hi_u));
            }
        }
        if arena.verify_model(&flat, &model) {
            return SolverResult::Sat(model);
        }
        if all_fixed {
            return SolverResult::Unsat;
        }

        // Small single-variable exact enumeration.
        if vars.len() == 1
            && let Some((name, d)) = domains.iter().next()
            && d.hi_u - d.lo_u <= 4_096
        {
            for v in d.lo_u..=d.hi_u {
                if !d.contains(v) {
                    continue;
                }
                model.insert(name.clone(), v);
                if arena.verify_model(&flat, &model) {
                    return SolverResult::Sat(model);
                }
            }
            return SolverResult::Unsat;
        }

        // Small 2-variable exact enumeration (<= 6 bits each).
        if vars.len() == 2 {
            let mut it = domains.iter();
            if let (Some((n1, d1)), Some((n2, d2))) = (it.next(), it.next())
                && d1.bits <= 6
                && d2.bits <= 6
            {
                for v1 in d1.lo_u..=d1.hi_u {
                    if !d1.contains(v1) {
                        continue;
                    }
                    model.insert(n1.clone(), v1);
                    for v2 in d2.lo_u..=d2.hi_u {
                        if !d2.contains(v2) {
                            continue;
                        }
                        model.insert(n2.clone(), v2);
                        if arena.verify_model(&flat, &model) {
                            return SolverResult::Sat(model);
                        }
                    }
                }
                return SolverResult::Unsat;
            }
        }

        // Bit-blast and solve with the bounded two-watched-literal CDCL SAT solver.
        let hints: BTreeMap<String, BlastDomainHint> = domains
            .iter()
            .map(|(name, d)| {
                (
                    name.clone(),
                    BlastDomainHint {
                        bits: d.bits,
                        known_ones: d.known_ones,
                        known_zeros: d.known_zeros,
                        lo_u: d.lo_u,
                        hi_u: d.hi_u,
                        forbidden: d.forbidden.iter().copied().collect(),
                    },
                )
            })
            .collect();
        match solve_bitblasted(arena, &flat, &hints, self.sat_budget) {
            BitBlastOutcome::Sat(sat_model) if arena.verify_model(&flat, &sat_model) => {
                return SolverResult::Sat(sat_model);
            }
            BitBlastOutcome::Unsat => return SolverResult::Unsat,
            BitBlastOutcome::Sat(_) | BitBlastOutcome::Unknown(_) => {}
        }

        // Seed deterministic boundary & candidate values.
        let var_names: Vec<String> = vars.keys().cloned().collect();
        let seeds = [0u128, 1, 2, 0xff, 0x7fff, 0x8000, u128::MAX];
        for &s in &seeds {
            for name in &var_names {
                let d = &domains[name];
                let v = (s & d.mask | d.known_ones) & !d.known_zeros & d.mask;
                model.insert(name.clone(), v);
            }
            apply_coupled_to_model(&coupled, &mut model);
            if arena.verify_model(&flat, &model) {
                return SolverResult::Sat(model);
            }
        }

        // Try collected boundary candidates paired with coupled substitution.
        let mut rng = self.seed.max(1);
        let mut best_model = model.clone();
        let mut best_score = constraint_penalty(arena, &flat, &best_model);
        for trial in 0..self.max_trials {
            if trial % 4 == 0 {
                // Fresh domain-respecting random assignment.
                for name in &var_names {
                    let d = &domains[name];
                    let val = if !d.candidates.is_empty() && splitmix64(&mut rng).is_multiple_of(3)
                    {
                        let idx = (splitmix64(&mut rng) as usize) % d.candidates.len();
                        *d.candidates.iter().nth(idx).unwrap_or(&d.lo_u)
                    } else {
                        d.pick_sample(&mut rng)
                    };
                    model.insert(name.clone(), val);
                }
            } else {
                // Mutate one non-fixed variable from `best_model` via bit-flip or +-delta.
                model.clone_from(&best_model);
                let pick = &var_names[(splitmix64(&mut rng) as usize) % var_names.len()];
                let d = &domains[pick];
                if d.fixed().is_none() {
                    let cur = model[pick];
                    let cand = match splitmix64(&mut rng) % 3 {
                        0 => {
                            let bit = (splitmix64(&mut rng) as u16) % d.bits;
                            cur ^ (1u128 << bit)
                        }
                        1 => {
                            let delta = (splitmix64(&mut rng) & 0xff) as u128 + 1;
                            if splitmix64(&mut rng) & 1 == 0 {
                                cur.wrapping_add(delta)
                            } else {
                                cur.wrapping_sub(delta)
                            }
                        }
                        _ => d.pick_sample(&mut rng),
                    };
                    let masked = ((cand | d.known_ones) & !d.known_zeros) & d.mask;
                    model.insert(pick.clone(), masked);
                }
            }
            apply_coupled_to_model(&coupled, &mut model);
            let score = constraint_penalty(arena, &flat, &model);
            if score == 0 && arena.verify_model(&flat, &model) {
                return SolverResult::Sat(model);
            }
            if score < best_score {
                best_score = score;
                best_model.clone_from(&model);
            }
        }

        SolverResult::Unknown(format!(
            "pure-rust solver exhausted {} trials (best penalty={best_score})",
            self.max_trials
        ))
    }
}

fn apply_coupled_to_model(
    coupled: &[(SymBinaryOp, String, String, u128, u16)],
    model: &mut BTreeMap<String, u128>,
) {
    for (op, a, b, k, bits) in coupled {
        if let Some(&va) = model.get(a) {
            let vb = solve_coupled_partner(*op, va, *k, *bits);
            model.insert(b.clone(), vb);
        }
    }
}

fn constraint_penalty(
    arena: &SymArena,
    flat: &[SymExprId],
    model: &BTreeMap<String, u128>,
) -> u128 {
    let mut total = 0u128;
    for &cid in flat {
        if arena.eval(cid, model).is_some_and(|v| v != 0) {
            continue;
        }
        let dist = match arena.get(cid) {
            SymExpr::Binary {
                op: SymBinaryOp::Eq,
                lhs,
                rhs,
                ..
            } => {
                if let (Some(l), Some(r)) = (arena.eval(*lhs, model), arena.eval(*rhs, model)) {
                    l.abs_diff(r)
                        .min(u128::from((l ^ r).count_ones()) << 40)
                        .max(1)
                } else {
                    1 << 48
                }
            }
            SymExpr::Binary {
                op: SymBinaryOp::ULt | SymBinaryOp::ULe | SymBinaryOp::UGt | SymBinaryOp::UGe,
                lhs,
                rhs,
                ..
            } => {
                if let (Some(l), Some(r)) = (arena.eval(*lhs, model), arena.eval(*rhs, model)) {
                    l.abs_diff(r).saturating_add(1)
                } else {
                    1 << 48
                }
            }
            _ => 1 << 32,
        };
        total = total.saturating_add(dist);
    }
    total
}
