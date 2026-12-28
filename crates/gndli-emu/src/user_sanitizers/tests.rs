//! Unit tests for opt-in UBSan signed-overflow checks and `CxxEhBudget` suite hooks.

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::PcodeOp;

use super::{CxxEhBudget, UbKind, UbsanChecker, UserSanitizerKind, UserSanitizerSuite};
use crate::sanitizer::CodeInjector;

const RAM: AddressSpaceId = AddressSpaceId(1);
const PC: u64 = 0x4000;
const I32_BYTES: u32 = 4;
const I32_MAX_BITS: u64 = i32::MAX as u64;
const I32_MIN_BITS: u64 = 0x8000_0000;
const TWO: u64 = 2;
const THROW_PC: u64 = 0x5000;
const SECOND_THROW_PC: u64 = 0x5010;
const UNWIND_PC: u64 = 0x5020;
const ONE_THROW: u64 = 1;
const ONE_STEP: u64 = 1;
const DEPTH_ONE: usize = 1;
const DEPTH_TWO: usize = 2;

fn ubsan_suite(check_signed_overflow: bool) -> UserSanitizerSuite {
    let mut ubsan = UbsanChecker::new();
    ubsan.set_check_signed_overflow(check_signed_overflow);
    UserSanitizerSuite {
        ubsan: Some(ubsan),
        ..UserSanitizerSuite::default()
    }
}

fn ub_auxes(suite: &UserSanitizerSuite) -> Vec<u32> {
    suite.all_findings().iter().map(|f| f.aux).collect()
}

#[test]
fn signed_overflow_check_defaults_off() {
    assert!(!UbsanChecker::new().checks_signed_overflow());
    assert!(!UbsanChecker::default().checks_signed_overflow());
}

#[test]
fn i32_max_plus_one_reports_only_when_enabled() {
    let mut on = ubsan_suite(true);
    on.on_arith(
        Address::new(RAM, PC),
        PcodeOp::IntAdd,
        I32_MAX_BITS,
        1,
        I32_BYTES,
    );
    let findings = on.all_findings();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].kind, UserSanitizerKind::UndefinedBehavior);
    assert_eq!(findings[0].aux, UbKind::SignedAddOverflow as u32);
    assert_eq!(findings[0].pc, PC);

    let mut off = ubsan_suite(false);
    off.on_arith(
        Address::new(RAM, PC),
        PcodeOp::IntAdd,
        I32_MAX_BITS,
        1,
        I32_BYTES,
    );
    assert!(off.all_findings().is_empty());
}

#[test]
fn signed_sub_and_mul_report_when_enabled_and_benign_values_stay_quiet() {
    let mut suite = ubsan_suite(true);
    let addr = Address::new(RAM, PC);
    suite.on_arith(addr, PcodeOp::IntAdd, 1, 1, I32_BYTES);
    suite.on_arith(addr, PcodeOp::IntSub, 1, TWO, I32_BYTES);
    suite.on_arith(addr, PcodeOp::IntMult, TWO, TWO, I32_BYTES);
    assert!(suite.all_findings().is_empty());
    suite.on_arith(addr, PcodeOp::IntSub, I32_MIN_BITS, 1, I32_BYTES);
    suite.on_arith(addr, PcodeOp::IntMult, I32_MAX_BITS, TWO, I32_BYTES);
    assert_eq!(
        ub_auxes(&suite),
        vec![
            UbKind::SignedSubOverflow as u32,
            UbKind::SignedMulOverflow as u32,
        ]
    );
}

#[test]
fn signed_overflow_trap_on_error_arms_pending_trap() {
    let mut suite = ubsan_suite(true);
    if let Some(u) = suite.ubsan.as_mut() {
        u.set_trap_on_error(true);
    }
    suite.on_arith(
        Address::new(RAM, PC),
        PcodeOp::IntAdd,
        I32_MAX_BITS,
        1,
        I32_BYTES,
    );
    assert!(suite.take_pending_trap().is_some());
}

#[test]
fn cxx_hooks_are_noops_without_budget() {
    let mut suite = UserSanitizerSuite::default();
    assert_eq!(suite.on_cxx_throw(THROW_PC), None);
    assert_eq!(suite.on_cxx_unwind_step(UNWIND_PC), None);
    suite.on_cxx_catch();
    assert!(suite.all_findings().is_empty());
}

#[test]
fn cxx_throw_budget_violation_is_visible_in_all_findings() {
    let mut suite = UserSanitizerSuite {
        cxx_eh: Some(CxxEhBudget::new(DEPTH_TWO, ONE_THROW, ONE_STEP)),
        ..UserSanitizerSuite::default()
    };
    assert_eq!(suite.on_cxx_throw(THROW_PC), None);
    assert_eq!(suite.cxx_eh.map(|eh| eh.active_depth()), Some(1));
    suite.on_cxx_catch();
    assert_eq!(suite.cxx_eh.map(|eh| eh.active_depth()), Some(0));

    let finding = suite
        .on_cxx_throw(SECOND_THROW_PC)
        .expect("second throw exceeds max_throws");
    assert_eq!(finding.kind, UserSanitizerKind::CxxEhBudgetExceeded);
    assert_eq!(finding.pc, SECOND_THROW_PC);
    assert_eq!(suite.all_findings(), vec![finding]);
}

#[test]
fn cxx_depth_and_unwind_step_violations_are_visible_in_all_findings() {
    let mut suite = UserSanitizerSuite {
        cxx_eh: Some(CxxEhBudget::new(DEPTH_ONE, u64::MAX, ONE_STEP)),
        ..UserSanitizerSuite::default()
    };
    assert_eq!(suite.on_cxx_throw(THROW_PC), None);
    let depth = suite
        .on_cxx_throw(SECOND_THROW_PC)
        .expect("nested throw exceeds max_depth");
    assert_eq!(suite.on_cxx_unwind_step(UNWIND_PC), None);
    let step = suite
        .on_cxx_unwind_step(UNWIND_PC)
        .expect("second unwind step exceeds max_steps");
    let all = suite.all_findings();
    assert_eq!(all.len(), 2);
    assert!(all.contains(&depth));
    assert!(all.contains(&step));
    assert!(
        all.iter()
            .all(|f| f.kind == UserSanitizerKind::CxxEhBudgetExceeded)
    );
}
