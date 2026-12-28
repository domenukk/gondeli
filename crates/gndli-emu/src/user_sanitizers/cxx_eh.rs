//! C++ exception-handling unwind budget ([`CxxEhBudget`]) for [`super::UserSanitizerSuite`].

use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_MAX_CXX_EH_DEPTH, DEFAULT_MAX_CXX_EH_STEPS, DEFAULT_MAX_CXX_EH_THROWS,
    UserSanitizerFinding, UserSanitizerKind,
};

/// Deterministic budget limiting C++ exception unwinding frames, throws, and landing-pad steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CxxEhBudget {
    /// Maximum nested active exception/unwind frame depth.
    pub max_depth: usize,
    /// Maximum cumulative `throw` entries.
    pub max_throws: u64,
    /// Maximum cumulative unwind/landing-pad dispatch steps.
    pub max_steps: u64,
    active_depth: usize,
    throws: u64,
    steps: u64,
    #[serde(default)]
    exceeded_throw_pc: Option<u64>,
    #[serde(default)]
    exceeded_depth_pc: Option<u64>,
    #[serde(default)]
    exceeded_step_pc: Option<u64>,
}

impl Default for CxxEhBudget {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_CXX_EH_DEPTH,
            DEFAULT_MAX_CXX_EH_THROWS,
            DEFAULT_MAX_CXX_EH_STEPS,
        )
    }
}

impl CxxEhBudget {
    /// Create a new C++ EH budget with explicit caps.
    #[must_use]
    pub const fn new(max_depth: usize, max_throws: u64, max_steps: u64) -> Self {
        Self {
            max_depth,
            max_throws,
            max_steps,
            active_depth: 0,
            throws: 0,
            steps: 0,
            exceeded_throw_pc: None,
            exceeded_depth_pc: None,
            exceeded_step_pc: None,
        }
    }

    /// Return current nested unwind depth.
    #[must_use]
    pub const fn active_depth(&self) -> usize {
        self.active_depth
    }

    /// Return cumulative throws observed.
    #[must_use]
    pub const fn throws(&self) -> u64 {
        self.throws
    }

    /// Return cumulative unwind steps observed.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Reset dynamic counters and recorded violations while preserving configured caps.
    pub fn reset(&mut self) {
        self.active_depth = 0;
        self.throws = 0;
        self.steps = 0;
        self.clear_findings();
    }

    /// Clear recorded budget-exceeded findings without resetting counters.
    pub fn clear_findings(&mut self) {
        self.exceeded_throw_pc = None;
        self.exceeded_depth_pc = None;
        self.exceeded_step_pc = None;
    }

    /// Record the first violating PC for a `CxxEhBudgetExceeded` finding (`aux` `1`/`2`/`3`).
    pub fn record_violation(&mut self, finding: &UserSanitizerFinding) {
        if finding.kind != UserSanitizerKind::CxxEhBudgetExceeded {
            return;
        }
        match finding.aux {
            1 => {
                self.exceeded_throw_pc.get_or_insert(finding.pc);
            }
            2 => {
                self.exceeded_depth_pc.get_or_insert(finding.pc);
            }
            3 => {
                self.exceeded_step_pc.get_or_insert(finding.pc);
            }
            _ => {}
        }
    }

    /// Return deterministically ordered findings for each budget limit exceeded since the last
    /// [`Self::reset`] or [`Self::clear_findings`].
    #[must_use]
    pub fn findings(&self) -> Vec<UserSanitizerFinding> {
        let mut out = Vec::new();
        if let Some(pc) = self.exceeded_throw_pc {
            out.push(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 1,
                detail: format!("C++ EH throw budget exceeded ({})", self.max_throws),
            });
        }
        if let Some(pc) = self.exceeded_depth_pc {
            out.push(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 2,
                detail: format!("C++ EH unwind depth exceeded ({})", self.max_depth),
            });
        }
        if let Some(pc) = self.exceeded_step_pc {
            out.push(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 3,
                detail: format!("C++ EH unwind step budget exceeded ({})", self.max_steps),
            });
        }
        out
    }

    /// Record entry into `__cxa_throw`, returning `Err` if `max_throws` or `max_depth` is exceeded.
    pub fn enter_throw(&mut self, pc: u64) -> Result<(), UserSanitizerFinding> {
        if self.throws >= self.max_throws {
            self.exceeded_throw_pc.get_or_insert(pc);
            return Err(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 1,
                detail: format!("C++ EH throw budget exceeded ({})", self.max_throws),
            });
        }
        if self.active_depth >= self.max_depth {
            self.exceeded_depth_pc.get_or_insert(pc);
            return Err(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 2,
                detail: format!("C++ EH unwind depth exceeded ({})", self.max_depth),
            });
        }
        self.throws += 1;
        self.active_depth += 1;
        Ok(())
    }

    /// Record one unwind frame / landing-pad step, returning `Err` if `max_steps` is exceeded.
    pub fn step_unwind(&mut self, pc: u64) -> Result<(), UserSanitizerFinding> {
        if self.steps >= self.max_steps {
            self.exceeded_step_pc.get_or_insert(pc);
            return Err(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 3,
                detail: format!("C++ EH unwind step budget exceeded ({})", self.max_steps),
            });
        }
        self.steps += 1;
        Ok(())
    }

    /// Record completion of a `catch` handler (`__cxa_end_catch`), decrementing active depth.
    pub fn enter_catch(&mut self) {
        self.active_depth = self.active_depth.saturating_sub(1);
    }
}
