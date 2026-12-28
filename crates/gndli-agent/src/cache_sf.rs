//! Single-flight decompile cache (`SingleFlightCache`) preventing thundering-herd duplicate
//! decompilations when multiple threads request the same `(RevisionId, FuncId)` concurrently.
//!
//! Uses only `std::sync::{Arc, Condvar, Mutex}` and deterministic `FastMap` (`0` `unsafe`,
//! `0` `std::collections::HashMap`). Panics or errors in the leader release the flight slot and
//! wake all waiters cleanly (errors are never cached as permanent hits).

use std::sync::{Arc, Condvar, Mutex};

use gndli_core::{FastMap, FuncId, RevisionId};
use gndli_decomp::DecompileOutput;

use crate::error::AgentError;

type FlightKey = (RevisionId, FuncId);

#[derive(Clone, Debug)]
enum SharedFlightErr {
    PolicyDenied(String),
    NotFound { kind: &'static str, id: String },
    NoIsaLoaded(String),
    NoProjectLoaded,
    InvalidArgument(String),
    Other(String),
}

impl SharedFlightErr {
    fn from_agent(err: &AgentError) -> Self {
        match err {
            AgentError::Core(gndli_core::ProgramError::PolicyDenied(msg)) => {
                Self::PolicyDenied(msg.clone())
            }
            AgentError::NotFound { kind, id } => Self::NotFound {
                kind,
                id: id.clone(),
            },
            AgentError::NoIsaLoaded(msg) => Self::NoIsaLoaded(msg.clone()),
            AgentError::NoProjectLoaded => Self::NoProjectLoaded,
            AgentError::InvalidArgument(msg) => Self::InvalidArgument(msg.clone()),
            other => Self::Other(other.to_string()),
        }
    }

    fn to_agent(&self) -> AgentError {
        match self {
            Self::PolicyDenied(msg) => {
                AgentError::Core(gndli_core::ProgramError::PolicyDenied(msg.clone()))
            }
            Self::NotFound { kind, id } => AgentError::NotFound {
                kind,
                id: id.clone(),
            },
            Self::NoIsaLoaded(msg) => AgentError::NoIsaLoaded(msg.clone()),
            Self::NoProjectLoaded => AgentError::NoProjectLoaded,
            Self::InvalidArgument(msg) => AgentError::InvalidArgument(msg.clone()),
            Self::Other(msg) => {
                AgentError::InvalidArgument(format!("single-flight decompile failed: {msg}"))
            }
        }
    }
}

#[derive(Clone, Debug)]
enum FlightState {
    Running,
    Done(Result<Arc<DecompileOutput>, SharedFlightErr>),
}

struct Flight {
    state: Mutex<FlightState>,
    ready: Condvar,
}

impl Flight {
    fn new() -> Self {
        Self {
            state: Mutex::new(FlightState::Running),
            ready: Condvar::new(),
        }
    }

    fn finish(&self, outcome: Result<Arc<DecompileOutput>, SharedFlightErr>) {
        if let Ok(mut guard) = self.state.lock() {
            *guard = FlightState::Done(outcome);
        }
        self.ready.notify_all();
    }

    fn wait(&self) -> Result<Arc<DecompileOutput>, AgentError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|e| AgentError::LockPoisoned(e.to_string()))?;
        loop {
            match &*guard {
                FlightState::Running => {
                    guard = self
                        .ready
                        .wait(guard)
                        .map_err(|e| AgentError::LockPoisoned(e.to_string()))?;
                }
                FlightState::Done(Ok(arc)) => return Ok(Arc::clone(arc)),
                FlightState::Done(Err(err)) => return Err(err.to_agent()),
            }
        }
    }
}

/// Ensures the in-flight slot is removed and waiters are woken even if the leader unwinds.
struct FlightCleanup<'a> {
    flights: &'a Mutex<FastMap<FlightKey, Arc<Flight>>>,
    key: FlightKey,
    flight: Arc<Flight>,
    completed: bool,
}

impl Drop for FlightCleanup<'_> {
    fn drop(&mut self) {
        if !self.completed {
            if let Ok(mut map) = self.flights.lock() {
                let _rem = map.remove(&self.key);
            }
            self.flight.finish(Err(SharedFlightErr::Other(
                "leader exited unexpectedly before completing".to_string(),
            )));
        }
    }
}

/// Coalesces concurrent decompilation requests for the same `(RevisionId, FuncId)`.
pub struct SingleFlightDecompileCache {
    flights: Mutex<FastMap<FlightKey, Arc<Flight>>>,
    coalesced_hits: Mutex<u64>,
}

impl std::fmt::Debug for SingleFlightDecompileCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleFlightDecompileCache")
            .finish_non_exhaustive()
    }
}

impl Default for SingleFlightDecompileCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SingleFlightDecompileCache {
    /// Create an empty [`SingleFlightDecompileCache`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            flights: Mutex::new(gndli_core::new_fast_map()),
            coalesced_hits: Mutex::new(0),
        }
    }

    /// Execute `compute` at most once among concurrent callers sharing `key`; followers
    /// block on a `Condvar` until the leader finishes and receive a cloned `Arc`.
    pub fn get_or_try_run<F>(
        &self,
        key: FlightKey,
        compute: F,
    ) -> Result<Arc<DecompileOutput>, AgentError>
    where
        F: FnOnce() -> Result<Arc<DecompileOutput>, AgentError>,
    {
        let (flight, is_leader) = {
            let mut map = self
                .flights
                .lock()
                .map_err(|e| AgentError::LockPoisoned(e.to_string()))?;
            if let Some(existing) = map.get(&key) {
                (Arc::clone(existing), false)
            } else {
                let created = Arc::new(Flight::new());
                let _prev = map.insert(key, Arc::clone(&created));
                (created, true)
            }
        };

        if !is_leader {
            if let Ok(mut cnt) = self.coalesced_hits.lock() {
                *cnt = cnt.saturating_add(1);
            }
            return flight.wait();
        }

        let mut cleanup = FlightCleanup {
            flights: &self.flights,
            key,
            flight: Arc::clone(&flight),
            completed: false,
        };
        let res = compute();
        if let Ok(mut map) = self.flights.lock() {
            let _rem = map.remove(&key);
        }
        let shared = match &res {
            Ok(arc) => Ok(Arc::clone(arc)),
            Err(err) => Err(SharedFlightErr::from_agent(err)),
        };
        flight.finish(shared);
        cleanup.completed = true;
        res
    }

    /// Return the total number of follower calls coalesced onto an active leader.
    #[must_use]
    pub fn coalesced_count(&self) -> u64 {
        self.coalesced_hits.lock().map_or(0, |g| *g)
    }

    /// Return the number of currently running in-flight computations.
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.flights.lock().map_or(0, |g| g.len())
    }
}
