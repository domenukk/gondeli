//! Deduplicated commutative union label DAG backing [`crate::shadow::ShadowState`].

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};
use serde::{Deserialize, Serialize};

use crate::error::EmuError;

/// Maximum number of deduplicated shadow label nodes stored in [`ShadowLabelDag`].
pub const MAX_SHADOW_LABELS: usize = 1_048_576;

/// Single node inside [`ShadowLabelDag`].
///
/// Label `0` is reserved for untainted data and is never stored in the table; a stored node
/// at index `i` represents label `i + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShadowLabelNode {
    /// Fresh input/source label (`source_id` is caller-defined metadata).
    Leaf {
        /// Optional caller-assigned source identifier.
        source_id: u32,
    },
    /// Commutative deduplicated merge of two strictly positive, distinct labels (`left < right`).
    Union {
        /// Smaller child label.
        left: u32,
        /// Larger child label.
        right: u32,
    },
}

/// Deduplicated label DAG (`(left: u32, right: u32) -> label: u32`) capped at [`MAX_SHADOW_LABELS`].
#[derive(Clone, Debug)]
pub struct ShadowLabelDag {
    pub(crate) nodes: Vec<ShadowLabelNode>,
    pub(crate) dedup: FastMap<(u32, u32), u32>,
    pub(crate) max_labels: usize,
}

impl Default for ShadowLabelDag {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowLabelDag {
    /// Create an empty DAG capped at [`MAX_SHADOW_LABELS`] (`1_048_576`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity_limit(MAX_SHADOW_LABELS)
    }

    /// Create an empty DAG with a custom cap clamped to `1..=MAX_SHADOW_LABELS`.
    #[must_use]
    pub fn with_capacity_limit(max_labels: usize) -> Self {
        Self {
            nodes: Vec::new(),
            dedup: new_fast_map(),
            max_labels: max_labels.clamp(1, MAX_SHADOW_LABELS),
        }
    }

    /// Return the number of allocated non-zero labels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` when no labels have been allocated.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the configured maximum number of labels.
    #[must_use]
    pub const fn max_labels(&self) -> usize {
        self.max_labels
    }

    /// Return `true` when the DAG has reached its configured label cap.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.nodes.len() >= self.max_labels
    }

    /// Clear all stored labels and deduplication entries.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.dedup.clear();
    }

    /// Allocate a fresh distinct leaf label (`>= 1`).
    pub fn alloc_leaf(&mut self, source_id: u32) -> Result<u32, EmuError> {
        if self.nodes.len() >= self.max_labels {
            return Err(EmuError::InvalidConfig(format!(
                "shadow label DAG exhausted (max {} labels)",
                self.max_labels
            )));
        }
        self.nodes.push(ShadowLabelNode::Leaf { source_id });
        Ok(self.nodes.len() as u32)
    }

    /// Return the deduplicated union of labels `a` and `b` (`0` is the identity element).
    pub fn union(&mut self, a: u32, b: u32) -> Result<u32, EmuError> {
        if a == 0 {
            return Ok(b);
        }
        if b == 0 || a == b {
            return Ok(a);
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&existing) = self.dedup.get(&key) {
            return Ok(existing);
        }
        if self.nodes.len() >= self.max_labels {
            return Err(EmuError::InvalidConfig(format!(
                "shadow label DAG exhausted (max {} labels)",
                self.max_labels
            )));
        }
        self.nodes.push(ShadowLabelNode::Union {
            left: key.0,
            right: key.1,
        });
        let label = self.nodes.len() as u32;
        self.dedup.insert(key, label);
        Ok(label)
    }

    /// Inspect the node backing `label` (`None` for `0` or out-of-range labels).
    #[must_use]
    pub fn get(&self, label: u32) -> Option<ShadowLabelNode> {
        let idx = label.checked_sub(1)? as usize;
        self.nodes.get(idx).copied()
    }

    /// Return `true` if `target` (leaf or intermediate) is reachable from `root`.
    #[must_use]
    pub fn contains(&self, root: u32, target: u32) -> bool {
        if root == 0 || target == 0 {
            return false;
        }
        if root == target {
            return true;
        }
        let mut stack = vec![root];
        let mut visited: FastSet<u32> = new_fast_set();
        while let Some(cur) = stack.pop() {
            if cur == target {
                return true;
            }
            if !visited.insert(cur) {
                continue;
            }
            if let Some(ShadowLabelNode::Union { left, right }) = self.get(cur) {
                stack.push(left);
                stack.push(right);
            }
        }
        false
    }
}
