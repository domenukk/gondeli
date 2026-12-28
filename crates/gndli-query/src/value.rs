//! Deterministic scalar [`Atom`] values and [`Tuple`] rows for `GNDQL` relations.

use core::cmp::Ordering;
use core::fmt;

use gndli_core::{Address, DEFAULT_RAM_SPACE};
use serde::{Deserialize, Serialize};

/// A single ordered, typed value stored inside a `GNDQL` [`Tuple`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Atom {
    /// Signed 128-bit integer literal.
    Int(i128),
    /// Unsigned 128-bit integer literal.
    Uint(u128),
    /// UTF-8 string literal.
    Str(String),
    /// Space-qualified program address.
    Addr(Address),
    /// Boolean truth value.
    Bool(bool),
}

/// Ordered sequence of [`Atom`]s forming one row in a `GNDQL` relation.
pub type Tuple = Vec<Atom>;

impl Atom {
    /// Convert any integer-like atom into `i128` if it fits.
    #[must_use]
    pub fn as_i128(&self) -> Option<i128> {
        match self {
            Self::Int(v) => Some(*v),
            // HYGIENE: u128 values exceeding i128::MAX intentionally return None
            Self::Uint(v) => i128::try_from(*v).ok(),
            Self::Addr(a) => Some(i128::from(a.offset)),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    /// Convert any non-negative integer-like atom into `u128` if it fits.
    #[must_use]
    pub fn as_u128(&self) -> Option<u128> {
        match self {
            Self::Uint(v) => Some(*v),
            // HYGIENE: negative i128 values intentionally return None
            Self::Int(v) => u128::try_from(*v).ok(),
            Self::Addr(a) => Some(u128::from(a.offset)),
            Self::Bool(_) | Self::Str(_) => None,
        }
    }

    /// Borrow the inner string slice if this atom is [`Atom::Str`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Return the inner [`Address`] if this atom is [`Atom::Addr`].
    #[must_use]
    pub const fn as_addr(&self) -> Option<Address> {
        match self {
            Self::Addr(a) => Some(*a),
            _ => None,
        }
    }

    /// Return the inner `bool` if this atom is [`Atom::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Compare two atoms with natural signed/unsigned integer equivalence so queries can
    /// compare `Int(5)` against `Uint(5)` without spurious mismatches.
    #[must_use]
    pub fn value_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Some(a.cmp(b)),
            (Self::Uint(a), Self::Uint(b)) => Some(a.cmp(b)),
            (Self::Int(a), Self::Uint(b)) => Some(cmp_i128_u128(*a, *b)),
            (Self::Uint(a), Self::Int(b)) => Some(cmp_i128_u128(*b, *a).reverse()),
            (Self::Str(a), Self::Str(b)) => Some(a.cmp(b)),
            (Self::Addr(a), Self::Addr(b)) => Some(a.cmp(b)),
            (Self::Addr(a), Self::Uint(b)) if a.space == DEFAULT_RAM_SPACE => {
                Some(u128::from(a.offset).cmp(b))
            }
            (Self::Uint(a), Self::Addr(b)) if b.space == DEFAULT_RAM_SPACE => {
                Some(a.cmp(&u128::from(b.offset)))
            }
            (Self::Addr(a), Self::Int(b)) if a.space == DEFAULT_RAM_SPACE => {
                Some(cmp_i128_u128(*b, u128::from(a.offset)).reverse())
            }
            (Self::Int(a), Self::Addr(b)) if b.space == DEFAULT_RAM_SPACE => {
                Some(cmp_i128_u128(*a, u128::from(b.offset)))
            }
            (Self::Bool(a), Self::Bool(b)) => Some(a.cmp(b)),
            _ => None,
        }
    }

    /// Return `true` when two atoms are equal under [`Self::value_cmp`].
    #[must_use]
    pub fn value_eq(&self, other: &Self) -> bool {
        self.value_cmp(other) == Some(Ordering::Equal)
    }

    /// Return the integer/numeric value normalized for cross-variant equality joins (`Int`/`Uint`).
    #[must_use]
    pub fn canonical_join_key(&self) -> Self {
        match self {
            Self::Int(v) if *v >= 0 => Self::Uint(*v as u128),
            Self::Addr(a) if a.space == DEFAULT_RAM_SPACE => Self::Uint(u128::from(a.offset)),
            other => other.clone(),
        }
    }
}

const fn cmp_i128_u128(a: i128, b: u128) -> Ordering {
    if a < 0 {
        Ordering::Less
    } else {
        let au = a as u128;
        if au < b {
            Ordering::Less
        } else if au > b {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }
}

impl From<i64> for Atom {
    fn from(value: i64) -> Self {
        Self::Int(i128::from(value))
    }
}

impl From<i128> for Atom {
    fn from(value: i128) -> Self {
        Self::Int(value)
    }
}

impl From<u32> for Atom {
    fn from(value: u32) -> Self {
        Self::Uint(u128::from(value))
    }
}

impl From<u64> for Atom {
    fn from(value: u64) -> Self {
        Self::Uint(u128::from(value))
    }
}

impl From<usize> for Atom {
    fn from(value: usize) -> Self {
        Self::Uint(value as u128)
    }
}

impl From<u128> for Atom {
    fn from(value: u128) -> Self {
        Self::Uint(value)
    }
}

impl From<String> for Atom {
    fn from(value: String) -> Self {
        Self::Str(value)
    }
}

impl From<&str> for Atom {
    fn from(value: &str) -> Self {
        Self::Str(value.to_string())
    }
}

impl From<Address> for Atom {
    fn from(value: Address) -> Self {
        Self::Addr(value)
    }
}

impl From<bool> for Atom {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl fmt::Display for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Uint(v) => write!(f, "{v}"),
            Self::Str(s) => write!(f, "{s:?}"),
            Self::Addr(a) => write!(f, "{a}"),
            Self::Bool(b) => write!(f, "{b}"),
        }
    }
}
