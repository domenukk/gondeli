//! Persistent program entities stored inside [`crate::ProgramDb`].

use alloc::string::String;
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::id::{AddrRange, Address, FuncId, Provenance, SymbolId, TypeId};

/// Semantic classification of a [`Symbol`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SymbolKind {
    /// Entry point of a function or subroutine.
    Function,
    /// Global or static data object.
    Data,
    /// Imported external symbol (e.g., PLT/IAT/undef dynamic symbol).
    Import,
    /// Exported symbol visible outside the binary.
    Export,
    /// Local code label within a function or section.
    Label,
    /// Architecture mapping marker (e.g., ARM/AArch64 ELF `$a`, `$t`, `$d`).
    Mapping,
    /// Section or segment boundary symbol.
    Section,
    /// Unclassified symbol.
    Unknown,
}

impl fmt::Display for SymbolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Function => "function",
            Self::Data => "data",
            Self::Import => "import",
            Self::Export => "export",
            Self::Label => "label",
            Self::Mapping => "mapping",
            Self::Section => "section",
            Self::Unknown => "unknown",
        };
        f.write_str(label)
    }
}

/// Named symbol located at a qualified [`Address`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Symbol {
    /// Unique symbol identifier.
    pub id: SymbolId,
    /// Symbol name.
    pub name: String,
    /// Qualified address of the symbol.
    pub addr: Address,
    /// Size in bytes (`0` if unknown).
    pub size: u64,
    /// Semantic kind.
    pub kind: SymbolKind,
    /// Optional associated type identifier.
    pub ty: Option<TypeId>,
    /// Attribution metadata.
    pub provenance: Provenance,
}

/// Function record stored in [`crate::ProgramDb`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Function {
    /// Unique function identifier.
    pub id: FuncId,
    /// Entry point address (normalized; e.g., Thumb LSB cleared).
    pub entry: Address,
    /// Function name.
    pub name: String,
    /// Optional known byte size (may be `None` before recovery or for stripped code).
    pub size: Option<u64>,
    /// Optional prototype type identifier (typically [`crate::TypeDef::FuncProto`]).
    pub signature: Option<TypeId>,
    /// `true` if the function never returns to its caller (e.g., `exit`, `abort`).
    pub is_noreturn: bool,
    /// `true` if the function is a forwarding thunk (e.g., PLT stub).
    pub is_thunk: bool,
    /// Optional calling convention override name.
    pub calling_conv: Option<String>,
    /// Attribution metadata.
    pub provenance: Provenance,
}

impl Function {
    /// Construct a minimal [`Function`] with `size = None`, `signature = None`,
    /// `is_noreturn = false`, `is_thunk = false`, and `calling_conv = None`.
    #[must_use]
    pub fn new(
        id: FuncId,
        entry: Address,
        name: impl Into<String>,
        provenance: Provenance,
    ) -> Self {
        Self {
            id,
            entry,
            name: name.into(),
            size: None,
            signature: None,
            is_noreturn: false,
            is_thunk: false,
            calling_conv: None,
            provenance,
        }
    }

    /// Set the optional byte size.
    #[must_use]
    pub const fn with_size(mut self, size: Option<u64>) -> Self {
        self.size = size;
        self
    }

    /// Set the optional signature [`TypeId`].
    #[must_use]
    pub const fn with_signature(mut self, signature: Option<TypeId>) -> Self {
        self.signature = signature;
        self
    }

    /// Mark whether the function is `noreturn`.
    #[must_use]
    pub const fn with_noreturn(mut self, is_noreturn: bool) -> Self {
        self.is_noreturn = is_noreturn;
        self
    }

    /// Mark whether the function is a thunk.
    #[must_use]
    pub const fn with_thunk(mut self, is_thunk: bool) -> Self {
        self.is_thunk = is_thunk;
        self
    }

    /// Set the optional calling convention override.
    #[must_use]
    pub fn with_calling_conv(mut self, calling_conv: Option<String>) -> Self {
        self.calling_conv = calling_conv;
        self
    }
}

/// Key-value text annotation attached to a specific [`Address`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Annotation {
    /// Annotated address.
    pub addr: Address,
    /// Annotation namespace/key (e.g., `"comment"`, `"dwarf.line"`, `"mapping"`).
    pub key: String,
    /// Annotation body text.
    pub text: String,
    /// Attribution metadata.
    pub provenance: Provenance,
}

/// Relocation entry emitted by a binary loader.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Relocation {
    /// Address being relocated.
    pub addr: Address,
    /// Relocation width in bytes (`0` for marker/no-op relocations).
    pub size: u8,
    /// Format-specific relocation kind string (e.g., `"R_X86_64_GLOB_DAT"`).
    pub kind: String,
    /// Optional target symbol identifier.
    pub target_symbol: Option<SymbolId>,
    /// Optional resolved target address.
    pub target_addr: Option<Address>,
    /// Signed addend in bytes.
    pub addend: i64,
    /// Attribution metadata.
    pub provenance: Provenance,
}

/// Decoder context override painted across an [`AddrRange`] (e.g., ARM `$a`/`$t`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ContextPaint {
    /// Half-open range to which this context mask/value applies.
    pub range: AddrRange,
    /// Bitmask selecting which context bits are overridden.
    pub mask: [u32; 4],
    /// Bit values applied where `mask` is `1`.
    pub value: [u32; 4],
    /// Attribution metadata.
    pub provenance: Provenance,
}

/// Resolved indirect control-flow edge `(from -> to)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IndirectEdge {
    /// Source indirect branch or call instruction address.
    pub from: Address,
    /// Resolved destination address.
    pub to: Address,
    /// Attribution metadata.
    pub provenance: Provenance,
}

/// Reference attaching a named `.cspec` call-fixup snippet to a call target address.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CallFixupRef {
    /// Address of the target stub/function whose call sites should apply the fixup.
    pub target: Address,
    /// Name of the `<callfixup>` snippet in the ISA compiler specification.
    pub fixup_name: String,
    /// Attribution metadata.
    pub provenance: Provenance,
}
