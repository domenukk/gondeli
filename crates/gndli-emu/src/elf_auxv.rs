//! Re-export of the canonical [`gndli_core::elf_auxv::ElfAuxvInfo`] ELF32/ELF64
//! program-header parser used for Linux `auxv` population.
//!
//! The implementation lives in `gndli-core` (`#![no_std]` + `alloc`) so `gndli-emu` and
//! `gndli-loader` share a single bounds-checked parser.

pub use gndli_core::elf_auxv::{AuxvPair, ElfAuxvInfo, ElfProgramHeader};
