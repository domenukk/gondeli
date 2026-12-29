// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integration tests for Wave-14B two-stage MMUs, RISC-V H-extension, AMD SVM nested paging,
//! `SysSanitizerSuite` (`KASAN`/`KMSAN`/`KTSAN`/`kmemleak`), and `DomainSlotTable` switching.

#![forbid(unsafe_code)]

mod mmu_hv;
mod san_domain;
