// SPDX-License-Identifier: Apache-2.0
//! Generated manifest of bundled Tier-1 Ghidra 12.2_PUBLIC SLEIGH v4 specification files.

use crate::BundledSpecFile;

/// All bundled Tier-1 SLEIGH v4 `.sla`, `.pspec`, `.cspec`, and `.ldefs` files,
/// sorted lexicographically by [`BundledSpecFile::rel_path`].
pub const SPEC_FILES: &[BundledSpecFile] = &[
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64.cspec",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64.cspec"),
        blake3_hex: "e136e34feadfffb0aaa3aadd49db344cbaeb6b007eed0a4b1d7d98ac9ac3a228",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64.ldefs",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64.ldefs"),
        blake3_hex: "e5def1b58178900bf1eedd59878818027a86e31dd52a11e087b9b66f05383609",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64.pspec",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64.pspec"),
        blake3_hex: "d736875e394c2b1f8ae3cbf61c855d51055ef1745f73763bc72e5c0676f0e7aa",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64.sla",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64.sla"),
        blake3_hex: "dd02eabca46cb5fc880bcd5c3fcb9d8f30f27421ad7a3c3abac9e6713a9ade36",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64BE.sla",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64BE.sla"),
        blake3_hex: "671ae4672908f5228a58b23eada2a1dd2eafe717c5e2809edc82928e61e50298",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64_golang.cspec",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64_golang.cspec"),
        blake3_hex: "f40d374363292f456842e6159b31bc49912e5b69f21edb25055112196ec26505",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64_ilp32.cspec",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64_ilp32.cspec"),
        blake3_hex: "9d66292f012afdae4c1355bcdacd2c69e9dd8d175e5861deae7117b23dddcdb6",
    },
    BundledSpecFile {
        rel_path: "AARCH64/data/languages/AARCH64_win.cspec",
        bytes: include_bytes!("../data/AARCH64/data/languages/AARCH64_win.cspec"),
        blake3_hex: "48246cf6cebb80ff9c6c461332873266a2a5205ef2572b2e4277e945d82f6ff2",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM.cspec",
        bytes: include_bytes!("../data/ARM/data/languages/ARM.cspec"),
        blake3_hex: "061e00b712a8903c671df2f83b8be9e6c4ef9722da8cb73b81b0eb9266681ab4",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM.ldefs",
        bytes: include_bytes!("../data/ARM/data/languages/ARM.ldefs"),
        blake3_hex: "4347c911e4aed50da8590daf77d3685e85e60e9e3996c9dfbe39537587af663e",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM7_le.sla",
        bytes: include_bytes!("../data/ARM/data/languages/ARM7_le.sla"),
        blake3_hex: "775c22905756d9ba693a61c9d981b9f458c086508b86f4e617e8d871ea53a0d7",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM8_le.sla",
        bytes: include_bytes!("../data/ARM/data/languages/ARM8_le.sla"),
        blake3_hex: "f084cc5f3845bdd5fc9b8d0c46863d846dd05081979ad06c9a4dda6d3584430a",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM8m_le.sla",
        bytes: include_bytes!("../data/ARM/data/languages/ARM8m_le.sla"),
        blake3_hex: "6fc19cb99309208f83a7d71d3a5ee45f22407495f8a7b571ae144e4589ae9175",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARMCortex.pspec",
        bytes: include_bytes!("../data/ARM/data/languages/ARMCortex.pspec"),
        blake3_hex: "241918e5f59b8c890a8dcb1cd6da4c7753400bb6d7239430019526db7534c18c",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM_apcs.cspec",
        bytes: include_bytes!("../data/ARM/data/languages/ARM_apcs.cspec"),
        blake3_hex: "d4e93fb83d7583fe2e8a640523a8864a8bd2fd3f02b0d98754ca69a067d58da3",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARM_win.cspec",
        bytes: include_bytes!("../data/ARM/data/languages/ARM_win.cspec"),
        blake3_hex: "3dd38e285fba6c1f06ac71dd0b8647a9cac4fd65356c69bc4d47690926e360be",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARMt.pspec",
        bytes: include_bytes!("../data/ARM/data/languages/ARMt.pspec"),
        blake3_hex: "eb589c39c5f0c31bfdc3c05274e5afa19d09efd81766634d4596881d7e35db2a",
    },
    BundledSpecFile {
        rel_path: "ARM/data/languages/ARMtTHUMB.pspec",
        bytes: include_bytes!("../data/ARM/data/languages/ARMtTHUMB.pspec"),
        blake3_hex: "55e3b55af72af206f052955484cdc4230a36b7b46295373f03b4a4b2a6b51302",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips.ldefs",
        bytes: include_bytes!("../data/MIPS/data/languages/mips.ldefs"),
        blake3_hex: "4533d0d4831fbcbbd53e0fda3148bba3a1f2b257f21e26aa35c6ba00cd21200f",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32.pspec"),
        blake3_hex: "45dffc87a07dc088f696710e340203919abaad3139e52faccf31429c0b67a372",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32_16e.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32_16e.pspec"),
        blake3_hex: "5f05318e1fd81bde1444025666e4a1c5523c295ae2b17734e01da95540ce0e19",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32_eabi.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32_eabi.cspec"),
        blake3_hex: "b7d7526e28e21f6ce34fac783b00a462299899512305e459955e5497b64dde31",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32be.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32be.cspec"),
        blake3_hex: "a85318f8abc6c83b8a9da7cf390b2c20af2f903784123b89b88aae4c12b3d81f",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32be.sla",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32be.sla"),
        blake3_hex: "c01eb4a1e0690a0c07c752fcb72a2fea8ff2adbe4bd71514027269b32c094e12",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32le.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32le.cspec"),
        blake3_hex: "c6fde5647ddc4506eeb297d0ba6c7094eb5fdeae08f7ca1cd82e6891016426a9",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32le.sla",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32le.sla"),
        blake3_hex: "c15ad2696118a1fde5d44413817c44e679544dd3647f826a560c6a911cd14b57",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips32micro.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips32micro.pspec"),
        blake3_hex: "597e91a39a06b2139c986f229ba3e5af7b9a857bf4a57922ac88f8b582b98012",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64.pspec"),
        blake3_hex: "0e52c4e5e87673494657e638d8255df0cc3c481839c727e5de7a46eb61535f89",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64R6.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64R6.pspec"),
        blake3_hex: "e0c645aa7eed7bc759a28c72affeaebc65e77251a2ed56b4297c084a3aea120f",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64_16e.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64_16e.pspec"),
        blake3_hex: "35016e7ef0f3a10331968f439a202a29cd2788f803991b97a9ec333ab00c3968",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64_32_n32.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64_32_n32.cspec"),
        blake3_hex: "ae494c08b077bff19143949ed95c620e96b5bc483e74c403efacd47b72f970f9",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64_32_o32.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64_32_o32.cspec"),
        blake3_hex: "2074928249c2029418a07d52ecbe2f0ab1ad01ce52ca57fb0cd363a78eb7e75a",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64_32_o64.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64_32_o64.cspec"),
        blake3_hex: "75dcd9acc57a823cda62e44f531e1a5fe4c56b699b5197a383f0046fda25580e",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64be.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64be.cspec"),
        blake3_hex: "440ba6c32d01597c553ce56550d976c156a06ec804d4bb764b8a10340c7961fe",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64be.sla",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64be.sla"),
        blake3_hex: "c7583a15a89cf02a7b46d84063c96cfa5b15f7eacc60b9a29a2e5e4d5e6e6d70",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64le.cspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64le.cspec"),
        blake3_hex: "d24c162247fe94922a8442d8c804b2a5195f40450e1d414940aa6f96868418f2",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64le.sla",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64le.sla"),
        blake3_hex: "0800e2d9df259b11fc318544c3025cf268776c46006f9f59444b2ce09e601626",
    },
    BundledSpecFile {
        rel_path: "MIPS/data/languages/mips64micro.pspec",
        bytes: include_bytes!("../data/MIPS/data/languages/mips64micro.pspec"),
        blake3_hex: "640faea4afe637811e3aaab9fa8dd412a11f3be940998a55366106f677ede061",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/RV32.pspec",
        bytes: include_bytes!("../data/RISCV/data/languages/RV32.pspec"),
        blake3_hex: "dad60683ef364d4d2d82fce29e279124360df157726fae9b210a39c5a0395673",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/RV64.pspec",
        bytes: include_bytes!("../data/RISCV/data/languages/RV64.pspec"),
        blake3_hex: "403473a2158e1ff31070dbaca41f150032e46beea4dad0fd7a59d5db47fa1005",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/riscv.ilp32d.sla",
        bytes: include_bytes!("../data/RISCV/data/languages/riscv.ilp32d.sla"),
        blake3_hex: "9ba364aecb0f3a01fbecf6908f43fa164d8ed9b2313e23d10487addaaebd9736",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/riscv.ldefs",
        bytes: include_bytes!("../data/RISCV/data/languages/riscv.ldefs"),
        blake3_hex: "56052cc3d8bafdf83694d7cfe03a5fff3c1c7e418c7c07273dcf822d281bf88b",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/riscv.lp64d.sla",
        bytes: include_bytes!("../data/RISCV/data/languages/riscv.lp64d.sla"),
        blake3_hex: "eed8629630a37400a74cbcd71b3bdbbbd0e6214051b880b951a3b0cf5312ac00",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/riscv32-fp.cspec",
        bytes: include_bytes!("../data/RISCV/data/languages/riscv32-fp.cspec"),
        blake3_hex: "339a3f594e4639abba8d1aaea4d9bbd60058d9840c044034e1fcdb6fd8351f99",
    },
    BundledSpecFile {
        rel_path: "RISCV/data/languages/riscv64-fp.cspec",
        bytes: include_bytes!("../data/RISCV/data/languages/riscv64-fp.cspec"),
        blake3_hex: "be0697fd2e35c785f1af426b3ad25c709d49a820cf83700412a5a1382a4b4eda",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-16-real.pspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-16-real.pspec"),
        blake3_hex: "2904692724074a2c5e9a12b747a48c1e69859659ffe96e07e0cd0dfe6ad3ebfc",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-16.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-16.cspec"),
        blake3_hex: "454611e9d8f985e7d80cde777cdb66b3608eb8b7e3b470f087251bbe00bf2b37",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-16.pspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-16.pspec"),
        blake3_hex: "29b10eee4bae707cf051a5c8a7cec06ab9c7ba206e9a2f33a1d7533894221f48",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-32-golang.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-32-golang.cspec"),
        blake3_hex: "d92345fe341aa677c509ddc5f3a856591082f8fbbc9c171bffd7cfe8a0cd0e0b",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-64-compat32.pspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-64-compat32.pspec"),
        blake3_hex: "a2e129cd0dd160cb65a84d8d14acaf663dbcc2214c1ae0dba1bfbbd67fb8dea8",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-64-gcc.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-64-gcc.cspec"),
        blake3_hex: "e4e767c046df9de7da3e2335f380f0ff64d873fa927f97fa7a3ae4c6e641b691",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-64-golang.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-64-golang.cspec"),
        blake3_hex: "b28d8605aa27753f62aa52297a997656507d700c95982ee127ae9daa1f8dc228",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-64-win.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-64-win.cspec"),
        blake3_hex: "f087a8c56c3ab99ea318cb618307e5a9a83301392afca1610e99a781bd91438f",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-64.pspec",
        bytes: include_bytes!("../data/x86/data/languages/x86-64.pspec"),
        blake3_hex: "146c0a41649211421a685a0bdef1f98c72e039e67758823233568cc58d784523",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86-64.sla",
        bytes: include_bytes!("../data/x86/data/languages/x86-64.sla"),
        blake3_hex: "40c977d619a3e11d58016c61a6dd600f74a4d8e52332baa3ac0b86f89827939c",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86.ldefs",
        bytes: include_bytes!("../data/x86/data/languages/x86.ldefs"),
        blake3_hex: "2e20e88c149cb23297ebaea7569301459bb8ab1569a27f86c23e00520b864960",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86.pspec",
        bytes: include_bytes!("../data/x86/data/languages/x86.pspec"),
        blake3_hex: "b9b25c08d30ee18e300f04d8c5ff0a6b92fe74da4305023f563f594ba5b9cb83",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86.sla",
        bytes: include_bytes!("../data/x86/data/languages/x86.sla"),
        blake3_hex: "233bdf5bfae45d9ce3a9cbddab8e8976876f39933199de1e3235f12be13ef401",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86borland.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86borland.cspec"),
        blake3_hex: "ba8ddbbffc048dd06057bdcde6fd112c6975f1c9735398c0ef6ff34be3a2d010",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86delphi.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86delphi.cspec"),
        blake3_hex: "38c3c60f2afa5af4dea06337fabb50877b6d8096872b9f36f04a5ed78c22a813",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86gcc.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86gcc.cspec"),
        blake3_hex: "cb3692949d3186f013233febd559c2e048516d966e65261e7bbebe94aa97dbb8",
    },
    BundledSpecFile {
        rel_path: "x86/data/languages/x86win.cspec",
        bytes: include_bytes!("../data/x86/data/languages/x86win.cspec"),
        blake3_hex: "87dc772eadd8faff2bc27104f1f27f451a69ca35496394134154d0763f0dec69",
    },
];

/// All Ghidra language IDs backed by the 13 bundled Tier-1 `.sla` v4 files,
/// sorted lexicographically.
pub(crate) const TIER1_LANGUAGE_IDS: &[&str] = &[
    "AARCH64:BE:32:ilp32",
    "AARCH64:BE:64:v8A",
    "AARCH64:LE:32:ilp32",
    "AARCH64:LE:64:v8A",
    "ARM:LE:32:Cortex",
    "ARM:LE:32:v7",
    "ARM:LE:32:v8",
    "ARM:LE:32:v8-m",
    "ARM:LE:32:v8T",
    "ARM:LEBE:32:v7LEInstruction",
    "ARM:LEBE:32:v8LEInstruction",
    "MIPS:BE:32:16e",
    "MIPS:BE:32:default",
    "MIPS:BE:32:micro",
    "MIPS:BE:64:16e",
    "MIPS:BE:64:64-32R6addr",
    "MIPS:BE:64:64-32addr",
    "MIPS:BE:64:R6",
    "MIPS:BE:64:default",
    "MIPS:BE:64:micro",
    "MIPS:BE:64:micro64-32addr",
    "MIPS:LE:32:16e",
    "MIPS:LE:32:default",
    "MIPS:LE:32:micro",
    "MIPS:LE:64:16e",
    "MIPS:LE:64:64-32R6addr",
    "MIPS:LE:64:64-32addr",
    "MIPS:LE:64:R6",
    "MIPS:LE:64:default",
    "MIPS:LE:64:micro",
    "MIPS:LE:64:micro64-32addr",
    "RISCV:LE:32:default",
    "RISCV:LE:64:default",
    "x86:LE:16:Protected Mode",
    "x86:LE:16:Real Mode",
    "x86:LE:32:System Management Mode",
    "x86:LE:32:default",
    "x86:LE:64:compat32",
    "x86:LE:64:default",
];
