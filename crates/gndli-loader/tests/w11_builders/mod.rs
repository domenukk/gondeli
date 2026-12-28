// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact synthetic binary builders shared by `w11_loader_patch` integration tests.

use gndli_loader::{pe_checksum, resign_macho_adhoc};

// ---------------------------------------------------------------------------
// Compact binary builders (ELF64, ELF32, PE32/PE32+, Mach-O 32/64)
// ---------------------------------------------------------------------------

pub(crate) fn put_u16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
pub(crate) fn put_u32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
pub(crate) fn put_u64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_u32_be(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_be_bytes());
}
pub(crate) fn push_str(tab: &mut Vec<u8>, s: &str) -> u32 {
    let off = tab.len() as u32;
    tab.extend_from_slice(s.as_bytes());
    tab.push(0);
    off
}
pub(crate) fn align_vec(v: &mut Vec<u8>, align: usize) {
    while !v.len().is_multiple_of(align) {
        v.push(0);
    }
}

pub(crate) struct ElfSecSpec {
    pub(crate) name: &'static str,
    pub(crate) sh_type: u32,
    pub(crate) sh_flags: u64,
    pub(crate) sh_addr: u64,
    pub(crate) sh_link: u32,
    pub(crate) sh_info: u32,
    pub(crate) sh_addralign: u64,
    pub(crate) sh_entsize: u64,
    pub(crate) data: Vec<u8>,
}

pub(crate) struct ElfPhdrSpec {
    pub(crate) p_type: u32,
    pub(crate) p_flags: u32,
    pub(crate) p_offset: u64,
    pub(crate) p_vaddr: u64,
    pub(crate) p_filesz: u64,
    pub(crate) p_memsz: u64,
}

pub(crate) fn build_elf64(
    e_type: u16,
    e_machine: u16,
    e_entry: u64,
    phdrs: &[ElfPhdrSpec],
    secs: &[ElfSecSpec],
) -> Vec<u8> {
    let mut shstr = vec![0u8];
    let names: Vec<u32> = secs.iter().map(|s| push_str(&mut shstr, s.name)).collect();
    let shstr_name = push_str(&mut shstr, ".shstrtab");

    let phoff = 64usize;
    let mut buf = vec![0u8; phoff + phdrs.len() * 56];
    let mut sec_offs = Vec::with_capacity(secs.len());
    for s in secs {
        let al = (s.sh_addralign.max(1)) as usize;
        align_vec(&mut buf, al);
        sec_offs.push(buf.len() as u64);
        buf.extend_from_slice(&s.data);
    }
    let shstr_off = buf.len() as u64;
    buf.extend_from_slice(&shstr);
    align_vec(&mut buf, 8);
    let shoff = buf.len() as u64;
    let shnum = 1 + secs.len() + 1;
    buf.resize(shoff as usize + shnum * 64, 0);

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    put_u16(&mut buf, 16, e_type);
    put_u16(&mut buf, 18, e_machine);
    put_u32(&mut buf, 20, 1);
    put_u64(&mut buf, 24, e_entry);
    put_u64(
        &mut buf,
        32,
        if phdrs.is_empty() { 0 } else { phoff as u64 },
    );
    put_u64(&mut buf, 40, shoff);
    put_u16(&mut buf, 52, 64);
    put_u16(&mut buf, 54, 56);
    put_u16(&mut buf, 56, phdrs.len() as u16);
    put_u16(&mut buf, 58, 64);
    put_u16(&mut buf, 60, shnum as u16);
    put_u16(&mut buf, 62, (shnum - 1) as u16);

    for (i, p) in phdrs.iter().enumerate() {
        let b = phoff + i * 56;
        put_u32(&mut buf, b, p.p_type);
        put_u32(&mut buf, b + 4, p.p_flags);
        put_u64(&mut buf, b + 8, p.p_offset);
        put_u64(&mut buf, b + 16, p.p_vaddr);
        put_u64(&mut buf, b + 24, p.p_vaddr);
        put_u64(&mut buf, b + 32, p.p_filesz);
        put_u64(&mut buf, b + 40, p.p_memsz);
        put_u64(&mut buf, b + 48, 0x1000);
    }
    for (i, s) in secs.iter().enumerate() {
        let b = shoff as usize + (i + 1) * 64;
        put_u32(&mut buf, b, names[i]);
        put_u32(&mut buf, b + 4, s.sh_type);
        put_u64(&mut buf, b + 8, s.sh_flags);
        put_u64(&mut buf, b + 16, s.sh_addr);
        put_u64(&mut buf, b + 24, sec_offs[i]);
        put_u64(&mut buf, b + 32, s.data.len() as u64);
        put_u32(&mut buf, b + 40, s.sh_link);
        put_u32(&mut buf, b + 44, s.sh_info);
        put_u64(&mut buf, b + 48, s.sh_addralign.max(1));
        put_u64(&mut buf, b + 56, s.sh_entsize);
    }
    let sb = shoff as usize + (shnum - 1) * 64;
    put_u32(&mut buf, sb, shstr_name);
    put_u32(&mut buf, sb + 4, 3); // SHT_STRTAB
    put_u64(&mut buf, sb + 24, shstr_off);
    put_u64(&mut buf, sb + 32, shstr.len() as u64);
    put_u64(&mut buf, sb + 48, 1);
    buf
}

pub(crate) fn build_elf32(
    e_type: u16,
    e_machine: u16,
    e_entry: u32,
    phdrs: &[ElfPhdrSpec],
    secs: &[ElfSecSpec],
) -> Vec<u8> {
    let mut shstr = vec![0u8];
    let names: Vec<u32> = secs.iter().map(|s| push_str(&mut shstr, s.name)).collect();
    let shstr_name = push_str(&mut shstr, ".shstrtab");

    let phoff = 52usize;
    let mut buf = vec![0u8; phoff + phdrs.len() * 32];
    let mut sec_offs = Vec::with_capacity(secs.len());
    for s in secs {
        align_vec(&mut buf, (s.sh_addralign.max(1)) as usize);
        sec_offs.push(buf.len() as u32);
        buf.extend_from_slice(&s.data);
    }
    let shstr_off = buf.len() as u32;
    buf.extend_from_slice(&shstr);
    align_vec(&mut buf, 4);
    let shoff = buf.len() as u32;
    let shnum = 1 + secs.len() + 1;
    buf.resize(shoff as usize + shnum * 40, 0);

    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 1; // ELFCLASS32
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1;
    put_u16(&mut buf, 16, e_type);
    put_u16(&mut buf, 18, e_machine);
    put_u32(&mut buf, 20, 1);
    put_u32(&mut buf, 24, e_entry);
    put_u32(
        &mut buf,
        28,
        if phdrs.is_empty() { 0 } else { phoff as u32 },
    );
    put_u32(&mut buf, 32, shoff);
    put_u16(&mut buf, 40, 52);
    put_u16(&mut buf, 42, 32);
    put_u16(&mut buf, 44, phdrs.len() as u16);
    put_u16(&mut buf, 46, 40);
    put_u16(&mut buf, 48, shnum as u16);
    put_u16(&mut buf, 50, (shnum - 1) as u16);

    for (i, p) in phdrs.iter().enumerate() {
        let b = phoff + i * 32;
        put_u32(&mut buf, b, p.p_type);
        put_u32(&mut buf, b + 4, p.p_offset as u32);
        put_u32(&mut buf, b + 8, p.p_vaddr as u32);
        put_u32(&mut buf, b + 12, p.p_vaddr as u32);
        put_u32(&mut buf, b + 16, p.p_filesz as u32);
        put_u32(&mut buf, b + 20, p.p_memsz as u32);
        put_u32(&mut buf, b + 24, p.p_flags);
        put_u32(&mut buf, b + 28, 0x1000);
    }
    for (i, s) in secs.iter().enumerate() {
        let b = shoff as usize + (i + 1) * 40;
        put_u32(&mut buf, b, names[i]);
        put_u32(&mut buf, b + 4, s.sh_type);
        put_u32(&mut buf, b + 8, s.sh_flags as u32);
        put_u32(&mut buf, b + 12, s.sh_addr as u32);
        put_u32(&mut buf, b + 16, sec_offs[i]);
        put_u32(&mut buf, b + 20, s.data.len() as u32);
        put_u32(&mut buf, b + 24, s.sh_link);
        put_u32(&mut buf, b + 28, s.sh_info);
        put_u32(&mut buf, b + 32, s.sh_addralign.max(1) as u32);
        put_u32(&mut buf, b + 36, s.sh_entsize as u32);
    }
    let sb = shoff as usize + (shnum - 1) * 40;
    put_u32(&mut buf, sb, shstr_name);
    put_u32(&mut buf, sb + 4, 3);
    put_u32(&mut buf, sb + 16, shstr_off);
    put_u32(&mut buf, sb + 20, shstr.len() as u32);
    put_u32(&mut buf, sb + 32, 1);
    buf
}

pub(crate) fn push_sym64(
    tab: &mut Vec<u8>,
    name: u32,
    bind: u8,
    typ: u8,
    shndx: u16,
    val: u64,
    size: u64,
) {
    let mut e = [0u8; 24];
    put_u32(&mut e, 0, name);
    e[4] = (bind << 4) | (typ & 0xf);
    put_u16(&mut e, 6, shndx);
    put_u64(&mut e, 8, val);
    put_u64(&mut e, 16, size);
    tab.extend_from_slice(&e);
}

pub(crate) fn push_sym32(
    tab: &mut Vec<u8>,
    name: u32,
    bind: u8,
    typ: u8,
    shndx: u16,
    val: u32,
    size: u32,
) {
    let mut e = [0u8; 16];
    put_u32(&mut e, 0, name);
    put_u32(&mut e, 4, val);
    put_u32(&mut e, 8, size);
    e[12] = (bind << 4) | (typ & 0xf);
    put_u16(&mut e, 14, shndx);
    tab.extend_from_slice(&e);
}

pub(crate) fn push_rela64(tab: &mut Vec<u8>, off: u64, sym: u32, r_type: u32, addend: i64) {
    let mut e = [0u8; 24];
    put_u64(&mut e, 0, off);
    put_u64(&mut e, 8, (u64::from(sym) << 32) | u64::from(r_type));
    put_u64(&mut e, 16, addend as u64);
    tab.extend_from_slice(&e);
}

pub(crate) fn push_rel32(tab: &mut Vec<u8>, off: u32, sym: u32, r_type: u8) {
    let mut e = [0u8; 8];
    put_u32(&mut e, 0, off);
    put_u32(&mut e, 4, (sym << 8) | u32::from(r_type));
    tab.extend_from_slice(&e);
}

pub(crate) struct PeSecSpec {
    pub(crate) name: &'static str,
    pub(crate) rva: u32,
    pub(crate) vsize: u32,
    pub(crate) chars: u32,
    pub(crate) data: Vec<u8>,
}

pub(crate) struct PeBuildSpec {
    pub(crate) is_64: bool,
    pub(crate) machine: u16,
    pub(crate) image_base: u64,
    pub(crate) entry_rva: u32,
    pub(crate) import_dir: (u32, u32),
    pub(crate) exc_dir: (u32, u32),
    pub(crate) sec_dir: (u32, u32),
    pub(crate) sections: Vec<PeSecSpec>,
}

pub(crate) fn build_pe(spec: &PeBuildSpec) -> Vec<u8> {
    let lfanew = 0x40usize;
    let opt_size = if spec.is_64 { 240usize } else { 224usize };
    let size_of_headers = 0x400usize;
    let mut buf = vec![0u8; size_of_headers];
    buf[0..2].copy_from_slice(b"MZ");
    put_u32(&mut buf, 0x3c, lfanew as u32);
    buf[lfanew..lfanew + 4].copy_from_slice(b"PE\0\0");
    put_u16(&mut buf, lfanew + 4, spec.machine);
    put_u16(&mut buf, lfanew + 6, spec.sections.len() as u16);
    put_u16(&mut buf, lfanew + 20, opt_size as u16);
    put_u16(&mut buf, lfanew + 22, 0x0002); // EXECUTABLE_IMAGE

    let opt = lfanew + 24;
    let dd_rel = if spec.is_64 {
        put_u16(&mut buf, opt, 0x020b);
        put_u64(&mut buf, opt + 24, spec.image_base);
        112usize
    } else {
        put_u16(&mut buf, opt, 0x010b);
        put_u32(&mut buf, opt + 28, spec.image_base as u32);
        96usize
    };
    put_u32(&mut buf, opt + 16, spec.entry_rva);
    put_u32(&mut buf, opt + 32, 0x1000); // SectionAlignment
    put_u32(&mut buf, opt + 36, 0x200); // FileAlignment
    put_u32(&mut buf, opt + 60, size_of_headers as u32);
    put_u32(&mut buf, opt + dd_rel - 4, 16); // NumberOfRvaAndSizes
    put_u32(&mut buf, opt + dd_rel + 8, spec.import_dir.0);
    put_u32(&mut buf, opt + dd_rel + 12, spec.import_dir.1);
    put_u32(&mut buf, opt + dd_rel + 24, spec.exc_dir.0);
    put_u32(&mut buf, opt + dd_rel + 28, spec.exc_dir.1);
    put_u32(&mut buf, opt + dd_rel + 32, spec.sec_dir.0);
    put_u32(&mut buf, opt + dd_rel + 36, spec.sec_dir.1);

    let sec_tbl = opt + opt_size;
    let mut max_end = 0x1000u32;
    for (i, s) in spec.sections.iter().enumerate() {
        let (rptr, rsize) = if s.data.is_empty() {
            (0u32, 0u32)
        } else {
            align_vec(&mut buf, 0x200);
            let p = buf.len() as u32;
            let rs = s.data.len().div_ceil(0x200) * 0x200;
            buf.extend_from_slice(&s.data);
            buf.resize(p as usize + rs, 0);
            (p, rs as u32)
        };
        let sb = sec_tbl + i * 40;
        let nb = s.name.as_bytes();
        buf[sb..sb + nb.len()].copy_from_slice(nb);
        put_u32(&mut buf, sb + 8, s.vsize);
        put_u32(&mut buf, sb + 12, s.rva);
        put_u32(&mut buf, sb + 16, rsize);
        put_u32(&mut buf, sb + 20, rptr);
        put_u32(&mut buf, sb + 36, s.chars);
        let end = (s.rva + s.vsize.max(rsize)).div_ceil(0x1000) * 0x1000;
        max_end = max_end.max(end);
    }
    put_u32(&mut buf, opt + 56, max_end);
    let cksum = pe_checksum(&buf, opt + 64);
    put_u32(&mut buf, opt + 64, cksum);
    buf
}

/// Build a thin Mach-O 64 image with `__PAGEZERO`, `__TEXT` (fileoff 0, filesize 0x1000, plenty of
/// zero header padding for injection), optional `__DATA` with BSS tail, optional
/// `LC_FUNCTION_STARTS`, and optional ad-hoc SHA-256 `LC_CODE_SIGNATURE`.
pub(crate) fn build_macho64(
    cputype: u32,
    cpusubtype: u32,
    signed_adhoc: bool,
    func_starts: Option<&[u8]>,
    with_bss_data: bool,
) -> Vec<u8> {
    let text_len = 0x1000usize;
    let data_file_len = if with_bss_data { 0x200usize } else { 0 };
    let fs_off = text_len + data_file_len;
    let fs_bytes = func_starts.unwrap_or(&[]);
    let code_limit = (fs_off + fs_bytes.len()).div_ceil(16) * 16;
    let n_slots = code_limit.div_ceil(0x1000) as u32;
    let cd_len = 44 + (n_slots as usize) * 32;
    let sig_len = if signed_adhoc { 12 + 8 + cd_len } else { 0 };
    let mut buf = vec![0u8; code_limit + sig_len];

    // Header (32 bytes, LE MH_MAGIC_64).
    put_u32(&mut buf, 0, 0xfeed_facf);
    put_u32(&mut buf, 4, cputype);
    put_u32(&mut buf, 8, cpusubtype);
    put_u32(&mut buf, 12, 2); // MH_EXECUTE

    let mut pos = 32usize;
    let mut ncmds = 0u32;

    // __PAGEZERO
    put_u32(&mut buf, pos, 0x19);
    put_u32(&mut buf, pos + 4, 72);
    buf[pos + 8..pos + 18].copy_from_slice(b"__PAGEZERO");
    put_u64(&mut buf, pos + 24, 0);
    put_u64(&mut buf, pos + 32, 0x1_0000_0000);
    pos += 72;
    ncmds += 1;

    // __TEXT (vmaddr 0x1_0000_0000, fileoff 0, filesize 0x1000, RX)
    put_u32(&mut buf, pos, 0x19);
    put_u32(&mut buf, pos + 4, 72);
    buf[pos + 8..pos + 14].copy_from_slice(b"__TEXT");
    put_u64(&mut buf, pos + 24, 0x1_0000_0000);
    put_u64(&mut buf, pos + 32, text_len as u64);
    put_u64(&mut buf, pos + 40, 0);
    put_u64(&mut buf, pos + 48, text_len as u64);
    put_u32(&mut buf, pos + 56, 5);
    put_u32(&mut buf, pos + 60, 5);
    pos += 72;
    ncmds += 1;

    if with_bss_data {
        put_u32(&mut buf, pos, 0x19);
        put_u32(&mut buf, pos + 4, 72);
        buf[pos + 8..pos + 14].copy_from_slice(b"__DATA");
        put_u64(&mut buf, pos + 24, 0x1_0000_1000);
        put_u64(&mut buf, pos + 32, 0x1000); // vmsize > filesize (BSS tail 0x200..0x1000)
        put_u64(&mut buf, pos + 40, text_len as u64);
        put_u64(&mut buf, pos + 48, data_file_len as u64);
        put_u32(&mut buf, pos + 56, 3);
        put_u32(&mut buf, pos + 60, 3);
        pos += 72;
        ncmds += 1;
    }

    if !fs_bytes.is_empty() {
        put_u32(&mut buf, pos, 0x26); // LC_FUNCTION_STARTS
        put_u32(&mut buf, pos + 4, 16);
        put_u32(&mut buf, pos + 8, fs_off as u32);
        put_u32(&mut buf, pos + 12, fs_bytes.len() as u32);
        pos += 16;
        ncmds += 1;
        buf[fs_off..fs_off + fs_bytes.len()].copy_from_slice(fs_bytes);
    }

    if signed_adhoc {
        put_u32(&mut buf, pos, 0x1d); // LC_CODE_SIGNATURE
        put_u32(&mut buf, pos + 4, 16);
        put_u32(&mut buf, pos + 8, code_limit as u32);
        put_u32(&mut buf, pos + 12, sig_len as u32);
        pos += 16;
        ncmds += 1;
        let sb = code_limit;
        put_u32_be(&mut buf, sb, 0xfade_0cc0);
        put_u32_be(&mut buf, sb + 4, sig_len as u32);
        put_u32_be(&mut buf, sb + 8, 1);
        put_u32_be(&mut buf, sb + 12, 0); // CSSLOT_CODEDIRECTORY
        put_u32_be(&mut buf, sb + 16, 20);
        let cd = sb + 20;
        put_u32_be(&mut buf, cd, 0xfade_0c02);
        put_u32_be(&mut buf, cd + 4, cd_len as u32);
        put_u32_be(&mut buf, cd + 12, 2); // CS_ADHOC
        put_u32_be(&mut buf, cd + 16, 44);
        put_u32_be(&mut buf, cd + 28, n_slots);
        put_u32_be(&mut buf, cd + 32, code_limit as u32);
        buf[cd + 36] = 32;
        buf[cd + 37] = 2; // SHA-256
        buf[cd + 39] = 12; // 4 KiB page
    }

    put_u32(&mut buf, 16, ncmds);
    put_u32(&mut buf, 20, (pos - 32) as u32);
    // Put a couple of dummy code bytes at 0x800 (leaving header padding 0x100..0x800 zero).
    buf[0x800..0x804].copy_from_slice(&[0x90, 0x90, 0x90, 0xc3]);
    if signed_adhoc {
        let w = resign_macho_adhoc(&mut buf).expect("initial resign");
        assert!(w.is_empty(), "unexpected warnings: {w:?}");
    }
    buf
}

pub(crate) fn byte_swap_fat_header(fat_be: &[u8], is_64: bool) -> Vec<u8> {
    let mut out = fat_be.to_vec();
    let n = u32::from_be_bytes([out[4], out[5], out[6], out[7]]) as usize;
    out[0..4].reverse();
    out[4..8].reverse();
    let ent = if is_64 { 32 } else { 20 };
    for i in 0..n {
        let b = 8 + i * ent;
        out[b..b + 4].reverse();
        out[b + 4..b + 8].reverse();
        if is_64 {
            out[b + 8..b + 16].reverse();
            out[b + 16..b + 24].reverse();
            out[b + 24..b + 28].reverse();
            out[b + 28..b + 32].reverse();
        } else {
            out[b + 8..b + 12].reverse();
            out[b + 12..b + 16].reverse();
            out[b + 16..b + 20].reverse();
        }
    }
    out
}

pub(crate) fn encode_uleb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}
