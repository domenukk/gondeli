//! Minimal ELF32/ELF64 little-endian executable-section extractor for `gndli-sleigh` tests.

pub struct ElfSlice {
    pub va: u64,
    pub bytes: Vec<u8>,
}

pub fn extract_elf_text(bytes: &[u8], all_exec: bool) -> Vec<ElfSlice> {
    if bytes.len() < 64 || !bytes.starts_with(b"\x7fELF") || bytes[5] != 1 {
        return Vec::new();
    }
    let is_64 = bytes[4] == 2;
    let r16 = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
    let r32 = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    let r64 = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().expect("8"));
    let (shoff, shent, shnum, shstrndx) = if is_64 {
        (
            r64(40) as usize,
            usize::from(r16(58)),
            usize::from(r16(60)),
            usize::from(r16(62)),
        )
    } else {
        (
            r32(32) as usize,
            usize::from(r16(46)),
            usize::from(r16(48)),
            usize::from(r16(50)),
        )
    };
    let min_ent = if is_64 { 64 } else { 40 };
    if shoff == 0 || shent < min_ent || shstrndx >= shnum {
        return Vec::new();
    }
    let shstr_hdr = shoff + shstrndx * shent;
    if shstr_hdr + shent > bytes.len() {
        return Vec::new();
    }
    let (shstr_off, shstr_sz) = if is_64 {
        (r64(shstr_hdr + 24) as usize, r64(shstr_hdr + 32) as usize)
    } else {
        (r32(shstr_hdr + 16) as usize, r32(shstr_hdr + 20) as usize)
    };
    if shstr_off + shstr_sz > bytes.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..shnum {
        let off = shoff + i * shent;
        if off + shent > bytes.len() {
            break;
        }
        let name_off = r32(off) as usize;
        if name_off >= shstr_sz {
            continue;
        }
        let (flags, va, foff, size) = if is_64 {
            (
                r64(off + 8),
                r64(off + 16),
                r64(off + 24) as usize,
                r64(off + 32) as usize,
            )
        } else {
            (
                u64::from(r32(off + 8)),
                u64::from(r32(off + 12)),
                r32(off + 16) as usize,
                r32(off + 20) as usize,
            )
        };
        if size == 0 || foff + size > bytes.len() {
            continue;
        }
        let end = bytes[shstr_off + name_off..shstr_off + shstr_sz]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(0);
        let name = &bytes[shstr_off + name_off..shstr_off + name_off + end];
        if (all_exec && (flags & 4) != 0) || (!all_exec && name == b".text") {
            out.push(ElfSlice {
                va,
                bytes: bytes[foff..foff + size].to_vec(),
            });
        }
    }
    out
}
