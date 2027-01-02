//! Clean-room Lattice ECP5 bitstream parser and Slave-SPI (SSPI) configuration state machine.
//!
//! Implements the public ECP5 bitstream framing, CRC-16/BUYPASS verification (polynomial `0x8005`,
//! initial value `0x0000`), dictionary/RLE frame decompression (`LSC_PROG_INCR_CMP`), raw frame
//! loading (`LSC_PROG_INCR_RTI`), EBR initialization blocks (`LSC_EBR_WRITE`), and SSPI
//! configuration commands.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::FpgaError;

/// CRC-16/BUYPASS generator polynomial (`x^16 + x^15 + x^2 + 1`).
pub const ECP5_CRC16_POLY: u16 = 0x8005;
/// 4-byte ECP5 uncompressed/compressed bitstream synchronization preamble.
pub const ECP5_PREAMBLE: [u8; 4] = [0xFF, 0xFF, 0xBD, 0xB3];

/// Bitstream command: write 8-byte compression dictionary.
pub const CMD_LSC_WRITE_COMP_DIC: u8 = 0x02;
/// Bitstream command: program control register 0.
pub const CMD_LSC_PROG_CNTRL0: u8 = 0x22;
/// Bitstream command: reset running CRC-16 register to `0x0000`.
pub const CMD_LSC_RESET_CRC: u8 = 0x3B;
/// Bitstream command: reset frame address counter to zero.
pub const CMD_LSC_INIT_ADDRESS: u8 = 0x46;
/// Bitstream command: assert DONE configuration bit.
pub const CMD_ISC_PROGRAM_DONE: u8 = 0x5E;
/// Bitstream command: program incremental uncompressed frames.
pub const CMD_LSC_PROG_INCR_RTI: u8 = 0x82;
/// Bitstream command: program SED CRC register.
pub const CMD_LSC_PROG_SED_CRC: u8 = 0xA2;
/// Bitstream command: write 9-bit-word EBR initialization groups.
pub const CMD_LSC_EBR_WRITE: u8 = 0xB2;
/// Bitstream command: program incremental compressed frames.
pub const CMD_LSC_PROG_INCR_CMP: u8 = 0xB8;
/// Bitstream command: program 32-bit USERCODE register.
pub const CMD_ISC_PROGRAM_USERCODE: u8 = 0xC2;
/// Bitstream command: verify 32-bit JTAG/device IDCODE.
pub const CMD_VERIFY_ID: u8 = 0xE2;
/// Bitstream command: set EBR initialization address.
pub const CMD_LSC_EBR_ADDRESS: u8 = 0xF6;
/// Bitstream command: single-byte no-op / dummy pad byte.
pub const CMD_NOOP: u8 = 0xFF;

const CMD_FLAG_CRC_CHECK: u8 = 0x80;
const CMD_FLAG_DUMMY_MASK: u8 = 0x0F;
const COMP_DICT_LEN: usize = 8;
const EBR_GROUP_BYTES: usize = 9;
const COMP_FRAME_ALIGN_BYTES: usize = 8;
const MAX_BITSTREAM_FRAME_BYTES: usize = 64 * 1024 * 1024;

const ID_LFE5U_12F: u32 = 0x2111_1043;
const ID_LFE5U_25F: u32 = 0x4111_1043;
const ID_LFE5U_45F: u32 = 0x4111_2043;
const ID_LFE5U_85F: u32 = 0x4111_3043;
const ID_LFE5UM_25F: u32 = 0x0111_1043;
const ID_LFE5UM_45F: u32 = 0x0111_2043;
const ID_LFE5UM_85F: u32 = 0x0111_3043;
const ID_LFE5UM5G_25F: u32 = 0x8111_1043;
const ID_LFE5UM5G_45F: u32 = 0x8111_2043;
const ID_LFE5UM5G_85F: u32 = 0x8111_3043;

/// Recognized Lattice ECP5 JTAG / bitstream device IDCODEs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Ecp5DeviceId {
    /// LFE5U-12F (`0x2111_1043`).
    Lfe5u12f,
    /// LFE5U-25F (`0x4111_1043`).
    Lfe5u25f,
    /// LFE5U-45F (`0x4111_2043`).
    Lfe5u45f,
    /// LFE5U-85F (`0x4111_3043`).
    Lfe5u85f,
    /// LFE5UM-25F (`0x0111_1043`).
    Lfe5um25f,
    /// LFE5UM-45F (`0x0111_2043`).
    Lfe5um45f,
    /// LFE5UM-85F (`0x0111_3043`).
    Lfe5um85f,
    /// LFE5UM5G-25F (`0x8111_1043`).
    Lfe5um5g25f,
    /// LFE5UM5G-45F (`0x8111_2043`).
    Lfe5um5g45f,
    /// LFE5UM5G-85F (`0x8111_3043`).
    Lfe5um5g85f,
    /// Unrecognized 32-bit device IDCODE.
    Unknown(u32),
}

/// Frame geometry for an ECP5 device density.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ecp5DeviceGeometry {
    /// Total configuration frames for the device.
    pub frames: u32,
    /// Active configuration bits per frame (excluding pad bits).
    pub bits_per_frame: u16,
    /// Leading pad bits before each frame.
    pub pad_bits_before: u8,
    /// Trailing pad bits after each frame.
    pub pad_bits_after: u8,
}

impl Ecp5DeviceGeometry {
    /// Byte width of one uncompressed configuration frame (`LSC_PROG_INCR_RTI`).
    #[must_use]
    pub const fn raw_frame_bytes(self) -> usize {
        let total_bits = self.bits_per_frame as usize
            + self.pad_bits_before as usize
            + self.pad_bits_after as usize;
        total_bits.div_ceil(8)
    }

    /// 64-bit-aligned byte width used by compressed frames (`LSC_PROG_INCR_CMP`).
    #[must_use]
    pub const fn compressed_frame_bytes(self) -> usize {
        let raw = self.raw_frame_bytes();
        raw.div_ceil(COMP_FRAME_ALIGN_BYTES) * COMP_FRAME_ALIGN_BYTES
    }
}

impl Ecp5DeviceId {
    /// Decode a 32-bit IDCODE into an [`Ecp5DeviceId`].
    #[must_use]
    pub const fn from_idcode(id: u32) -> Self {
        match id {
            ID_LFE5U_12F => Self::Lfe5u12f,
            ID_LFE5U_25F => Self::Lfe5u25f,
            ID_LFE5U_45F => Self::Lfe5u45f,
            ID_LFE5U_85F => Self::Lfe5u85f,
            ID_LFE5UM_25F => Self::Lfe5um25f,
            ID_LFE5UM_45F => Self::Lfe5um45f,
            ID_LFE5UM_85F => Self::Lfe5um85f,
            ID_LFE5UM5G_25F => Self::Lfe5um5g25f,
            ID_LFE5UM5G_45F => Self::Lfe5um5g45f,
            ID_LFE5UM5G_85F => Self::Lfe5um5g85f,
            other => Self::Unknown(other),
        }
    }

    /// Return the 32-bit JTAG / bitstream IDCODE.
    #[must_use]
    pub const fn idcode(self) -> u32 {
        match self {
            Self::Lfe5u12f => ID_LFE5U_12F,
            Self::Lfe5u25f => ID_LFE5U_25F,
            Self::Lfe5u45f => ID_LFE5U_45F,
            Self::Lfe5u85f => ID_LFE5U_85F,
            Self::Lfe5um25f => ID_LFE5UM_25F,
            Self::Lfe5um45f => ID_LFE5UM_45F,
            Self::Lfe5um85f => ID_LFE5UM_85F,
            Self::Lfe5um5g25f => ID_LFE5UM5G_25F,
            Self::Lfe5um5g45f => ID_LFE5UM5G_45F,
            Self::Lfe5um5g85f => ID_LFE5UM5G_85F,
            Self::Unknown(id) => id,
        }
    }

    /// Return the canonical Lattice device name string.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lfe5u12f => "LFE5U-12F",
            Self::Lfe5u25f => "LFE5U-25F",
            Self::Lfe5u45f => "LFE5U-45F",
            Self::Lfe5u85f => "LFE5U-85F",
            Self::Lfe5um25f => "LFE5UM-25F",
            Self::Lfe5um45f => "LFE5UM-45F",
            Self::Lfe5um85f => "LFE5UM-85F",
            Self::Lfe5um5g25f => "LFE5UM5G-25F",
            Self::Lfe5um5g45f => "LFE5UM5G-45F",
            Self::Lfe5um5g85f => "LFE5UM5G-85F",
            Self::Unknown(_) => "UNKNOWN",
        }
    }

    /// Return the configuration frame geometry for known ECP5 devices.
    #[must_use]
    pub const fn geometry(self) -> Option<Ecp5DeviceGeometry> {
        match self {
            Self::Lfe5u12f | Self::Lfe5u25f | Self::Lfe5um25f | Self::Lfe5um5g25f => {
                Some(Ecp5DeviceGeometry {
                    frames: 7_562,
                    bits_per_frame: 592,
                    pad_bits_before: 0,
                    pad_bits_after: 0,
                })
            }
            Self::Lfe5u45f | Self::Lfe5um45f | Self::Lfe5um5g45f => Some(Ecp5DeviceGeometry {
                frames: 9_470,
                bits_per_frame: 846,
                pad_bits_before: 2,
                pad_bits_after: 0,
            }),
            Self::Lfe5u85f | Self::Lfe5um85f | Self::Lfe5um5g85f => Some(Ecp5DeviceGeometry {
                frames: 13_294,
                bits_per_frame: 1_136,
                pad_bits_before: 0,
                pad_bits_after: 0,
            }),
            Self::Unknown(_) => None,
        }
    }
}

/// Embedded block RAM initialization write emitted by `LSC_EBR_ADDRESS` + `LSC_EBR_WRITE`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ecp5EbrInit {
    /// 32-bit EBR address programmed by the preceding `LSC_EBR_ADDRESS` command.
    pub address: u32,
    /// Number of 9-byte (eight 9-bit word) groups written.
    pub word_groups: u16,
    /// Raw packed initialization bytes (`len == word_groups * 9`).
    pub data: Vec<u8>,
}

/// Parsed and CRC-verified Lattice ECP5 bitstream.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ecp5Bitstream {
    /// Comment strings extracted from `0xFF 0x00 ... 0x00 0xFF` header blocks.
    pub comments: Vec<String>,
    /// Target device ID from `VERIFY_ID`, if present.
    pub device: Option<Ecp5DeviceId>,
    /// Value written by `LSC_PROG_CNTRL0`, if present.
    pub control_reg0: Option<u32>,
    /// Value written by `ISC_PROGRAM_USERCODE`, if present.
    pub usercode: Option<u32>,
    /// Value written by `LSC_PROG_SED_CRC`, if present.
    pub sed_crc: Option<u32>,
    /// 8-byte compression dictionary (indexed in decode order `dict[7 - wire_idx]`).
    pub comp_dict: [u8; COMP_DICT_LEN],
    /// `true` if frames were decoded via `LSC_PROG_INCR_CMP`.
    pub compressed: bool,
    /// Number of decoded configuration frames.
    pub frame_count: u32,
    /// Raw (unpadded) byte length of each decoded frame.
    pub frame_bytes: usize,
    /// Flat row-major decoded frame storage (`len == frame_count * frame_bytes`).
    pub frames_flat: Vec<u8>,
    /// EBR initialization blocks encountered after frame data.
    pub ebr_inits: Vec<Ecp5EbrInit>,
    /// `true` if `ISC_PROGRAM_DONE` was encountered.
    pub done_seen: bool,
    /// Total CRC-16 checks verified successfully.
    pub crc_checks_passed: u32,
}

const CRC16_TABLE: [u16; 256] = build_crc16_table();

const fn build_crc16_table() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0u8;
        while bit < 8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ ECP5_CRC16_POLY;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Compute CRC-16/BUYPASS (polynomial `0x8005`, unreflected, no final XOR) starting from `init`.
// PUBLIC-SDK: exported by `gndli_system::fpga` for ECP5 bitstream CRC verification and synthesis.
#[must_use]
pub fn crc16_buypass(mut crc: u16, data: &[u8]) -> u16 {
    for &byte in data {
        crc = crc16_step(crc, byte);
    }
    crc
}

#[inline]
fn crc16_step(crc: u16, byte: u8) -> u16 {
    let idx = ((crc >> 8) as u8 ^ byte) as usize;
    (crc << 8) ^ CRC16_TABLE[idx]
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    crc: u16,
    crc_checks_passed: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            crc: 0,
            crc_checks_passed: 0,
        }
    }

    #[inline]
    fn read_u8(&mut self, update_crc: bool) -> Result<u8, FpgaError> {
        let byte = *self.data.get(self.pos).ok_or_else(|| {
            FpgaError::Bitstream(format!("unexpected EOF at byte offset {}", self.pos))
        })?;
        self.pos += 1;
        if update_crc {
            self.crc = crc16_step(self.crc, byte);
        }
        Ok(byte)
    }

    fn read_be_u32(&mut self, update_crc: bool) -> Result<u32, FpgaError> {
        let b0 = self.read_u8(update_crc)?;
        let b1 = self.read_u8(update_crc)?;
        let b2 = self.read_u8(update_crc)?;
        let b3 = self.read_u8(update_crc)?;
        Ok(u32::from_be_bytes([b0, b1, b2, b3]))
    }

    fn verify_crc(&mut self) -> Result<(), FpgaError> {
        let offset = self.pos;
        let expected = self.crc;
        let hi = self.read_u8(false)?;
        let lo = self.read_u8(false)?;
        let actual = u16::from_be_bytes([hi, lo]);
        if actual != expected {
            return Err(FpgaError::BitstreamCrc {
                offset,
                expected,
                actual,
            });
        }
        self.crc = 0;
        self.crc_checks_passed = self.crc_checks_passed.saturating_add(1);
        Ok(())
    }
}

struct FrameBitStream<'a, 'b> {
    reader: &'a mut BitReader<'b>,
    cur_byte: u8,
    bits_left: u8,
}

impl<'a, 'b> FrameBitStream<'a, 'b> {
    fn new(reader: &'a mut BitReader<'b>) -> Self {
        Self {
            reader,
            cur_byte: 0,
            bits_left: 0,
        }
    }

    #[inline]
    fn next_bit(&mut self) -> Result<u8, FpgaError> {
        if self.bits_left == 0 {
            self.cur_byte = self.reader.read_u8(true)?;
            self.bits_left = 8;
        }
        self.bits_left -= 1;
        Ok((self.cur_byte >> self.bits_left) & 1)
    }

    #[inline]
    fn next_bits(&mut self, count: u8) -> Result<u8, FpgaError> {
        let mut acc = 0u8;
        for _ in 0..count {
            acc = (acc << 1) | self.next_bit()?;
        }
        Ok(acc)
    }
}

impl Ecp5Bitstream {
    /// Parse and CRC-verify a Lattice ECP5 `.bit` bitstream image.
    pub fn parse(bytes: &[u8]) -> Result<Self, FpgaError> {
        let mut out = Self::default();
        let start = skip_header_and_comments(bytes, &mut out.comments)?;
        let mut reader = BitReader::new(bytes, start);
        let mut ebr_addr = 0u32;

        while reader.pos < reader.data.len() {
            let cmd = reader.data[reader.pos];
            if cmd == CMD_NOOP {
                reader.pos += 1;
                continue;
            }
            let crc_cmd = cmd != CMD_LSC_RESET_CRC;
            let _opcode = reader.read_u8(crc_cmd)?;
            let flags = reader.read_u8(crc_cmd)?;
            let arg_hi = reader.read_u8(crc_cmd)?;
            let arg_lo = reader.read_u8(crc_cmd)?;
            let check_crc = (flags & CMD_FLAG_CRC_CHECK) != 0;

            match cmd {
                CMD_LSC_RESET_CRC => {
                    reader.crc = 0;
                }
                CMD_VERIFY_ID => {
                    let id = reader.read_be_u32(true)?;
                    out.device = Some(Ecp5DeviceId::from_idcode(id));
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_LSC_PROG_CNTRL0 => {
                    out.control_reg0 = Some(reader.read_be_u32(true)?);
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_LSC_INIT_ADDRESS => {
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_LSC_WRITE_COMP_DIC => {
                    for idx in 0..COMP_DICT_LEN {
                        out.comp_dict[COMP_DICT_LEN - 1 - idx] = reader.read_u8(true)?;
                    }
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_LSC_PROG_INCR_CMP => {
                    let count = u16::from_be_bytes([arg_hi, arg_lo]);
                    let dummy_bytes = flags & CMD_FLAG_DUMMY_MASK;
                    decode_compressed_frames(&mut reader, &mut out, count, check_crc, dummy_bytes)?;
                }
                CMD_LSC_PROG_INCR_RTI => {
                    let count = u16::from_be_bytes([arg_hi, arg_lo]);
                    let dummy_bytes = flags & CMD_FLAG_DUMMY_MASK;
                    decode_raw_frames(&mut reader, &mut out, count, check_crc, dummy_bytes)?;
                }
                CMD_LSC_EBR_ADDRESS => {
                    ebr_addr = reader.read_be_u32(true)?;
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_LSC_EBR_WRITE => {
                    let word_groups = u16::from_be_bytes([arg_hi, arg_lo]);
                    let total = usize::from(word_groups) * EBR_GROUP_BYTES;
                    if reader.pos.saturating_add(total) > reader.data.len() {
                        return Err(FpgaError::Bitstream(format!(
                            "LSC_EBR_WRITE needs {total} bytes at offset {}",
                            reader.pos
                        )));
                    }
                    let mut data = Vec::with_capacity(total);
                    for _ in 0..total {
                        data.push(reader.read_u8(true)?);
                    }
                    if check_crc {
                        reader.verify_crc()?;
                    }
                    out.ebr_inits.push(Ecp5EbrInit {
                        address: ebr_addr,
                        word_groups,
                        data,
                    });
                }
                CMD_LSC_PROG_SED_CRC => {
                    out.sed_crc = Some(reader.read_be_u32(true)?);
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_ISC_PROGRAM_USERCODE => {
                    out.usercode = Some(reader.read_be_u32(true)?);
                    if check_crc {
                        reader.verify_crc()?;
                    }
                }
                CMD_ISC_PROGRAM_DONE => {
                    if check_crc {
                        reader.verify_crc()?;
                    }
                    out.done_seen = true;
                }
                other => {
                    return Err(FpgaError::Bitstream(format!(
                        "unsupported command opcode {other:#04x} at byte offset {}",
                        reader.pos.saturating_sub(4)
                    )));
                }
            }
        }

        out.crc_checks_passed = reader.crc_checks_passed;
        Ok(out)
    }

    /// Borrow decoded frame `index` (length `self.frame_bytes`), if in range.
    #[must_use]
    pub fn frame(&self, index: u32) -> Option<&[u8]> {
        if index >= self.frame_count || self.frame_bytes == 0 {
            return None;
        }
        let start = (index as usize).checked_mul(self.frame_bytes)?;
        let end = start.checked_add(self.frame_bytes)?;
        self.frames_flat.get(start..end)
    }
}

fn skip_header_and_comments(bytes: &[u8], comments: &mut Vec<String>) -> Result<usize, FpgaError> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos..].starts_with(&ECP5_PREAMBLE) {
            return Ok(pos + ECP5_PREAMBLE.len());
        }
        if bytes[pos] == 0xFF {
            if bytes.get(pos + 1) == Some(&0x00) {
                pos += 2;
                let start = pos;
                let mut found_end = false;
                while pos < bytes.len() {
                    if bytes[pos] == 0x00 {
                        let raw = &bytes[start..pos];
                        comments.push(String::from_utf8_lossy(raw).into_owned());
                        pos += 1;
                        if bytes.get(pos) == Some(&0xFF) {
                            pos += 1;
                        }
                        found_end = true;
                        break;
                    }
                    pos += 1;
                }
                if !found_end {
                    return Err(FpgaError::Bitstream(
                        "unterminated comment block before preamble".to_string(),
                    ));
                }
            } else {
                pos += 1;
            }
        } else {
            return Err(FpgaError::Bitstream(format!(
                "unexpected header byte {:#04x} at offset {pos} before preamble",
                bytes[pos]
            )));
        }
    }
    Err(FpgaError::Bitstream(
        "missing ECP5 sync preamble 0xFFFFBDB3".to_string(),
    ))
}

fn require_geometry(out: &Ecp5Bitstream) -> Result<Ecp5DeviceGeometry, FpgaError> {
    let dev = out.device.ok_or_else(|| {
        FpgaError::Bitstream("frame command encountered before VERIFY_ID".to_string())
    })?;
    dev.geometry()
        .ok_or_else(|| FpgaError::BitstreamUnknownDevice(dev.idcode()))
}

fn decode_compressed_frames(
    reader: &mut BitReader<'_>,
    out: &mut Ecp5Bitstream,
    count: u16,
    check_crc: bool,
    dummy_bytes: u8,
) -> Result<(), FpgaError> {
    let geom = require_geometry(out)?;
    let raw_len = geom.raw_frame_bytes();
    let padded_len = geom.compressed_frame_bytes();
    let total_bytes = usize::from(count).saturating_mul(raw_len);
    if total_bytes > MAX_BITSTREAM_FRAME_BYTES {
        return Err(FpgaError::Bitstream(format!(
            "decoded frame payload {total_bytes} exceeds cap {MAX_BITSTREAM_FRAME_BYTES}"
        )));
    }
    out.compressed = true;
    out.frame_bytes = raw_len;
    out.frame_count = out.frame_count.saturating_add(u32::from(count));
    out.frames_flat.reserve(total_bytes);

    let dict = out.comp_dict;
    for _ in 0..count {
        let mut bs = FrameBitStream::new(reader);
        for byte_idx in 0..padded_len {
            let decoded = if bs.next_bit()? == 0 {
                0x00
            } else if bs.next_bit()? == 0 {
                if bs.next_bit()? == 0 {
                    let bit_pos = bs.next_bits(3)?;
                    1u8 << bit_pos
                } else {
                    let dict_idx = bs.next_bits(3)? as usize;
                    dict[dict_idx]
                }
            } else {
                bs.next_bits(8)?
            };
            if byte_idx < raw_len {
                out.frames_flat.push(decoded);
            }
        }
        if check_crc {
            reader.verify_crc()?;
        }
        for _ in 0..dummy_bytes {
            let _pad = reader.read_u8(true)?;
        }
    }
    Ok(())
}

fn decode_raw_frames(
    reader: &mut BitReader<'_>,
    out: &mut Ecp5Bitstream,
    count: u16,
    check_crc: bool,
    dummy_bytes: u8,
) -> Result<(), FpgaError> {
    let geom = require_geometry(out)?;
    let raw_len = geom.raw_frame_bytes();
    let total_bytes = usize::from(count).saturating_mul(raw_len);
    if total_bytes > MAX_BITSTREAM_FRAME_BYTES {
        return Err(FpgaError::Bitstream(format!(
            "raw frame payload {total_bytes} exceeds cap {MAX_BITSTREAM_FRAME_BYTES}"
        )));
    }
    out.compressed = false;
    out.frame_bytes = raw_len;
    out.frame_count = out.frame_count.saturating_add(u32::from(count));
    out.frames_flat.reserve(total_bytes);

    for _ in 0..count {
        for _ in 0..raw_len {
            out.frames_flat.push(reader.read_u8(true)?);
        }
        if check_crc {
            reader.verify_crc()?;
        }
        for _ in 0..dummy_bytes {
            let _pad = reader.read_u8(true)?;
        }
    }
    Ok(())
}

pub use super::ecp5_sspi::{
    Ecp5SspiDevice, SSPI_CMD_ISC_DISABLE, SSPI_CMD_ISC_ENABLE, SSPI_CMD_ISC_ERASE,
    SSPI_CMD_LSC_BITSTREAM_BURST, SSPI_CMD_LSC_CHECK_BUSY, SSPI_CMD_LSC_INIT_ADDRESS,
    SSPI_CMD_LSC_READ_STATUS, SSPI_CMD_LSC_REFRESH, SSPI_CMD_READ_ID, SSPI_STATUS_BUSY,
    SSPI_STATUS_CFG_ENABLE, SSPI_STATUS_DONE, SSPI_STATUS_FAIL,
};
