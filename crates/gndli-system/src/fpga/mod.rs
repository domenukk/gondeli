//! Clean-room, deterministic, snapshot-able RTL netlist co-simulator and Lattice ECP5 toolkit.
//!
//! All submodules enforce `#![forbid(unsafe_code)]`, use deterministic ordered collections
//! (`BTreeMap` / `BTreeSet`), avoid host-clock or filesystem dependencies so they build cleanly
//! on `wasm32-unknown-unknown` (`--no-default-features`), and serialize snapshots with `postcard`
//! (rejecting trailing bytes).

#![forbid(unsafe_code)]

use serde::Serialize;
use serde::de::DeserializeOwned;

pub mod ecp5_bit;
mod ecp5_bram;
pub mod ecp5_cells;
pub mod ecp5_config;
mod ecp5_dsp;
mod ecp5_sspi;
pub mod mmio_periph;
pub mod sim;
mod sim_accel;
mod sim_clock;
mod sim_compile;
mod sim_dirty;
mod sim_eval;
mod sim_levelize;
mod sim_snap;
pub mod uf2;
pub mod yosys;

pub use ecp5_bit::{
    CMD_ISC_PROGRAM_DONE, CMD_ISC_PROGRAM_USERCODE, CMD_LSC_EBR_ADDRESS, CMD_LSC_EBR_WRITE,
    CMD_LSC_INIT_ADDRESS, CMD_LSC_PROG_CNTRL0, CMD_LSC_PROG_INCR_CMP, CMD_LSC_PROG_INCR_RTI,
    CMD_LSC_PROG_SED_CRC, CMD_LSC_RESET_CRC, CMD_LSC_WRITE_COMP_DIC, CMD_NOOP, CMD_VERIFY_ID,
    ECP5_CRC16_POLY, ECP5_PREAMBLE, Ecp5Bitstream, Ecp5DeviceGeometry, Ecp5DeviceId, Ecp5EbrInit,
    Ecp5SspiDevice, SSPI_CMD_ISC_DISABLE, SSPI_CMD_ISC_ENABLE, SSPI_CMD_ISC_ERASE,
    SSPI_CMD_LSC_BITSTREAM_BURST, SSPI_CMD_LSC_CHECK_BUSY, SSPI_CMD_LSC_INIT_ADDRESS,
    SSPI_CMD_LSC_READ_STATUS, SSPI_CMD_LSC_REFRESH, SSPI_CMD_READ_ID, SSPI_STATUS_BUSY,
    SSPI_STATUS_CFG_ENABLE, SSPI_STATUS_DONE, SSPI_STATUS_FAIL, crc16_buypass,
};
pub use ecp5_cells::{
    DP16KD_ROWS, DP16KD_WORDS_9BIT, Dp16kdRegMode, Dp16kdWidth, Dp16kdWriteMode, WIRE_ONE,
    WIRE_UNCONN, WIRE_ZERO, WireId,
};
pub use ecp5_config::{Ecp5Arc, Ecp5Config, Ecp5TileConfig};
pub use mmio_periph::{
    FpgaMmioConfig, FpgaMmioPeripheral, FpgaMmioReg, FpgaRegAccess, MAX_MMIO_CLOCK_STEPS,
};
pub use sim::{CombinationalLoopHook, PortInfo, RtlSim, RtlSimStats};
pub use uf2::{
    UF2_BLOCK_SIZE, UF2_FLAG_EXTENSION_TAGS, UF2_FLAG_FAMILY_ID_PRESENT, UF2_FLAG_FILE_CONTAINER,
    UF2_FLAG_MD5_CHECKSUM, UF2_FLAG_NOT_MAIN_FLASH, UF2_MAGIC_END, UF2_MAGIC_START0,
    UF2_MAGIC_START1, UF2_MAX_PAYLOAD_SIZE, Uf2Block, Uf2Image, Uf2Segment,
};
pub use yosys::{
    YosysBit, YosysCell, YosysModule, YosysNetlist, YosysNetname, YosysParam, YosysPort,
    YosysPortDir, parse_yosys_param_bits, parse_yosys_param_u64,
};

/// Typed errors returned by the FPGA RTL simulator and bitstream/image parsers.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FpgaError {
    /// Failed to parse a Yosys JSON netlist.
    #[error("yosys JSON parse error: {0}")]
    JsonParse(String),
    /// Requested module does not exist in the netlist.
    #[error("missing yosys module `{0}`")]
    MissingModule(String),
    /// Netlist does not declare a top-level module.
    #[error("yosys netlist has no module marked `top`")]
    NoTopModule,
    /// Cell parameter could not be decoded or had an unsupported value.
    #[error("invalid parameter `{param}` on cell `{cell}`: {detail}")]
    InvalidParam {
        /// Cell instance name.
        cell: String,
        /// Parameter key.
        param: String,
        /// Diagnostic detail.
        detail: String,
    },
    /// Encountered an unsupported primitive cell type during elaboration.
    #[error("unsupported cell `{cell}` of type `{cell_type}`")]
    UnsupportedCell {
        /// Cell instance name.
        cell: String,
        /// Yosys cell type identifier.
        cell_type: String,
    },
    /// Required pin was absent from a cell's connection map.
    #[error("missing required pin `{pin}` on cell `{cell}`")]
    MissingPin {
        /// Cell instance name.
        cell: String,
        /// Missing pin name.
        pin: String,
    },
    /// Named top-level port does not exist.
    #[error("unknown port `{0}`")]
    UnknownPort(String),
    /// Requested bit index exceeds the width of the port.
    #[error("port `{port}` bit {bit} out of range (width {width})")]
    PortBitOutOfRange {
        /// Port name.
        port: String,
        /// Requested bit index.
        bit: usize,
        /// Total port width in bits.
        width: usize,
    },
    /// Attempted to drive an output-only port or perform an invalid direction operation.
    #[error("port `{port}` has incompatible direction (expected {expected})")]
    PortDirectionMismatch {
        /// Port name.
        port: String,
        /// Expected direction description.
        expected: &'static str,
    },
    /// Named net does not exist in the module's netname table.
    #[error("unknown net `{0}`")]
    UnknownNet(String),
    /// Named clock port or net does not exist or is not single-bit.
    #[error("unknown clock `{0}`")]
    UnknownClock(String),
    /// Failed to serialize a deterministic snapshot.
    #[error("snapshot encode error: {0}")]
    SnapshotEncode(String),
    /// Failed to deserialize a snapshot or found trailing bytes.
    #[error("snapshot decode error: {0}")]
    SnapshotDecode(String),
    /// Snapshot did not match the target simulator topology or device.
    #[error("snapshot mismatch: {0}")]
    SnapshotMismatch(String),
    /// Structural error in an ECP5 bitstream.
    #[error("ECP5 bitstream error: {0}")]
    Bitstream(String),
    /// CRC-16/BUYPASS mismatch while parsing an ECP5 bitstream.
    #[error(
        "ECP5 bitstream CRC mismatch at byte offset {offset}: expected {expected:#06x}, got {actual:#06x}"
    )]
    BitstreamCrc {
        /// Byte offset of the 2-byte CRC field in the bitstream.
        offset: usize,
        /// Computed CRC-16 value.
        expected: u16,
        /// Embedded CRC-16 value read from the bitstream.
        actual: u16,
    },
    /// Frame command appeared before a recognized `VERIFY_ID` device code.
    #[error("ECP5 bitstream references unknown device ID {0:#010x}")]
    BitstreamUnknownDevice(u32),
    /// Syntax error while parsing a text `.config` file.
    #[error("ECP5 config parse error on line {line}: {detail}")]
    ConfigParse {
        /// 1-based line number.
        line: usize,
        /// Diagnostic detail.
        detail: String,
    },
    /// Structural error while parsing a UF2 image.
    #[error("UF2 parse error: {0}")]
    Uf2(String),
    /// Invalid MMIO peripheral register configuration.
    #[error("FPGA MMIO configuration error: {0}")]
    MmioConfig(String),
}

pub(crate) fn postcard_encode<T: Serialize>(value: &T) -> Result<Vec<u8>, FpgaError> {
    postcard::to_allocvec(value).map_err(|err| FpgaError::SnapshotEncode(err.to_string()))
}

pub(crate) fn postcard_decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, FpgaError> {
    let (value, rest) = postcard::take_from_bytes::<T>(bytes)
        .map_err(|err| FpgaError::SnapshotDecode(err.to_string()))?;
    if !rest.is_empty() {
        return Err(FpgaError::SnapshotDecode(format!(
            "unexpected {} trailing snapshot byte(s)",
            rest.len()
        )));
    }
    Ok(value)
}
