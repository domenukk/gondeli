//! Clean-room VirtIO 1.x 2D GPU backend ([`VirtioGpu`]) with RGBA8888 scanout conversion,
//! cursor queue state, and bounded snapshot/restore.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::mmu::PhysMem;
use crate::periph::virtio::{VIRTIO_F_VERSION_1, VirtioDevice, VirtqChain};

/// VirtIO device ID for GPU (`virtio-gpu`).
pub const VIRTIO_DEV_GPU: u32 = 16;

/// Control header flag indicating a fence ID must be echoed on completion.
pub const VIRTIO_GPU_FLAG_FENCE: u32 = 1 << 0;

/// Control command: query display scanout geometry.
pub const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
/// Control command: allocate a 2D resource.
pub const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
/// Control command: release a 2D resource.
pub const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
/// Control command: bind a resource to scanout 0.
pub const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
/// Control command: flush a scanout rectangle to the host framebuffer.
pub const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
/// Control command: transfer backing-store pixels into a 2D resource.
pub const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
/// Control command: attach guest scatter-gather backing pages to a resource.
pub const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
/// Control command: detach backing pages from a resource.
pub const VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;
/// Control command: query 3D capability set metadata (unsupported; 0 capsets advertised).
pub const VIRTIO_GPU_CMD_GET_CAPSET_INFO: u32 = 0x0108;
/// Control command: read 3D capability set payload (unsupported; 0 capsets advertised).
pub const VIRTIO_GPU_CMD_GET_CAPSET: u32 = 0x0109;
/// Control command: read scanout EDID blob (unsupported; `VIRTIO_GPU_F_EDID` not advertised).
pub const VIRTIO_GPU_CMD_GET_EDID: u32 = 0x010a;

/// Cursor command: update hardware cursor position, hotspot, and resource ID.
pub const VIRTIO_GPU_CMD_UPDATE_CURSOR: u32 = 0x0300;
/// Cursor command: move hardware cursor without changing its resource or hotspot.
pub const VIRTIO_GPU_CMD_MOVE_CURSOR: u32 = 0x0301;

/// Response: command succeeded with no payload.
pub const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
/// Response: display info payload.
pub const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
/// Response: unspecified / unsupported command error.
pub const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
/// Response: unsupported command (VirtIO GPU 1.2 encodes unsupported commands as `ERR_UNSPEC`).
pub const VIRTIO_GPU_RESP_ERR_UNSUPP: u32 = VIRTIO_GPU_RESP_ERR_UNSPEC;
/// Response: resource quota or memory limit reached.
pub const VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
/// Response: invalid scanout ID.
pub const VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
/// Response: invalid resource ID.
pub const VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
/// Response: invalid 3D context ID.
pub const VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID: u32 = 0x1204;
/// Response: invalid command parameter, format, or rectangle bounds.
pub const VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;

/// 2D pixel format: memory bytes `[B, G, R, A]` (DRM `ARGB8888`).
pub const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;
/// 2D pixel format: memory bytes `[B, G, R, X]` (DRM `XRGB8888`).
pub const VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM: u32 = 2;
/// 2D pixel format: memory bytes `[A, R, G, B]` (DRM `BGRA8888`).
pub const VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM: u32 = 3;
/// 2D pixel format: memory bytes `[X, R, G, B]` (DRM `BGRX8888`).
pub const VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM: u32 = 4;
/// 2D pixel format: memory bytes `[R, G, B, A]` (DRM `ABGR8888`).
pub const VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM: u32 = 67;
/// 2D pixel format: memory bytes `[X, B, G, R]` (DRM `RGBX8888`).
pub const VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM: u32 = 68;
/// 2D pixel format: memory bytes `[A, B, G, R]` (DRM `RGBA8888`).
pub const VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM: u32 = 121;
/// 2D pixel format: memory bytes `[R, G, B, X]` (DRM `XBGR8888`).
pub const VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM: u32 = 134;

const CTRL_HDR_LEN: usize = 24;
const MAX_GPU_DIM: u32 = 2048;
const MAX_GPU_RESOURCES: usize = 64;
const MAX_RESOURCE_BYTES: usize = 16 * 1024 * 1024;
/// Supports up to `2048x2048x4` (`4096` 4 KiB pages) plus fragmented scatter-gather tables.
const MAX_BACKING_ENTRIES: usize = 8192;

/// Axis-aligned pixel rectangle used by scanout and dirty-region tracking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuRect {
    /// Left edge in pixels.
    pub x: u32,
    /// Top edge in pixels.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl GpuRect {
    fn is_zero(self) -> bool {
        self.x == 0 && self.y == 0 && self.width == 0 && self.height == 0
    }

    fn fits_in(self, max_w: u32, max_h: u32) -> bool {
        self.x.checked_add(self.width).is_some_and(|ex| ex <= max_w)
            && self
                .y
                .checked_add(self.height)
                .is_some_and(|ey| ey <= max_h)
    }

    fn union(self, other: Self) -> Self {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self
            .x
            .saturating_add(self.width)
            .max(other.x.saturating_add(other.width));
        let y1 = self
            .y
            .saturating_add(self.height)
            .max(other.y.saturating_add(other.height));
        Self {
            x: x0,
            y: y0,
            width: x1.saturating_sub(x0),
            height: y1.saturating_sub(y0),
        }
    }
}

/// Latest hardware cursor state reported over `cursorq` (queue 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuCursorState {
    /// Target scanout identifier.
    pub scanout_id: u32,
    /// Cursor X coordinate on the scanout.
    pub x: u32,
    /// Cursor Y coordinate on the scanout.
    pub y: u32,
    /// Bound 2D cursor resource ID (`0` when hidden).
    pub resource_id: u32,
    /// Hotspot X offset inside the cursor resource.
    pub hot_x: u32,
    /// Hotspot Y offset inside the cursor resource.
    pub hot_y: u32,
    /// `true` when `resource_id != 0`.
    pub visible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct GpuBackingEntry {
    addr: u64,
    len: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct GpuResource2d {
    width: u32,
    height: u32,
    format: u32,
    pixels: Vec<u8>,
    backing: Vec<GpuBackingEntry>,
}

/// Return `true` when `format` is one of the 8 standard VirtIO GPU 2D 32-bit formats (or legacy `0`).
#[must_use]
pub const fn is_supported_gpu_format(format: u32) -> bool {
    matches!(
        format,
        0 | VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM
            | VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM
            | VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM
            | VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM
            | VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM
            | VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM
            | VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM
            | VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM
    )
}

/// Convert one 32-bit pixel in VirtIO GPU 2D `format` into `[R, G, B, A]` (`RGBA8888`).
///
/// Format `0` is treated as raw passthrough RGBA8888 for compatibility with legacy callers.
#[must_use]
pub const fn convert_pixel_to_rgba(format: u32, p: [u8; 4]) -> [u8; 4] {
    match format {
        VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM => [p[2], p[1], p[0], p[3]],
        VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM => [p[2], p[1], p[0], 0xff],
        VIRTIO_GPU_FORMAT_A8R8G8B8_UNORM => [p[1], p[2], p[3], p[0]],
        VIRTIO_GPU_FORMAT_X8R8G8B8_UNORM => [p[1], p[2], p[3], 0xff],
        VIRTIO_GPU_FORMAT_X8B8G8R8_UNORM => [p[3], p[2], p[1], 0xff],
        VIRTIO_GPU_FORMAT_A8B8G8R8_UNORM => [p[3], p[2], p[1], p[0]],
        VIRTIO_GPU_FORMAT_R8G8B8X8_UNORM => [p[0], p[1], p[2], 0xff],
        _ => p, // `0` (legacy passthrough) and `R8G8B8A8_UNORM` (67).
    }
}

/// Deterministic 2D VirtIO GPU device exposing one scanout converted to `RGBA8888`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioGpu {
    width: u32,
    height: u32,
    scanout_resource: u32,
    scanout_rect: GpuRect,
    events_read: u32,
    resources: BTreeMap<u32, GpuResource2d>,
    framebuffer: Vec<u8>,
    flush_count: u64,
    dirty_rect: Option<GpuRect>,
    cursor: GpuCursorState,
}

impl Default for VirtioGpu {
    fn default() -> Self {
        Self::new(640, 480)
    }
}

impl VirtioGpu {
    /// Construct a `VirtioGpu` with single scanout `(width, height)` (clamped to `1..=2048`).
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.clamp(1, MAX_GPU_DIM);
        let h = height.clamp(1, MAX_GPU_DIM);
        let bytes = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(4)
            .min(MAX_RESOURCE_BYTES);
        Self {
            width: w,
            height: h,
            scanout_resource: 0,
            scanout_rect: GpuRect::default(),
            events_read: 0,
            resources: BTreeMap::new(),
            framebuffer: vec![0u8; bytes],
            flush_count: 0,
            dirty_rect: None,
            cursor: GpuCursorState::default(),
        }
    }

    /// Return configured scanout width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Return configured scanout height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Return currently bound scanout resource ID (`0` if unbound).
    #[must_use]
    pub const fn scanout_resource(&self) -> u32 {
        self.scanout_resource
    }

    /// Return the source rectangle configured by `SET_SCANOUT` (zero rect means full resource).
    #[must_use]
    pub const fn scanout_rect(&self) -> GpuRect {
        self.scanout_rect
    }

    /// Return total `RESOURCE_FLUSH` calls processed.
    #[must_use]
    pub const fn flush_count(&self) -> u64 {
        self.flush_count
    }

    /// Return the accumulated dirty rectangle since the last [`Self::take_dirty_rect`], if any.
    #[must_use]
    pub const fn dirty_rect(&self) -> Option<GpuRect> {
        self.dirty_rect
    }

    /// Return and clear the accumulated dirty rectangle.
    pub fn take_dirty_rect(&mut self) -> Option<GpuRect> {
        self.dirty_rect.take()
    }

    /// Return the latest `cursorq` state.
    #[must_use]
    pub const fn cursor(&self) -> GpuCursorState {
        self.cursor
    }

    /// Borrow the latest flushed `RGBA8888` framebuffer bytes (`width * height * 4`).
    #[must_use]
    pub fn framebuffer(&self) -> &[u8] {
        &self.framebuffer
    }

    fn handle_ctrl(&mut self, req: &[u8], mem: &mut dyn PhysMem) -> Result<Vec<u8>, BusError> {
        if req.len() < CTRL_HDR_LEN {
            return Ok(make_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, 0, 0, 0));
        }
        let cmd = r_u32(req, 0);
        let flags = r_u32(req, 4);
        let fence_id = r_u64(req, 8);
        let ctx_id = r_u32(req, 16);
        let hdr = |resp: u32| make_hdr(resp, flags, fence_id, ctx_id);
        match cmd {
            VIRTIO_GPU_CMD_GET_DISPLAY_INFO => {
                let mut resp = vec![0u8; CTRL_HDR_LEN + 16 * 24];
                resp[..CTRL_HDR_LEN].copy_from_slice(&hdr(VIRTIO_GPU_RESP_OK_DISPLAY_INFO));
                let p0 = CTRL_HDR_LEN;
                resp[p0 + 8..p0 + 12].copy_from_slice(&self.width.to_le_bytes());
                resp[p0 + 12..p0 + 16].copy_from_slice(&self.height.to_le_bytes());
                resp[p0 + 16..p0 + 20].copy_from_slice(&1u32.to_le_bytes()); // enabled
                Ok(resp)
            }
            VIRTIO_GPU_CMD_RESOURCE_CREATE_2D if req.len() >= 40 => {
                let id = r_u32(req, 24);
                let format = r_u32(req, 28);
                let w = r_u32(req, 32);
                let h = r_u32(req, 36);
                if id == 0 || self.resources.contains_key(&id) {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID));
                }
                if !is_supported_gpu_format(format)
                    || w == 0
                    || h == 0
                    || w > MAX_GPU_DIM
                    || h > MAX_GPU_DIM
                {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                }
                if self.resources.len() >= MAX_GPU_RESOURCES {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY));
                }
                let Some(len) = (w as usize)
                    .checked_mul(h as usize)
                    .and_then(|n| n.checked_mul(4))
                    .filter(|&b| b <= MAX_RESOURCE_BYTES)
                else {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_OUT_OF_MEMORY));
                };
                let _prev = self.resources.insert(
                    id,
                    GpuResource2d {
                        width: w,
                        height: h,
                        format,
                        pixels: vec![0u8; len],
                        backing: Vec::new(),
                    },
                );
                Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
            }
            VIRTIO_GPU_CMD_RESOURCE_UNREF if req.len() >= 28 => {
                let id = r_u32(req, 24);
                if self.resources.remove(&id).is_some() {
                    if self.scanout_resource == id {
                        self.scanout_resource = 0;
                        self.scanout_rect = GpuRect::default();
                    }
                    if self.cursor.resource_id == id {
                        self.cursor.resource_id = 0;
                        self.cursor.visible = false;
                    }
                    Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
                } else {
                    Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID))
                }
            }
            VIRTIO_GPU_CMD_SET_SCANOUT if req.len() >= 48 => {
                let rect = r_rect(req, 24);
                let scanout_id = r_u32(req, 40);
                let res_id = r_u32(req, 44);
                if scanout_id != 0 {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID));
                }
                if res_id == 0 {
                    self.scanout_resource = 0;
                    self.scanout_rect = GpuRect::default();
                    self.framebuffer.fill(0);
                    return Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA));
                }
                let Some(res) = self.resources.get(&res_id) else {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID));
                };
                if !rect.is_zero() && !rect.fits_in(res.width, res.height) {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                }
                self.scanout_resource = res_id;
                self.scanout_rect = rect;
                Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
            }
            VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING if req.len() >= 32 => {
                let id = r_u32(req, 24);
                let nr = r_u32(req, 28) as usize;
                let Some(res) = self.resources.get_mut(&id) else {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID));
                };
                let required = nr.checked_mul(16).and_then(|n| 32usize.checked_add(n));
                if nr > MAX_BACKING_ENTRIES || required.is_none_or(|n| req.len() < n) {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                }
                let mut entries = Vec::with_capacity(nr);
                for i in 0..nr {
                    let off = 32 + i * 16;
                    let addr = r_u64(req, off);
                    let len = r_u32(req, off + 8);
                    if addr.checked_add(u64::from(len)).is_none() {
                        return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                    }
                    entries.push(GpuBackingEntry { addr, len });
                }
                res.backing = entries;
                Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
            }
            VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING if req.len() >= 28 => {
                let id = r_u32(req, 24);
                let Some(res) = self.resources.get_mut(&id) else {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID));
                };
                res.backing.clear();
                Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
            }
            VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D if req.len() >= 52 => {
                let raw_rect = r_rect(req, 24);
                let offset = r_u64(req, 40);
                let id = r_u32(req, 48);
                let Some(res) = self.resources.get_mut(&id) else {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID));
                };
                let rect = if raw_rect.is_zero() && offset == 0 {
                    GpuRect {
                        x: 0,
                        y: 0,
                        width: res.width,
                        height: res.height,
                    }
                } else {
                    raw_rect
                };
                if !rect.fits_in(res.width, res.height) {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                }
                if rect.width == 0 || rect.height == 0 {
                    return Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA));
                }
                let stride = (res.width as u64) * 4;
                let row_bytes = (rect.width as usize) * 4;
                let backing_total: u64 = res
                    .backing
                    .iter()
                    .fold(0u64, |acc, e| acc.saturating_add(u64::from(e.len)));
                let last_row_end = (u64::from(rect.height - 1))
                    .checked_mul(stride)
                    .and_then(|d| offset.checked_add(d))
                    .and_then(|o| o.checked_add(row_bytes as u64));
                if last_row_end.is_none_or(|end| end > backing_total) {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                }
                let mut sg = SgCursor::new(&res.backing);
                for row in 0..rect.height {
                    let src_off = offset + u64::from(row) * stride;
                    let dst_off =
                        ((rect.y + row) as usize * res.width as usize + rect.x as usize) * 4;
                    sg.read_at(mem, src_off, &mut res.pixels[dst_off..dst_off + row_bytes])?;
                }
                Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
            }
            VIRTIO_GPU_CMD_RESOURCE_FLUSH if req.len() >= 44 => {
                let raw_rect = r_rect(req, 24);
                let id = r_u32(req, 40);
                let Some(res) = self.resources.get(&id) else {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID));
                };
                if !raw_rect.is_zero() && !raw_rect.fits_in(res.width, res.height) {
                    return Ok(hdr(VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER));
                }
                if id == self.scanout_resource {
                    let scan_rect = if self.scanout_rect.width == 0 && self.scanout_rect.height == 0
                    {
                        GpuRect {
                            x: self.scanout_rect.x,
                            y: self.scanout_rect.y,
                            width: res.width.saturating_sub(self.scanout_rect.x),
                            height: res.height.saturating_sub(self.scanout_rect.y),
                        }
                    } else {
                        self.scanout_rect
                    };
                    let req_rect = if raw_rect.is_zero() {
                        scan_rect
                    } else {
                        raw_rect
                    };
                    let ix0 = req_rect.x.max(scan_rect.x);
                    let iy0 = req_rect.y.max(scan_rect.y);
                    let ix1 = req_rect
                        .x
                        .saturating_add(req_rect.width)
                        .min(scan_rect.x.saturating_add(scan_rect.width))
                        .min(scan_rect.x.saturating_add(self.width));
                    let iy1 = req_rect
                        .y
                        .saturating_add(req_rect.height)
                        .min(scan_rect.y.saturating_add(scan_rect.height))
                        .min(scan_rect.y.saturating_add(self.height));
                    if ix0 < ix1 && iy0 < iy1 {
                        let copy_w = ix1 - ix0;
                        let copy_h = iy1 - iy0;
                        let dst_x0 = ix0 - scan_rect.x;
                        let dst_y0 = iy0 - scan_rect.y;
                        let res_w = res.width as usize;
                        let fb_w = self.width as usize;
                        let format = res.format;
                        for row in 0..copy_h as usize {
                            let sy = iy0 as usize + row;
                            let dy = dst_y0 as usize + row;
                            let s_base = (sy * res_w + ix0 as usize) * 4;
                            let d_base = (dy * fb_w + dst_x0 as usize) * 4;
                            for col in 0..copy_w as usize {
                                let so = s_base + col * 4;
                                let doff = d_base + col * 4;
                                let rgba = convert_pixel_to_rgba(
                                    format,
                                    [
                                        res.pixels[so],
                                        res.pixels[so + 1],
                                        res.pixels[so + 2],
                                        res.pixels[so + 3],
                                    ],
                                );
                                self.framebuffer[doff..doff + 4].copy_from_slice(&rgba);
                            }
                        }
                        let dst_rect = GpuRect {
                            x: dst_x0,
                            y: dst_y0,
                            width: copy_w,
                            height: copy_h,
                        };
                        self.dirty_rect = Some(match self.dirty_rect {
                            Some(prev) => prev.union(dst_rect),
                            None => dst_rect,
                        });
                    }
                }
                self.flush_count = self.flush_count.saturating_add(1);
                Ok(hdr(VIRTIO_GPU_RESP_OK_NODATA))
            }
            VIRTIO_GPU_CMD_GET_CAPSET_INFO
            | VIRTIO_GPU_CMD_GET_CAPSET
            | VIRTIO_GPU_CMD_GET_EDID => Ok(hdr(VIRTIO_GPU_RESP_ERR_UNSUPP)),
            _ => Ok(hdr(VIRTIO_GPU_RESP_ERR_UNSPEC)),
        }
    }

    fn handle_cursor(&mut self, req: &[u8]) -> Vec<u8> {
        if req.len() < CTRL_HDR_LEN {
            return make_hdr(VIRTIO_GPU_RESP_ERR_UNSPEC, 0, 0, 0);
        }
        let cmd = r_u32(req, 0);
        let flags = r_u32(req, 4);
        let fence_id = r_u64(req, 8);
        let ctx_id = r_u32(req, 16);
        let hdr = |resp: u32| make_hdr(resp, flags, fence_id, ctx_id);
        match cmd {
            VIRTIO_GPU_CMD_UPDATE_CURSOR if req.len() >= 52 => {
                let scanout_id = r_u32(req, 24);
                let x = r_u32(req, 28);
                let y = r_u32(req, 32);
                let resource_id = r_u32(req, 40);
                let hot_x = r_u32(req, 44);
                let hot_y = r_u32(req, 48);
                if resource_id != 0 && !self.resources.contains_key(&resource_id) {
                    return hdr(VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID);
                }
                self.cursor = GpuCursorState {
                    scanout_id,
                    x,
                    y,
                    resource_id,
                    hot_x,
                    hot_y,
                    visible: resource_id != 0,
                };
                hdr(VIRTIO_GPU_RESP_OK_NODATA)
            }
            VIRTIO_GPU_CMD_MOVE_CURSOR if req.len() >= 36 => {
                self.cursor.scanout_id = r_u32(req, 24);
                self.cursor.x = r_u32(req, 28);
                self.cursor.y = r_u32(req, 32);
                hdr(VIRTIO_GPU_RESP_OK_NODATA)
            }
            _ => hdr(VIRTIO_GPU_RESP_ERR_UNSUPP),
        }
    }
}

struct SgCursor<'a> {
    entries: &'a [GpuBackingEntry],
    idx: usize,
    entry_start: u64,
}

impl<'a> SgCursor<'a> {
    const fn new(entries: &'a [GpuBackingEntry]) -> Self {
        Self {
            entries,
            idx: 0,
            entry_start: 0,
        }
    }

    fn read_at(
        &mut self,
        mem: &mut dyn PhysMem,
        mut offset: u64,
        mut dst: &mut [u8],
    ) -> Result<(), BusError> {
        while !dst.is_empty() && self.idx < self.entries.len() {
            let entry = self.entries[self.idx];
            let entry_end = self.entry_start.saturating_add(u64::from(entry.len));
            if offset >= entry_end {
                self.entry_start = entry_end;
                self.idx += 1;
                continue;
            }
            let within = offset - self.entry_start;
            let avail = (entry_end - offset) as usize;
            let take = avail.min(dst.len());
            let phys_addr = entry.addr.checked_add(within).ok_or(BusError::Overflow {
                addr: entry.addr,
                size: within,
            })?;
            mem.read_phys(phys_addr, &mut dst[..take])
                .map_err(|msg| BusError::DeviceFault {
                    component: "virtio-gpu".to_string(),
                    msg,
                })?;
            offset = offset.saturating_add(take as u64);
            dst = &mut dst[take..];
        }
        Ok(())
    }
}

impl VirtioDevice for VirtioGpu {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_GPU
    }

    fn device_features(&self) -> u64 {
        VIRTIO_F_VERSION_1
    }

    fn num_queues(&self) -> usize {
        2
    }

    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let mut cfg = [0u8; 16];
        // events_read, events_clear=0, num_scanouts=1, num_capsets=0
        cfg[0..4].copy_from_slice(&self.events_read.to_le_bytes());
        cfg[8..12].copy_from_slice(&1u32.to_le_bytes());
        for (i, slot) in buf.iter_mut().enumerate() {
            let idx = offset.saturating_add(i as u64) as usize;
            *slot = cfg.get(idx).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) -> Result<(), BusError> {
        // Only `events_clear` (bytes 4..8) is writable per VirtIO GPU 1.2 section 5.7.4.
        let mut clear_bytes = [0u8; 4];
        for (i, &byte) in data.iter().enumerate() {
            let off = offset.saturating_add(i as u64);
            if (4..8).contains(&off) {
                clear_bytes[(off - 4) as usize] = byte;
            }
        }
        self.events_read &= !u32::from_le_bytes(clear_bytes);
        Ok(())
    }

    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        let req = chain.read_all(mem, "virtio-gpu")?;
        let resp = match queue_idx {
            0 => self.handle_ctrl(&req, mem)?,
            1 => self.handle_cursor(&req),
            _ => {
                return Err(BusError::DeviceFault {
                    component: "virtio-gpu".to_string(),
                    msg: format!("unexpected queue {queue_idx}"),
                });
            }
        };
        if chain.writable_len() == 0 {
            return Ok(0);
        }
        let written = chain.write_bytes(mem, &resp, "virtio-gpu")?;
        Ok(written as u32)
    }

    fn reset(&mut self) {
        self.scanout_resource = 0;
        self.scanout_rect = GpuRect::default();
        self.events_read = 0;
        self.resources.clear();
        self.framebuffer.fill(0);
        self.flush_count = 0;
        self.dirty_rect = None;
        self.cursor = GpuCursorState::default();
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        postcard::to_allocvec(self).map_err(|e| BusError::SnapshotCorrupt {
            component: "virtio-gpu".to_string(),
            msg: e.to_string(),
        })
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| BusError::SnapshotCorrupt {
                component: "virtio-gpu".to_string(),
                msg: e.to_string(),
            })?;
        let expected_fb = (decoded.width as usize)
            .checked_mul(decoded.height as usize)
            .and_then(|n| n.checked_mul(4));
        let resources_ok = decoded.resources.values().all(|r| {
            r.width > 0
                && r.width <= MAX_GPU_DIM
                && r.height > 0
                && r.height <= MAX_GPU_DIM
                && is_supported_gpu_format(r.format)
                && r.backing.len() <= MAX_BACKING_ENTRIES
                && r.backing
                    .iter()
                    .all(|e| e.addr.checked_add(u64::from(e.len)).is_some())
                && (r.width as usize)
                    .checked_mul(r.height as usize)
                    .and_then(|n| n.checked_mul(4))
                    == Some(r.pixels.len())
        });
        let scanout_ok = decoded.scanout_resource == 0
            || decoded
                .resources
                .get(&decoded.scanout_resource)
                .is_some_and(|r| {
                    decoded.scanout_rect.is_zero()
                        || decoded.scanout_rect.fits_in(r.width, r.height)
                });
        let dirty_ok = decoded
            .dirty_rect
            .is_none_or(|d| d.fits_in(decoded.width, decoded.height));
        let cursor_ok = decoded.cursor.resource_id == 0
            || decoded.resources.contains_key(&decoded.cursor.resource_id);
        if !trailing.is_empty()
            || decoded.width == 0
            || decoded.width > MAX_GPU_DIM
            || decoded.height == 0
            || decoded.height > MAX_GPU_DIM
            || decoded.resources.len() > MAX_GPU_RESOURCES
            || expected_fb != Some(decoded.framebuffer.len())
            || !resources_ok
            || !scanout_ok
            || !dirty_ok
            || !cursor_ok
        {
            return Err(BusError::SnapshotCorrupt {
                component: "virtio-gpu".to_string(),
                msg: "invalid virtio-gpu snapshot".to_string(),
            });
        }
        *self = decoded;
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn make_hdr(resp_type: u32, req_flags: u32, fence_id: u64, ctx_id: u32) -> Vec<u8> {
    let mut hdr = vec![0u8; CTRL_HDR_LEN];
    hdr[0..4].copy_from_slice(&resp_type.to_le_bytes());
    if (req_flags & VIRTIO_GPU_FLAG_FENCE) != 0 {
        hdr[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
        hdr[8..16].copy_from_slice(&fence_id.to_le_bytes());
        hdr[16..20].copy_from_slice(&ctx_id.to_le_bytes());
    }
    hdr
}

fn r_rect(buf: &[u8], off: usize) -> GpuRect {
    GpuRect {
        x: r_u32(buf, off),
        y: r_u32(buf, off + 4),
        width: r_u32(buf, off + 8),
        height: r_u32(buf, off + 12),
    }
}

fn r_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn r_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
