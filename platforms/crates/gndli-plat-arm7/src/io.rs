// SPDX-License-Identifier: MIT OR Apache-2.0
//! GBA DMA 0-3, Timers 0-3, keypad input, and interrupt controller registers.

use gndli_plat_sdk::{ButtonMask, PlatformError};

use crate::state::{StateReader, StateWriter};

const PRESCALERS: [u32; 4] = [1, 64, 256, 1_024];

/// Events produced by advancing the 4 hardware timers in batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimerEvents {
    /// Interrupt bits to OR into `IF` (bits 3..=6 for timers 0..=3).
    pub irq_flags: u16,
    /// Overflow counts for timers 0..=3 during the elapsed interval.
    pub overflows: [u32; 4],
}

/// Snapshot of a single pending DMA transfer ready to execute on the bus.
#[derive(Debug, Clone, Copy)]
pub struct DmaTransfer {
    /// Initial source address.
    pub src: u32,
    /// Initial destination address.
    pub dst: u32,
    /// Number of units to copy.
    pub count: u32,
    /// `true` for 32-bit word transfers, `false` for 16-bit halfwords.
    pub word32: bool,
    /// Source address adjustment mode (`0=inc, 1=dec, 2=fixed`).
    pub src_ctrl: u16,
    /// Destination address adjustment mode (`0=inc, 1=dec, 2=fixed, 3=inc+reload`).
    pub dst_ctrl: u16,
}

/// State of a single GBA DMA channel (`0..=3`).
#[derive(Debug, Clone, Default)]
pub struct DmaChannel {
    /// Latched source address register (`DMAxSAD`).
    pub sad: u32,
    /// Latched destination address register (`DMAxDAD`).
    pub dad: u32,
    /// Latched word-count register (`DMAxCNT_L`).
    pub cnt_l: u16,
    /// Control register (`DMAxCNT_H`).
    pub cnt_h: u16,
    /// Active internal source pointer.
    pub internal_sad: u32,
    /// Active internal destination pointer.
    pub internal_dad: u32,
    /// Active internal remaining word count.
    pub internal_cnt: u32,
    /// Whether this channel is queued to execute on the next bus cycle.
    pub pending: bool,
}

impl DmaChannel {
    fn enabled(&self) -> bool {
        (self.cnt_h & (1 << 15)) != 0
    }

    fn timing(&self) -> u16 {
        (self.cnt_h >> 12) & 3
    }

    fn reload_count(&self, ch: usize) -> u32 {
        if ch == 3 {
            let v = u32::from(self.cnt_l);
            if v == 0 { 0x1_0000 } else { v }
        } else {
            let v = u32::from(self.cnt_l & 0x3FFF);
            if v == 0 { 0x4000 } else { v }
        }
    }
}

/// State of a single GBA hardware timer (`0..=3`).
#[derive(Debug, Clone, Default)]
pub struct TimerChannel {
    /// Current 16-bit counter value.
    pub counter: u16,
    /// Reload value written to `TMxCNT_L`.
    pub reload: u16,
    /// Control flags (`TMxCNT_H`).
    pub ctrl: u16,
    /// Sub-tick prescaler cycle remainder.
    pub prescaler_accum: u32,
}

/// Aggregated GBA I/O subsystem (DMA, timers, keypad, and IRQ controller).
#[derive(Debug, Clone)]
pub struct Io {
    /// DMA channels `0..=3`.
    pub dma: [DmaChannel; 4],
    /// Hardware timers `0..=3`.
    pub timers: [TimerChannel; 4],
    /// Active host controller button mask.
    pub buttons: ButtonMask,
    /// `KEYCNT` (`0x0400_0132`).
    pub keycnt: u16,
    /// `IE` interrupt enable mask (`0x0400_0200`).
    pub ie: u16,
    /// `IF` interrupt request flags (`0x0400_0202`, write-1-to-clear).
    pub if_reg: u16,
    /// `IME` interrupt master enable (`0x0400_0208`, bit 0).
    pub ime: u16,
    /// `POSTFLG` (`0x0400_0300`).
    pub postflg: u8,
    /// Set when guest software writes `HALTCNT` (`0x0400_0301`).
    pub halt_requested: bool,
}

impl Default for Io {
    fn default() -> Self {
        Self::new()
    }
}

impl Io {
    /// Creates a new I/O controller in post-boot state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dma: [
                DmaChannel::default(),
                DmaChannel::default(),
                DmaChannel::default(),
                DmaChannel::default(),
            ],
            timers: [
                TimerChannel::default(),
                TimerChannel::default(),
                TimerChannel::default(),
                TimerChannel::default(),
            ],
            buttons: ButtonMask::EMPTY,
            keycnt: 0,
            ie: 0,
            if_reg: 0,
            ime: 0,
            postflg: 1,
            halt_requested: false,
        }
    }

    /// Resets all I/O registers while keeping the current host button state.
    pub fn reset(&mut self) {
        self.dma = [
            DmaChannel::default(),
            DmaChannel::default(),
            DmaChannel::default(),
            DmaChannel::default(),
        ];
        self.timers = [
            TimerChannel::default(),
            TimerChannel::default(),
            TimerChannel::default(),
            TimerChannel::default(),
        ];
        self.keycnt = 0;
        self.ie = 0;
        self.if_reg = 0;
        self.ime = 0;
        self.postflg = 1;
        self.halt_requested = false;
    }

    /// Returns the active-low 10-bit `KEYINPUT` register value (`0x0400_0130`).
    #[must_use]
    pub const fn keyinput(&self) -> u16 {
        let mut reg = 0x03FFu16;
        if self.buttons.contains(ButtonMask::A) {
            reg &= !(1 << 0);
        }
        if self.buttons.contains(ButtonMask::B) {
            reg &= !(1 << 1);
        }
        if self.buttons.contains(ButtonMask::SELECT) {
            reg &= !(1 << 2);
        }
        if self.buttons.contains(ButtonMask::START) {
            reg &= !(1 << 3);
        }
        if self.buttons.contains(ButtonMask::RIGHT) {
            reg &= !(1 << 4);
        }
        if self.buttons.contains(ButtonMask::LEFT) {
            reg &= !(1 << 5);
        }
        if self.buttons.contains(ButtonMask::UP) {
            reg &= !(1 << 6);
        }
        if self.buttons.contains(ButtonMask::DOWN) {
            reg &= !(1 << 7);
        }
        if self.buttons.contains(ButtonMask::R) {
            reg &= !(1 << 8);
        }
        if self.buttons.contains(ButtonMask::L) {
            reg &= !(1 << 9);
        }
        reg
    }

    /// Checks whether a keypad interrupt condition holds and updates `IF` bit 12.
    pub fn check_keypad_irq(&mut self) {
        if (self.keycnt & (1 << 14)) == 0 {
            return;
        }
        let mask = self.keycnt & 0x03FF;
        let pressed = (!self.keyinput()) & 0x03FF;
        let cond_and = (self.keycnt & (1 << 15)) != 0;
        let matched = if cond_and {
            mask != 0 && (pressed & mask) == mask
        } else {
            (pressed & mask) != 0
        };
        if matched {
            self.if_reg |= 1 << 12;
        }
    }

    /// Returns `true` if any enabled interrupt is currently pending.
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        (self.ie & self.if_reg & 0x3FFF) != 0
    }

    /// Marks DMA channels matching VBlank start timing (`timing == 1`) as pending.
    pub fn trigger_vblank_dma(&mut self) {
        for ch in &mut self.dma {
            if ch.enabled() && ch.timing() == 1 {
                ch.pending = true;
            }
        }
    }

    /// Marks DMA channels matching HBlank start timing (`timing == 2`) as pending.
    pub fn trigger_hblank_dma(&mut self) {
        for ch in &mut self.dma {
            if ch.enabled() && ch.timing() == 2 {
                ch.pending = true;
            }
        }
    }

    /// Marks DMA1/DMA2 as pending for Direct Sound FIFO refill when configured.
    pub fn trigger_fifo_dma(&mut self, fifo_a: bool, fifo_b: bool) {
        if fifo_a
            && self.dma[1].enabled()
            && self.dma[1].timing() == 3
            && self.dma[1].dad == 0x0400_00A0
        {
            self.dma[1].pending = true;
        }
        if fifo_b
            && self.dma[2].enabled()
            && self.dma[2].timing() == 3
            && self.dma[2].dad == 0x0400_00A4
        {
            self.dma[2].pending = true;
        }
    }

    /// Returns `true` if any DMA channel is currently queued to run.
    #[must_use]
    pub const fn has_pending_dma(&self) -> bool {
        self.dma[0].pending || self.dma[1].pending || self.dma[2].pending || self.dma[3].pending
    }

    /// Pops the highest-priority pending DMA transfer descriptor and updates channel state.
    pub fn take_next_dma(&mut self) -> Option<DmaTransfer> {
        let idx = (0..4usize).find(|&i| self.dma[i].pending)?;
        let ch = &mut self.dma[idx];
        ch.pending = false;
        let timing = ch.timing();
        let sound_fifo = (idx == 1 || idx == 2)
            && timing == 3
            && (ch.dad == 0x0400_00A0 || ch.dad == 0x0400_00A4);

        let word32 = sound_fifo || (ch.cnt_h & (1 << 10)) != 0;
        let count = if sound_fifo { 4 } else { ch.internal_cnt };
        let src_ctrl = (ch.cnt_h >> 7) & 3;
        let dst_ctrl = if sound_fifo { 2 } else { (ch.cnt_h >> 5) & 3 };
        let step: u32 = if word32 { 4 } else { 2 };
        let src = ch.internal_sad & !(step - 1);
        let dst = ch.internal_dad & !(step - 1);

        let total = count.wrapping_mul(step);
        ch.internal_sad = match src_ctrl {
            0 => src.wrapping_add(total),
            1 => src.wrapping_sub(total),
            _ => src,
        };
        ch.internal_dad = match dst_ctrl {
            0 => dst.wrapping_add(total),
            1 => dst.wrapping_sub(total),
            3 => ch.dad,
            _ => dst,
        };

        let irq = (ch.cnt_h & (1 << 14)) != 0;
        let repeat = (ch.cnt_h & (1 << 9)) != 0 && timing != 0;
        if repeat {
            ch.internal_cnt = ch.reload_count(idx);
        } else {
            ch.cnt_h &= !(1 << 15);
        }
        if irq {
            self.if_reg |= 1 << (8 + idx);
        }

        Some(DmaTransfer {
            src,
            dst,
            count,
            word32,
            src_ctrl,
            dst_ctrl,
        })
    }

    /// Writes a DMA register halfword (`offset` in `0x0B0..0x0E0`).
    pub fn write_dma16(&mut self, offset: u32, val: u16) {
        let rel = (offset - 0x0B0) as usize;
        let ch_idx = rel / 12;
        let field = rel % 12;
        if ch_idx >= 4 {
            return;
        }
        let sad_mask: u32 = if ch_idx == 0 {
            0x07FF_FFFF
        } else {
            0x0FFF_FFFF
        };
        let dad_mask: u32 = if ch_idx == 3 {
            0x0FFF_FFFF
        } else {
            0x07FF_FFFF
        };
        let ch = &mut self.dma[ch_idx];
        match field {
            0 => ch.sad = ((ch.sad & 0xFFFF_0000) | u32::from(val)) & sad_mask,
            2 => ch.sad = ((ch.sad & 0x0000_FFFF) | (u32::from(val) << 16)) & sad_mask,
            4 => ch.dad = ((ch.dad & 0xFFFF_0000) | u32::from(val)) & dad_mask,
            6 => ch.dad = ((ch.dad & 0x0000_FFFF) | (u32::from(val) << 16)) & dad_mask,
            8 => ch.cnt_l = val,
            10 => {
                let was_enabled = ch.enabled();
                ch.cnt_h = val & 0xFFE0;
                if !was_enabled && ch.enabled() {
                    ch.internal_sad = ch.sad;
                    ch.internal_dad = ch.dad;
                    ch.internal_cnt = ch.reload_count(ch_idx);
                    if ch.timing() == 0 {
                        ch.pending = true;
                    }
                } else if !ch.enabled() {
                    ch.pending = false;
                }
            }
            _ => {}
        }
    }

    /// Reads a DMA control halfword (`DMAxCNT_H`).
    #[must_use]
    pub fn read_dma16(&self, offset: u32) -> u16 {
        let rel = (offset - 0x0B0) as usize;
        let ch_idx = rel / 12;
        let field = rel % 12;
        if ch_idx < 4 && field == 10 {
            self.dma[ch_idx].cnt_h
        } else {
            0
        }
    }

    /// Writes a timer register halfword (`offset` in `0x100..0x110`).
    pub fn write_timer16(&mut self, offset: u32, val: u16) {
        let idx = ((offset - 0x100) >> 2) as usize;
        let is_ctrl = (offset & 2) != 0;
        let tm = &mut self.timers[idx];
        if is_ctrl {
            let was_enabled = (tm.ctrl & 0x80) != 0;
            tm.ctrl = val & 0xC7;
            if !was_enabled && (tm.ctrl & 0x80) != 0 {
                tm.counter = tm.reload;
                tm.prescaler_accum = 0;
            }
        } else {
            tm.reload = val;
        }
    }

    /// Reads a timer register halfword (`offset` in `0x100..0x110`).
    #[must_use]
    pub fn read_timer16(&self, offset: u32) -> u16 {
        let idx = ((offset - 0x100) >> 2) as usize;
        if (offset & 2) != 0 {
            self.timers[idx].ctrl
        } else {
            self.timers[idx].counter
        }
    }

    /// Advances all 4 timers in O(1) time by `cycles` CPU cycles.
    pub fn step_timers(&mut self, cycles: u32) -> TimerEvents {
        let mut events = TimerEvents::default();
        for idx in 0..4usize {
            let ctrl = self.timers[idx].ctrl;
            if (ctrl & 0x80) == 0 {
                continue;
            }
            let cascade = idx > 0 && (ctrl & 0x04) != 0;
            let ticks = if cascade {
                u64::from(events.overflows[idx - 1])
            } else {
                let prescaler = u64::from(PRESCALERS[(ctrl & 3) as usize]);
                let total = u64::from(self.timers[idx].prescaler_accum) + u64::from(cycles);
                self.timers[idx].prescaler_accum = (total % prescaler) as u32;
                total / prescaler
            };
            if ticks == 0 {
                continue;
            }
            let counter = self.timers[idx].counter;
            let reload = self.timers[idx].reload;
            let to_first = 0x1_0000u64 - u64::from(counter);
            if ticks < to_first {
                self.timers[idx].counter = counter.wrapping_add(ticks as u16);
            } else {
                let after = ticks - to_first;
                let period = (0x1_0000u64 - u64::from(reload)).max(1);
                let ovf = 1 + after / period;
                self.timers[idx].counter = reload.wrapping_add((after % period) as u16);
                events.overflows[idx] = ovf.min(u64::from(u32::MAX)) as u32;
                if (ctrl & 0x40) != 0 {
                    events.irq_flags |= 1 << (3 + idx);
                }
            }
        }
        events
    }

    /// Returns the CPU cycles until the soonest enabled timer requiring CPU/FIFO service overflows.
    #[must_use]
    pub fn cycles_until_next_timer_event(&self, watch_t0: bool, watch_t1: bool) -> u32 {
        let mut soonest = u32::MAX;
        for (idx, tm) in self.timers.iter().enumerate() {
            if (tm.ctrl & 0x80) == 0 {
                continue;
            }
            if idx > 0 && (tm.ctrl & 0x04) != 0 {
                continue;
            }
            let irq_en = (tm.ctrl & 0x40) != 0;
            let next_cascade_irq = idx < 3
                && (self.timers[idx + 1].ctrl & 0x84) == 0x84
                && (self.timers[idx + 1].ctrl & 0x40) != 0;
            let fifo_watch = (idx == 0 && watch_t0) || (idx == 1 && watch_t1);
            if !irq_en && !next_cascade_irq && !fifo_watch {
                continue;
            }
            let prescaler = u64::from(PRESCALERS[(tm.ctrl & 3) as usize]);
            let ticks = 0x1_0000u64 - u64::from(tm.counter);
            let cycles = (ticks * prescaler).saturating_sub(u64::from(tm.prescaler_accum));
            let clamped = cycles.clamp(1, u64::from(u32::MAX)) as u32;
            if clamped < soonest {
                soonest = clamped;
            }
        }
        soonest
    }

    /// Serializes I/O controller state into `w`.
    pub fn write_state(&self, w: &mut StateWriter) {
        for ch in &self.dma {
            w.push_u32(ch.sad);
            w.push_u32(ch.dad);
            w.push_u16(ch.cnt_l);
            w.push_u16(ch.cnt_h);
            w.push_u32(ch.internal_sad);
            w.push_u32(ch.internal_dad);
            w.push_u32(ch.internal_cnt);
            w.push_bool(ch.pending);
        }
        for tm in &self.timers {
            w.push_u16(tm.counter);
            w.push_u16(tm.reload);
            w.push_u16(tm.ctrl);
            w.push_u32(tm.prescaler_accum);
        }
        w.push_u32(self.buttons.bits());
        w.push_u16(self.keycnt);
        w.push_u16(self.ie);
        w.push_u16(self.if_reg);
        w.push_u16(self.ime);
        w.push_u8(self.postflg);
        w.push_bool(self.halt_requested);
    }

    /// Restores I/O controller state from `r`.
    pub fn read_state(&mut self, r: &mut StateReader<'_>) -> Result<(), PlatformError> {
        let mut dma = [
            DmaChannel::default(),
            DmaChannel::default(),
            DmaChannel::default(),
            DmaChannel::default(),
        ];
        for (idx, ch) in dma.iter_mut().enumerate() {
            ch.sad = r.read_u32()?;
            ch.dad = r.read_u32()?;
            ch.cnt_l = r.read_u16()?;
            ch.cnt_h = r.read_u16()?;
            ch.internal_sad = r.read_u32()?;
            ch.internal_dad = r.read_u32()?;
            let internal_cnt = r.read_u32()?;
            let max_cnt = if idx == 3 { 0x1_0000 } else { 0x4000 };
            if internal_cnt > max_cnt {
                return Err(PlatformError::InvalidSnapshot(
                    "DMA internal count exceeds hardware limit",
                ));
            }
            ch.internal_cnt = internal_cnt;
            ch.pending = r.read_bool()?;
        }
        let mut timers = [
            TimerChannel::default(),
            TimerChannel::default(),
            TimerChannel::default(),
            TimerChannel::default(),
        ];
        for tm in &mut timers {
            tm.counter = r.read_u16()?;
            tm.reload = r.read_u16()?;
            tm.ctrl = r.read_u16()?;
            let prescaler = PRESCALERS[(tm.ctrl & 3) as usize];
            tm.prescaler_accum = r.read_u32()? % prescaler;
        }
        let buttons = ButtonMask::from_bits(r.read_u32()?);
        let keycnt = r.read_u16()?;
        let ie = r.read_u16()?;
        let if_reg = r.read_u16()?;
        let ime = r.read_u16()? & 1;
        let postflg = r.read_u8()?;
        let halt_requested = r.read_bool()?;

        self.dma = dma;
        self.timers = timers;
        self.buttons = buttons;
        self.keycnt = keycnt;
        self.ie = ie;
        self.if_reg = if_reg;
        self.ime = ime;
        self.postflg = postflg;
        self.halt_requested = halt_requested;
        Ok(())
    }
}
