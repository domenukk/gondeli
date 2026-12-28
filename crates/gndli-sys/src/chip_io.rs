//! Interactive serial RX/TX and host-driven `VirtioInput` flushing helpers on [`Chip`].

#![forbid(unsafe_code)]

use crate::chip::Chip;
use crate::error::SysError;
use crate::periph::{Pl011Uart, Uart16550, VirtioConsole, VirtioMmio};

impl Chip {
    /// Inject host-to-guest serial bytes into mapped UARTs (`COM1`, `Pl011Uart`, `Uart16550`) and
    /// any guest-ready `VirtioConsole` (or any `VirtioConsole` when no hardware UART is mounted).
    ///
    /// Returns the number of bytes accepted by the primary target, propagates any resulting IRQ,
    /// and immediately wakes `waiting_for_irq` when at least one byte was accepted.
    pub fn push_uart_rx(&mut self, bytes: &[u8]) -> Result<usize, SysError> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let mut accepted = 0usize;
        let mut has_hw_uart = false;

        if let Some(ref router) = self.io_ports {
            has_hw_uart = true;
            if let Ok(mut guard) = router.lock() {
                let before = guard.com1.rx_len();
                guard.com1.push_rx(bytes);
                accepted = accepted.max(guard.com1.rx_len().saturating_sub(before));
            }
        }

        let bases: Vec<u64> = self.bus.mappings_info().iter().map(|m| m.base).collect();
        let mut console_bases = Vec::new();
        for &base in &bases {
            if let Some(pl011) = self.bus.device_as_mut::<Pl011Uart>(base) {
                has_hw_uart = true;
                let before = pl011.rx_len();
                pl011.push_rx(bytes);
                accepted = accepted.max(pl011.rx_len().saturating_sub(before));
            } else if let Some(uart) = self.bus.device_as_mut::<Uart16550>(base) {
                has_hw_uart = true;
                let before = uart.rx_len();
                uart.push_rx(bytes);
                accepted = accepted.max(uart.rx_len().saturating_sub(before));
            } else if let Some(virtio) = self.bus.device_as::<VirtioMmio>(base)
                && virtio.device_as::<VirtioConsole>().is_some()
            {
                let rx_ready = virtio
                    .queues()
                    .first()
                    .is_some_and(|q| q.ready && q.num > 0);
                console_bases.push(ConsoleTarget { base, rx_ready });
            }
        }

        let mut pushed_console = false;
        for target in console_bases {
            if !target.rx_ready && has_hw_uart {
                continue;
            }
            if let Some(virtio) = self.bus.device_as_mut::<VirtioMmio>(target.base)
                && let Some(con) = virtio.device_as_mut::<VirtioConsole>()
            {
                let before = con.rx_len();
                con.push_rx(bytes);
                accepted = accepted.max(con.rx_len().saturating_sub(before));
                pushed_console = true;
            }
        }

        if accepted > 0 {
            if pushed_console {
                let _flushed = self.flush_host_virtio_queues()?;
            }
            self.poll_peripheral_irqs()?;
            self.waiting_for_irq = false;
        }
        Ok(accepted)
    }

    /// Incrementally drain and return all newly transmitted serial bytes across `COM1`,
    /// `Pl011Uart`, `Uart16550`, and `VirtioConsole` peripherals on this chip.
    pub fn drain_uart_tx(&mut self) -> Vec<u8> {
        self.drain_uart_tx_bounded(usize::MAX)
    }

    /// Incrementally drain and return up to `max_bytes` newly transmitted serial bytes across
    /// `COM1`, `Pl011Uart`, `Uart16550`, and `VirtioConsole` peripherals in deterministic order,
    /// leaving any remaining unread bytes buffered.
    pub fn drain_uart_tx_bounded(&mut self, max_bytes: usize) -> Vec<u8> {
        if max_bytes == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(ref router) = self.io_ports
            && let Ok(mut guard) = router.lock()
        {
            append_tx_chunk(&mut out, guard.com1.take_tx_up_to(max_bytes));
            if out.len() >= max_bytes {
                return out;
            }
        }
        let bases: Vec<u64> = self.bus.mappings_info().iter().map(|m| m.base).collect();
        for base in bases {
            let remaining = max_bytes - out.len();
            if remaining == 0 {
                break;
            }
            if let Some(pl011) = self.bus.device_as_mut::<Pl011Uart>(base) {
                append_tx_chunk(&mut out, pl011.take_tx_up_to(remaining));
            } else if let Some(uart) = self.bus.device_as_mut::<Uart16550>(base) {
                append_tx_chunk(&mut out, uart.take_tx_up_to(remaining));
            } else if let Some(virtio) = self.bus.device_as_mut::<VirtioMmio>(base)
                && let Some(con) = virtio.device_as_mut::<VirtioConsole>()
            {
                append_tx_chunk(&mut out, con.take_tx_up_to(remaining));
            }
        }
        out
    }

    /// Return the total number of unread TX bytes currently buffered across `COM1`,
    /// `Pl011Uart`, `Uart16550`, and `VirtioConsole` peripherals without draining them.
    #[must_use]
    pub fn pending_uart_tx_len(&self) -> usize {
        let mut total = 0usize;
        if let Some(ref router) = self.io_ports
            && let Ok(guard) = router.lock()
        {
            total = total.saturating_add(guard.com1.tx_bytes().len());
        }
        self.bus.for_each_device(|_base, dev| {
            let len = if let Some(pl011) = dev.as_any().downcast_ref::<Pl011Uart>() {
                pl011.tx_bytes().len()
            } else if let Some(uart) = dev.as_any().downcast_ref::<Uart16550>() {
                uart.tx_bytes().len()
            } else if let Some(virtio) = dev.as_any().downcast_ref::<VirtioMmio>()
                && let Some(con) = virtio.device_as::<VirtioConsole>()
            {
                con.tx_bytes().len()
            } else {
                0
            };
            total = total.saturating_add(len);
        });
        total
    }

    /// Flush queued host-to-guest events for all ready `VirtioInput` / `VirtioConsole` queues into
    /// guest virtqueue descriptors, propagate raised IRQs, and wake `waiting_for_irq` if delivered.
    pub fn flush_virtio_input(&mut self) -> Result<usize, SysError> {
        let delivered = self.flush_host_virtio_queues()?;
        if delivered > 0 {
            self.poll_peripheral_irqs()?;
            self.waiting_for_irq = false;
        }
        Ok(delivered)
    }
}

fn append_tx_chunk(out: &mut Vec<u8>, chunk: Vec<u8>) {
    if chunk.is_empty() {
        return;
    }
    if out.is_empty() {
        *out = chunk;
    } else {
        out.extend_from_slice(&chunk);
    }
}

struct ConsoleTarget {
    base: u64,
    rx_ready: bool,
}
