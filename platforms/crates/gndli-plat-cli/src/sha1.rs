// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room RFC 3174 SHA-1 and RFC 4648 Base64 helpers.
//!
//! Strictly scoped to computing the RFC 6455 `Sec-WebSocket-Accept` handshake
//! response header without adding an external dependency.

const WS_HANDSHAKE_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

const SHA1_INIT: [u32; 5] = [
    0x6745_2301,
    0xEFCD_AB89,
    0x98BA_DCFE,
    0x1032_5476,
    0xC3D2_E1F0,
];

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Computes the 20-byte RFC 3174 SHA-1 digest of `data` (for RFC 6455 handshakes only).
#[must_use]
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut state = SHA1_INIT;

    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        compress_block(&mut state, block);
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let final_len = if rem.len() < 56 { 64 } else { 128 };
    tail[final_len - 8..final_len].copy_from_slice(&bit_len.to_be_bytes());
    let (tail_blocks, _rest) = tail[..final_len].as_chunks::<64>();
    for block in tail_blocks {
        compress_block(&mut state, block);
    }

    let mut out = [0u8; 20];
    let (out_words, _rest) = out.as_chunks_mut::<4>();
    for (word, slot) in state.iter().zip(out_words) {
        *slot = word.to_be_bytes();
    }
    out
}

fn compress_block(state: &mut [u32; 5], block: &[u8; 64]) {
    let mut w = [0u32; 80];
    let (words, _rest) = block.as_chunks::<4>();
    for (i, word_bytes) in words.iter().enumerate() {
        w[i] = u32::from_be_bytes(*word_bytes);
    }
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }

    let [mut a, mut b, mut c, mut d, mut e] = *state;
    for (i, &wi) in w.iter().enumerate() {
        let f: u32;
        let k: u32;
        match i {
            0..=19 => {
                f = (b & c) | ((!b) & d);
                k = 0x5A82_7999;
            }
            20..=39 => {
                f = b ^ c ^ d;
                k = 0x6ED9_EBA1;
            }
            40..=59 => {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1B_BCDC;
            }
            _ => {
                f = b ^ c ^ d;
                k = 0xCA62_C1D6;
            }
        }
        let temp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(wi);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = temp;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
}

/// Encodes `data` using the standard RFC 4648 Base64 alphabet with `=` padding.
#[must_use]
pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let (triples, rem) = data.as_chunks::<3>();
    for triple in triples {
        let n = (u32::from(triple[0]) << 16) | (u32::from(triple[1]) << 8) | u32::from(triple[2]);
        out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[(n & 0x3F) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = u32::from(rem[0]) << 16;
            out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
            out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(B64_ALPHABET[((n >> 18) & 0x3F) as usize] as char);
            out.push(B64_ALPHABET[((n >> 12) & 0x3F) as usize] as char);
            out.push(B64_ALPHABET[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Computes the RFC 6455 `Sec-WebSocket-Accept` header value for `client_key`.
#[must_use]
pub fn websocket_accept(client_key: &str) -> String {
    let trimmed = client_key.trim();
    let mut input = Vec::with_capacity(trimmed.len() + WS_HANDSHAKE_GUID.len());
    input.extend_from_slice(trimmed.as_bytes());
    input.extend_from_slice(WS_HANDSHAKE_GUID.as_bytes());
    base64_encode(&sha1(&input))
}
