// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Causal UTF-8 bridge, byte-level BPE decoder, and FP8/UE8M0->FP16 codecs for Layer-1 Engram graft.
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::{Context, Result, anyhow};
use serde_json::Value;
use std::path::Path;

// Causal RFC 3629 UTF-8 byte window.
#[derive(Clone, Debug, Default)]
pub(super) struct CausalUtf8Bridge {
    max_bytes: usize,
    win: Vec<u8>,
    pend: Vec<u8>,
}

impl CausalUtf8Bridge {
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            win: Vec::new(),
            pend: Vec::new(),
        }
    }

    pub(super) fn reset(&mut self) {
        self.win.clear();
        self.pend.clear();
    }

    fn seq_len(lead: u8) -> Option<usize> {
        match lead {
            0x00..=0x7F => Some(1),
            0xC2..=0xDF => Some(2),
            0xE0..=0xEF => Some(3),
            0xF0..=0xF4 => Some(4),
            _ => None,
        }
    }

    fn second_ok(lead: u8, second: u8) -> bool {
        if !(0x80..=0xBF).contains(&second) {
            return false;
        }
        match lead {
            0xE0 => second >= 0xA0,
            0xED => second <= 0x9F,
            0xF0 => second >= 0x90,
            0xF4 => second <= 0x8F,
            _ => true,
        }
    }

    fn truncate(&mut self) {
        while self.win.len() > self.max_bytes {
            if let Some(p) = self.win[1..].iter().position(|b| (b & 0xC0) != 0x80) {
                self.win.drain(..=p);
            } else {
                self.win.clear();
            }
        }
    }

    fn restart(&mut self, b: u8) {
        self.reset();
        match Self::seq_len(b) {
            Some(1) => self.win.push(b),
            Some(_) => self.pend.push(b),
            None => {}
        }
    }

    pub(super) fn step(&mut self, token_bytes: &[u8]) -> Option<String> {
        for &b in token_bytes {
            if self.pend.is_empty() {
                match Self::seq_len(b) {
                    Some(1) => {
                        self.win.push(b);
                        self.truncate();
                    }
                    Some(_) => self.pend.push(b),
                    None => self.reset(),
                }
                continue;
            }
            let Some(&lead) = self.pend.first() else {
                continue;
            };
            let Some(need) = Self::seq_len(lead) else {
                self.reset();
                continue;
            };
            if (self.pend.len() == 1 && !Self::second_ok(lead, b))
                || (self.pend.len() > 1 && !(0x80..=0xBF).contains(&b))
            {
                self.restart(b);
                continue;
            }
            self.pend.push(b);
            if self.pend.len() == need {
                self.win.extend_from_slice(&self.pend);
                self.pend.clear();
                self.truncate();
            }
        }
        if !self.pend.is_empty() || self.win.is_empty() {
            None
        } else {
            String::from_utf8(self.win.clone()).ok()
        }
    }
}

// Exact GPT-2 / o200k byte-level BPE inverse map (packed 256 + n for non-printable bytes).
pub(super) fn byte_level_char_to_byte(c: char) -> Option<u8> {
    match c as u32 {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => u8::try_from(c as u32).ok(),
        256..=288 => u8::try_from((c as u32) - 256).ok(),
        289..=322 => u8::try_from((c as u32) - 289 + 0x7F).ok(),
        323 => Some(0xAD),
        _ => None,
    }
}

pub(crate) fn load_recipient_id_to_bytes(tokenizer_json: &Path) -> Result<Vec<Option<Vec<u8>>>> {
    let text = std::fs::read_to_string(tokenizer_json)
        .with_context(|| format!("reading {}", tokenizer_json.display()))?;
    let root: Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing {}", tokenizer_json.display()))?;
    let vocab = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("tokenizer.json has no model.vocab object"))?;
    let mut max_id = 0usize;
    for v in vocab.values() {
        if let Some(id) = v.as_i64().filter(|i| *i >= 0) {
            max_id = max_id.max(id as usize + 1);
        }
    }
    let mut out: Vec<Option<Vec<u8>>> = vec![None; max_id];
    for (token, v) in vocab {
        let Some(id) = v.as_i64().filter(|i| *i >= 0) else {
            continue;
        };
        let mut bytes = Vec::with_capacity(token.len());
        let mut ok = true;
        for c in token.chars() {
            match byte_level_char_to_byte(c) {
                Some(b) => bytes.push(b),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            out[id as usize] = Some(bytes);
        }
    }
    Ok(out)
}

pub(super) fn build_fp8_e4m3_lut() -> [f32; 256] {
    std::array::from_fn(|i| {
        let sign = if i & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let (e, m) = (((i >> 3) & 0xF) as i32, (i & 0x7) as f32);
        if e == 15 && m == 7.0 {
            return 0.0;
        }
        let v = if e == 0 {
            (m / 8.0) * 2f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e - 7)
        };
        sign * v
    })
}

pub(super) fn build_ue8m0_lut() -> [f32; 256] {
    std::array::from_fn(|i| {
        if i == 255 {
            0.0
        } else {
            2f32.powi(i as i32 - 127)
        }
    })
}

pub(super) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7C00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = ((mant | 0x0080_0000) >> (14 - exp16)) as u16;
        return sign | ((m + 1) >> 1);
    }
    let half_m = mant >> 13;
    let carry = u32::from(mant & 0x1FFF > 0x1000 || (mant & 0x1FFF == 0x1000 && (half_m & 1) != 0));
    let out_m = half_m + carry;
    if out_m >= 0x400 {
        let next = exp16 + 1;
        if next >= 31 {
            sign | 0x7C00
        } else {
            sign | ((next as u16) << 10)
        }
    } else {
        sign | ((exp16 as u16) << 10) | (out_m as u16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bridge(max: usize) -> CausalUtf8Bridge {
        CausalUtf8Bridge::new(max)
    }

    #[test]
    fn ascii_and_split_multibyte() {
        let mut b = bridge(256);
        assert_eq!(b.step(b"hi").as_deref(), Some("hi"));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xC3]), None);
        assert_eq!(b.step(&[0xA9]), Some("é".to_string()));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xF0, 0x9F]), None);
        assert_eq!(b.step(&[0x98, 0x80]), Some("😀".to_string()));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xE0, 0x80]), None);
        assert_eq!(b.step(b"A").as_deref(), Some("A"));
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xED, 0xA0]), None);
        assert_eq!(b.step(b"B").as_deref(), Some("B"));
    }

    #[test]
    fn invalid_byte_resets_and_cap() {
        let mut b = bridge(256);
        assert_eq!(b.step(&[0xFF, b'd']).as_deref(), Some("d"));
        let mut b = bridge(256);
        let out = b.step(&vec![b'x'; 300]);
        assert_eq!(out.map(|s| s.len()), Some(256));
        let mut b = bridge(3);
        assert_eq!(b.step("éé".as_bytes()).as_deref(), Some("é"));
        b.reset();
        assert_eq!(b.step(b"z").as_deref(), Some("z"));
    }

    #[test]
    fn lut_and_f16() {
        let fp8 = build_fp8_e4m3_lut();
        assert_eq!(fp8[0], 0.0);
        assert_eq!(fp8[0x7E], 448.0);
        assert_eq!(fp8[0x7F], 0.0);
        assert_eq!(fp8[0xFF], 0.0);
        let ue = build_ue8m0_lut();
        assert_eq!(ue[127], 1.0);
        assert_eq!(ue[128], 2.0);
        assert_eq!(ue[255], 0.0);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(f32::NAN), 0x7E00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    }

    #[test]
    fn byte_level_bijection() {
        assert_eq!(byte_level_char_to_byte('a'), Some(b'a'));
        assert_eq!(byte_level_char_to_byte('Ā'), Some(0));
        assert_eq!(byte_level_char_to_byte('Ġ'), Some(b' '));
        assert_eq!(byte_level_char_to_byte('Ċ'), Some(b'\n'));
        assert_eq!(byte_level_char_to_byte(' '), None);
        assert_eq!(byte_level_char_to_byte('é'), Some(233));
        assert_eq!(byte_level_char_to_byte('\u{143}'), Some(0xAD));
        let mut seen = [false; 256];
        for cp in 0u32..=512 {
            if let Some(ch) = char::from_u32(cp)
                && let Some(b) = byte_level_char_to_byte(ch)
            {
                assert!(!seen[b as usize], "duplicate byte {b}");
                seen[b as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn verify_snapshot_rollback() {
        let mut b = bridge(256);
        assert_eq!(b.step(b"hello ").as_deref(), Some("hello "));
        let snap = b.clone();
        assert_eq!(b.step(b"world").as_deref(), Some("hello world"));
        b = snap;
        assert_eq!(b.step(b"there").as_deref(), Some("hello there"));
    }
}
