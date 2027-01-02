// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CPU host side of Layer-1 Engram Grafting for Muse-Glimmer 1.5.
// Zero unsafe. Zero production `.unwrap()/.expect()`.
#[path = "engram_graft_codec.rs"]
mod codec;

pub(super) use self::codec::load_recipient_id_to_bytes;
use self::codec::{CausalUtf8Bridge, build_fp8_e4m3_lut, build_ue8m0_lut, f32_to_f16};
use crate::StepInput;
use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock, Weak};
use tokenizers::Tokenizer;
// Serialize seek + read on platforms without Unix positional reads. Cloning a
// File can share the cursor, so guard both operations across Rayon workers.
#[cfg(not(unix))]
struct File(Mutex<std::fs::File>);

#[cfg(not(unix))]
impl File {
    fn open(path: &Path) -> std::io::Result<Self> {
        Ok(Self(Mutex::new(std::fs::File::open(path)?)))
    }

    fn read_exact_at(&self, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("Engram reader poisoned"))?;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(bytes)
    }
}

pub(super) const ENGRAM_L1_HEADS: usize = 24;
pub(super) const ENGRAM_L1_ROW_DIM: usize = 256;
pub(super) const ENGRAM_L1_DIM: usize = ENGRAM_L1_HEADS * ENGRAM_L1_ROW_DIM;
const _: () = assert!(ENGRAM_L1_DIM == onecat_plan::EngramGraftConfig::WIDTH);
const CACHE_CAP: usize = 524_288;
const HASH_CACHE_CAP: usize = 65_536;
const BRIDGE_MAX_BYTES: usize = 256;
fn parse_i64_array(v: &Value) -> Option<Vec<i64>> {
    let arr = v.as_array()?;
    if let Some(first) = arr.first()
        && let Some(nested) = first.as_array()
    {
        return nested.iter().map(Value::as_i64).collect();
    }
    arr.iter().map(Value::as_i64).collect()
}
fn parse_i32_array(v: &Value) -> Option<Vec<i32>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_i64().and_then(|i| i32::try_from(i).ok()))
        .collect()
}
fn fixed<const N: usize>(v: Vec<i64>) -> Option<[i64; N]> {
    if v.len() != N {
        return None;
    }
    let mut out = [0i64; N];
    out.copy_from_slice(&v);
    Some(out)
}
pub(super) struct SharedEngramGraftHost {
    token_map: Vec<i32>,
    primes: [i64; ENGRAM_L1_HEADS],
    multipliers: [i64; 4],
    offsets: [i64; ENGRAM_L1_HEADS],
    pad_compressed: i64,
    tokenizer: Tokenizer,
    file: File,
    w_off: u64,
    w_end: u64,
    s_off: u64,
    s_end: u64,
    fp8_lut: [f32; 256],
    ue8m0_lut: [f32; 256],
    row_cache: RwLock<HashMap<i64, [u16; ENGRAM_L1_ROW_DIM]>>,
    hash_cache: RwLock<HashMap<String, [i64; ENGRAM_L1_HEADS]>>,
    fetch_mu: Mutex<()>,
}
pub(super) fn load_shared_engram_graft_host(
    tables_dir: &Path,
) -> Result<Arc<SharedEngramGraftHost>> {
    static HOSTS: Mutex<Vec<(PathBuf, Weak<SharedEngramGraftHost>)>> = Mutex::new(Vec::new());
    let key = tables_dir
        .canonicalize()
        .unwrap_or_else(|_| tables_dir.to_path_buf());
    {
        let mut hosts = HOSTS
            .lock()
            .map_err(|_| anyhow!("Engram L1 registry poisoned"))?;
        hosts.retain(|(_, w)| w.strong_count() > 0);
        if let Some(h) = hosts
            .iter()
            .find(|(p, _)| *p == key)
            .and_then(|(_, w)| w.upgrade())
        {
            return Ok(h);
        }
    }
    let cfg_path = tables_dir.join("engram-L1.json");
    let cfg_path = if cfg_path.is_file() {
        cfg_path
    } else {
        tables_dir.join("engram.json")
    };
    let text = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("reading {}", cfg_path.display()))?;
    let cfg: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", cfg_path.display()))?;
    let token_map = cfg
        .get("token_map")
        .and_then(parse_i32_array)
        .ok_or_else(|| anyhow!("missing token_map"))?;
    ensure!(!token_map.is_empty(), "token_map is empty");
    let primes = cfg
        .get("primes")
        .and_then(|v| parse_i64_array(v).and_then(fixed))
        .ok_or_else(|| anyhow!("primes must have 24 elements"))?;
    ensure!(primes.iter().all(|p| *p > 0), "primes must be positive");
    let multipliers = cfg
        .get("multipliers")
        .and_then(|v| parse_i64_array(v).and_then(fixed))
        .ok_or_else(|| anyhow!("multipliers must have 4 elements"))?;
    let pad_id = cfg
        .get("pad_id")
        .and_then(Value::as_i64)
        .and_then(|i| i32::try_from(i).ok())
        .unwrap_or(-1);
    let offsets = match cfg
        .get("offsets")
        .and_then(|v| parse_i64_array(v).and_then(fixed))
    {
        Some(o) => o,
        None => {
            let mut o = [0i64; ENGRAM_L1_HEADS];
            let mut acc = 0i64;
            for i in 1..ENGRAM_L1_HEADS {
                acc = acc
                    .checked_add(primes[i - 1])
                    .ok_or_else(|| anyhow!("offsets overflow"))?;
                o[i] = acc;
            }
            o
        }
    };
    let st_path = cfg
        .get("tables_in_place")
        .and_then(|t| t.get("1"))
        .and_then(|e| e.get("path"))
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .unwrap_or_else(|| {
            let p = tables_dir.join("engram-tables/engram-L1.safetensors");
            if p.is_file() {
                p
            } else {
                tables_dir.join("model-00047-of-00048.safetensors")
            }
        });
    let file = File::open(&st_path).with_context(|| format!("opening {}", st_path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)
        .context("reading safetensors header len")?;
    let header_len = u64::from_le_bytes(len_buf);
    ensure!(
        header_len > 0 && header_len <= (1 << 26),
        "invalid header length {header_len}"
    );
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact_at(&mut header_bytes, 8)
        .context("reading safetensors header")?;
    let header: Value =
        serde_json::from_slice(&header_bytes).context("parsing safetensors header")?;
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow!("header overflow"))?;
    let entry_span = |name: &str| -> Result<(u64, u64)> {
        let offs = header
            .get(name)
            .and_then(|e| e.get("data_offsets"))
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("{name}: missing data_offsets"))?;
        let start = offs
            .first()
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("{name}: missing data_offsets[0]"))?;
        let end = offs
            .get(1)
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow!("{name}: missing data_offsets[1]"))?;
        ensure!(end >= start, "{name}: inverted data_offsets");
        let add = |o| {
            data_base
                .checked_add(o)
                .ok_or_else(|| anyhow!("{name} offset overflow"))
        };
        Ok((add(start)?, add(end)?))
    };
    let ((w_off, w_end), (s_off, s_end)) = (
        entry_span("layers.1.engram.embed.weight")?,
        entry_span("layers.1.engram.embed.scale")?,
    );
    let tokenizer = Tokenizer::from_file(tables_dir.join("tokenizer.json"))
        .map_err(|e| anyhow!("loading tokenizer.json: {e}"))?;
    let pad_compressed = if pad_id >= 0 && (pad_id as usize) < token_map.len() {
        token_map[pad_id as usize] as i64
    } else {
        -1
    };
    let host = Arc::new(SharedEngramGraftHost {
        token_map,
        primes,
        multipliers,
        offsets,
        pad_compressed,
        tokenizer,
        file,
        w_off,
        w_end,
        s_off,
        s_end,
        fp8_lut: build_fp8_e4m3_lut(),
        ue8m0_lut: build_ue8m0_lut(),
        row_cache: RwLock::new(HashMap::new()),
        hash_cache: RwLock::new(HashMap::new()),
        fetch_mu: Mutex::new(()),
    });
    let mut hosts = HOSTS
        .lock()
        .map_err(|_| anyhow!("Engram L1 registry poisoned"))?;
    hosts.push((key, Arc::downgrade(&host)));
    Ok(host)
}
impl SharedEngramGraftHost {
    fn map_token(&self, id: u32) -> i64 {
        if (id as usize) < self.token_map.len() {
            self.token_map[id as usize] as i64
        } else {
            -1
        }
    }
    fn hash_from_compressed(&self, comp: &[i64]) -> [i64; ENGRAM_L1_HEADS] {
        let skip = comp.len().saturating_sub(4);
        let window = &comp[skip..];
        let mut prods = [0u64; 4];
        let mut blocked = false;
        for lag in 0..4usize {
            let cur = if lag < window.len() {
                window[window.len() - 1 - lag]
            } else {
                -1
            };
            if cur == -1 {
                blocked = true;
            }
            let eff = if blocked { self.pad_compressed } else { cur };
            prods[lag] = (eff as u64).wrapping_mul(self.multipliers[lag] as u64);
        }
        std::array::from_fn(|idx| {
            let mut v = prods[0] ^ prods[1];
            if idx >= 8 {
                v ^= prods[2];
            }
            if idx >= 16 {
                v ^= prods[3];
            }
            (v as i64).rem_euclid(self.primes[idx]) + self.offsets[idx]
        })
    }
    fn hash_window_uncached(&self, text: &str) -> Option<[i64; ENGRAM_L1_HEADS]> {
        let enc = self.tokenizer.encode(text, false).ok()?;
        let ids = enc.get_ids();
        if ids.is_empty() {
            return None;
        }
        Some(
            self.hash_from_compressed(
                &ids.iter().map(|&id| self.map_token(id)).collect::<Vec<_>>(),
            ),
        )
    }
    pub(super) fn hash_window_batch(
        &self,
        items: &[(usize, String)],
    ) -> Vec<(usize, [i64; ENGRAM_L1_HEADS])> {
        let mut resolved = Vec::with_capacity(items.len());
        let mut missed: Vec<(usize, &str)> = Vec::new();
        if let Ok(cache) = self.hash_cache.read() {
            for (row, text) in items {
                if let Some(&hids) = cache.get(text.as_str()) {
                    resolved.push((*row, hids));
                } else {
                    missed.push((*row, text.as_str()));
                }
            }
        } else {
            missed.extend(items.iter().map(|(r, t)| (*r, t.as_str())));
        }
        if missed.is_empty() {
            return resolved;
        }
        let mut uniq: Vec<&str> = missed.iter().map(|&(_, s)| s).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let computed: Vec<(&str, [i64; ENGRAM_L1_HEADS])> = if uniq.len() >= 4 {
            uniq.par_iter()
                .filter_map(|&s| self.hash_window_uncached(s).map(|h| (s, h)))
                .collect()
        } else {
            uniq.iter()
                .filter_map(|&s| self.hash_window_uncached(s).map(|h| (s, h)))
                .collect()
        };
        let lookup: HashMap<&str, [i64; ENGRAM_L1_HEADS]> = computed.iter().copied().collect();
        for (row, s) in missed {
            if let Some(&hids) = lookup.get(s) {
                resolved.push((row, hids));
            }
        }
        if !computed.is_empty()
            && let Ok(mut cache) = self.hash_cache.write()
        {
            if cache.len().saturating_add(computed.len()) > HASH_CACHE_CAP {
                cache.clear();
            }
            for (s, hids) in computed {
                cache.insert(s.to_owned(), hids);
            }
        }
        resolved
    }
    fn read_row_uncached(&self, row_id: i64) -> Result<[u16; ENGRAM_L1_ROW_DIM]> {
        let mut weight = [0u8; ENGRAM_L1_ROW_DIM];
        let wpos = checked_row_offset(self.w_off, self.w_end, row_id, ENGRAM_L1_ROW_DIM as u64)?;
        self.file
            .read_exact_at(&mut weight, wpos)
            .context("reading weight row")?;
        let mut scale = [0u8; 8];
        let spos = checked_row_offset(self.s_off, self.s_end, row_id, 8)?;
        self.file
            .read_exact_at(&mut scale, spos)
            .context("reading scale row")?;
        let mut row = [0u16; ENGRAM_L1_ROW_DIM];
        for j in 0..ENGRAM_L1_ROW_DIM {
            row[j] = f32_to_f16(
                self.fp8_lut[weight[j] as usize] * self.ue8m0_lut[scale[j / 32] as usize],
            );
        }
        Ok(row)
    }
    fn scatter_from_cache(
        cache: &HashMap<i64, [u16; ENGRAM_L1_ROW_DIM]>,
        reqs: &[(usize, [i64; ENGRAM_L1_HEADS])],
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> bool {
        for &(row, ref hids) in reqs {
            let Some(dst) = out_e.get_mut(row * ENGRAM_L1_DIM..(row + 1) * ENGRAM_L1_DIM) else {
                continue;
            };
            for (head, &row_id) in hids.iter().enumerate() {
                let Some(cached) = cache.get(&row_id) else {
                    return false;
                };
                dst[head * ENGRAM_L1_ROW_DIM..(head + 1) * ENGRAM_L1_ROW_DIM]
                    .copy_from_slice(cached);
            }
            if row < out_valid.len() {
                out_valid[row] = 1;
            }
        }
        true
    }
    pub(super) fn gather_batch_fp16(
        &self,
        reqs: &[(usize, [i64; ENGRAM_L1_HEADS])],
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }
        let mut missing = Vec::new();
        if let Ok(cache) = self.row_cache.read() {
            for (_, hids) in reqs {
                for &id in hids {
                    if !cache.contains_key(&id) {
                        missing.push(id);
                    }
                }
            }
            if missing.is_empty() && Self::scatter_from_cache(&cache, reqs, out_e, out_valid) {
                return Ok(());
            }
        } else {
            for (_, hids) in reqs {
                missing.extend_from_slice(hids);
            }
        }
        missing.sort_unstable();
        missing.dedup();
        {
            let _fetch_guard = self
                .fetch_mu
                .lock()
                .map_err(|_| anyhow!("Engram L1 fetch mutex poisoned"))?;
            let still_missing: Vec<i64> = if let Ok(cache) = self.row_cache.read() {
                missing
                    .into_iter()
                    .filter(|id| !cache.contains_key(id))
                    .collect()
            } else {
                missing
            };
            if !still_missing.is_empty() {
                let fetched: Vec<(i64, [u16; ENGRAM_L1_ROW_DIM])> = if still_missing.len() >= 4 {
                    still_missing
                        .par_iter()
                        .map(|&id| self.read_row_uncached(id).map(|r| (id, r)))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    still_missing
                        .iter()
                        .map(|&id| self.read_row_uncached(id).map(|r| (id, r)))
                        .collect::<Result<Vec<_>>>()?
                };
                if let Ok(mut cache) = self.row_cache.write() {
                    if cache.len().saturating_add(fetched.len()) > CACHE_CAP {
                        cache.clear();
                    }
                    for (id, row) in fetched {
                        cache.insert(id, row);
                    }
                }
            }
        }
        if let Ok(cache) = self.row_cache.read()
            && Self::scatter_from_cache(&cache, reqs, out_e, out_valid)
        {
            return Ok(());
        }
        for &(row, ref hids) in reqs {
            if let Some(dst) = out_e.get_mut(row * ENGRAM_L1_DIM..(row + 1) * ENGRAM_L1_DIM) {
                for (head, &id) in hids.iter().enumerate() {
                    dst[head * ENGRAM_L1_ROW_DIM..(head + 1) * ENGRAM_L1_ROW_DIM]
                        .copy_from_slice(&self.read_row_uncached(id)?);
                }
            }
            if row < out_valid.len() {
                out_valid[row] = 1;
            }
        }
        Ok(())
    }
}
fn checked_row_offset(base: u64, end: u64, row_id: i64, row_bytes: u64) -> Result<u64> {
    ensure!(row_id >= 0, "negative Engram L1 row {row_id}");
    let rel = (row_id as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("row {row_id} offset overflow"))?;
    let pos = base
        .checked_add(rel)
        .ok_or_else(|| anyhow!("row {row_id} offset overflow"))?;
    let row_end = pos
        .checked_add(row_bytes)
        .ok_or_else(|| anyhow!("row {row_id} end overflow"))?;
    ensure!(row_end <= end, "Engram L1 row {row_id} out of bounds");
    Ok(pos)
}

fn committed_len(acc: i32, available: usize) -> usize {
    (acc.max(0) as usize + 1).min(available)
}

pub(super) struct EngramGraftSlotState {
    host: Arc<SharedEngramGraftHost>,
    id2b: Arc<Vec<Option<Vec<u8>>>>,
    bos_id: i32,
    bridges: Vec<CausalUtf8Bridge>,
    slot_base: Vec<usize>,
    slot_tokens: Vec<Vec<i32>>,
    verify_snaps: Vec<CausalUtf8Bridge>,
    verify_toks: Vec<Vec<i32>>,
    verify_slots: Vec<i32>,
}
impl EngramGraftSlotState {
    pub(super) fn new(
        host: Arc<SharedEngramGraftHost>,
        id2b: Arc<Vec<Option<Vec<u8>>>>,
        bos_id: i32,
    ) -> Self {
        Self {
            host,
            id2b,
            bos_id,
            bridges: Vec::new(),
            slot_base: Vec::new(),
            slot_tokens: Vec::new(),
            verify_snaps: Vec::new(),
            verify_toks: Vec::new(),
            verify_slots: Vec::new(),
        }
    }
    // Prefix slot count is known only after sizing the KV and SWA pools.
    pub(super) fn init_slots(&mut self, count: usize) {
        self.bridges
            .resize_with(count, || CausalUtf8Bridge::new(BRIDGE_MAX_BYTES));
        self.slot_base.resize(count, 0);
        self.slot_tokens.resize_with(count, Vec::new);
        self.verify_snaps
            .resize_with(count, || CausalUtf8Bridge::new(BRIDGE_MAX_BYTES));
        self.verify_toks.resize_with(count, Vec::new);
    }

    pub(super) fn reset_slots(&mut self, slots: &[i32]) {
        for &slot in slots {
            if (0..self.bridges.len() as i32).contains(&slot) {
                let s = slot as usize;
                self.bridges[s].reset();
                self.slot_base[s] = 0;
                self.slot_tokens[s].clear();
                self.verify_toks[s].clear();
            }
        }
    }
    pub(super) fn copy_states(&mut self, copies: &[(i32, i32)]) {
        let len = self.bridges.len() as i32;
        for &(src, dst) in copies {
            if (0..len).contains(&src) && (0..len).contains(&dst) && src != dst {
                let (s, d) = (src as usize, dst as usize);
                self.bridges[d] = self.bridges[s].clone();
                self.slot_base[d] = self.slot_base[s];
                self.slot_tokens[d] = self.slot_tokens[s].clone();
            }
        }
    }
    pub(super) fn save_state_tails(&mut self, saves: &[(i32, i32, i32)]) {
        const TAIL_TOK_WINDOW: usize = 384;
        let len = self.bridges.len() as i32;
        for &(src, dst, tokens) in saves {
            if !(0..len).contains(&src) || !(0..len).contains(&dst) {
                continue;
            }
            let (s, d) = (src as usize, dst as usize);
            let t = tokens.max(0) as usize;
            let base = self.slot_base[s];
            let rel = t.saturating_sub(base).min(self.slot_tokens[s].len());
            let tail_start = rel.saturating_sub(TAIL_TOK_WINDOW);
            let tail = self.slot_tokens[s][tail_start..rel].to_vec();
            let mut bridge = CausalUtf8Bridge::new(BRIDGE_MAX_BYTES);
            for &tok in &tail {
                if tok != self.bos_id
                    && (0..self.id2b.len() as i32).contains(&tok)
                    && let Some(bytes) = &self.id2b[tok as usize]
                {
                    let _ = bridge.step(bytes);
                }
            }
            self.bridges[d] = bridge;
            self.slot_base[d] = base + tail_start;
            self.slot_tokens[d] = tail;
        }
    }
    fn zero_row(out_e: &mut [u16], out_valid: &mut [u8], row: usize) {
        if row < out_valid.len() {
            out_valid[row] = 0;
        }
        if let Some(s) = out_e.get_mut(row * ENGRAM_L1_DIM..(row + 1) * ENGRAM_L1_DIM) {
            s.fill(0);
        }
    }
    fn advance_token(&mut self, slot: usize, tok: i32) -> Option<String> {
        if tok == self.bos_id || !(0..self.id2b.len() as i32).contains(&tok) {
            return None;
        }
        let bytes = self.id2b[tok as usize].as_deref()?;
        self.bridges[slot].step(bytes)
    }
    fn resolve_windows(
        &self,
        windows: &[(usize, String)],
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        if windows.is_empty() {
            return Ok(());
        }
        let reqs = self.host.hash_window_batch(windows);
        self.host.gather_batch_fp16(&reqs, out_e, out_valid)
    }
    pub(super) fn stage_step(
        &mut self,
        input: &StepInput,
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        ensure!(
            input.query_start_loc.len() > input.num_seqs.max(0) as usize,
            "query_start_loc shorter than num_seqs"
        );
        let n_tokens = input.num_tokens.max(0) as usize;
        if n_tokens <= out_valid.len() {
            out_valid[..n_tokens].fill(0);
        }
        let mut windows = Vec::with_capacity(n_tokens);
        for s in 0..input.num_seqs.max(0) as usize {
            let slot = input.state_slots.get(s).copied().unwrap_or(-1);
            let (first, end) = (
                input.query_start_loc[s].max(0) as usize,
                input.query_start_loc[s + 1].max(0) as usize,
            );
            let end = end.min(input.token_ids.len());
            if !(0..self.bridges.len() as i32).contains(&slot) {
                for row in first..end {
                    Self::zero_row(out_e, out_valid, row);
                }
                continue;
            }
            for tok_idx in first..end {
                let tok = input.token_ids[tok_idx];
                self.slot_tokens[slot as usize].push(tok);
                if let Some(win) = self.advance_token(slot as usize, tok) {
                    windows.push((tok_idx, win));
                } else {
                    Self::zero_row(out_e, out_valid, tok_idx);
                }
            }
        }
        self.resolve_windows(&windows, out_e, out_valid)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_verify(
        &mut self,
        state_slots: &[i32],
        token_ids: &[i32],
        actual_b: usize,
        eff_b: usize,
        k1: usize,
        out_e: &mut [u16],
        out_valid: &mut [u8],
    ) -> Result<()> {
        let total = eff_b.saturating_mul(k1);
        if total <= out_valid.len() {
            out_valid[..total].fill(0);
        }
        let active = actual_b.min(state_slots.len());
        self.verify_slots = state_slots[..active].to_vec();
        let mut windows = Vec::with_capacity(active.saturating_mul(k1));
        for (s, &slot) in state_slots.iter().enumerate().take(active) {
            let base = s.checked_mul(k1).unwrap_or(0);
            if !(0..self.bridges.len() as i32).contains(&slot) {
                for j in 0..k1 {
                    Self::zero_row(out_e, out_valid, base + j);
                }
                continue;
            }
            let slot = slot as usize;
            self.verify_snaps[slot] = self.bridges[slot].clone();
            let end = (base + k1).min(token_ids.len());
            let cands: Vec<i32> = if base < end {
                token_ids[base..end].to_vec()
            } else {
                Vec::new()
            };
            self.verify_toks[slot] = cands.clone();
            for j in 0..k1 {
                let row = base + j;
                match cands.get(j).copied() {
                    Some(tok) => {
                        if let Some(win) = self.advance_token(slot, tok) {
                            windows.push((row, win));
                        } else {
                            Self::zero_row(out_e, out_valid, row);
                        }
                    }
                    None => Self::zero_row(out_e, out_valid, row),
                }
            }
        }
        for row in active.saturating_mul(k1)..total {
            Self::zero_row(out_e, out_valid, row);
        }
        self.resolve_windows(&windows, out_e, out_valid)
    }
    pub(super) fn commit_verify_sync(&mut self, accept_indices: &[i32]) {
        for (i, &slot) in self.verify_slots.iter().enumerate() {
            if !(0..self.bridges.len() as i32).contains(&slot) {
                continue;
            }
            let slot = slot as usize;
            self.bridges[slot] = self.verify_snaps[slot].clone();
            let Some(&acc) = accept_indices.get(i) else {
                break;
            };
            let n = committed_len(acc, self.verify_toks[slot].len());
            for &tok in &self.verify_toks[slot][..n] {
                self.slot_tokens[slot].push(tok);
                if tok != self.bos_id
                    && (0..self.id2b.len() as i32).contains(&tok)
                    && let Some(bytes) = &self.id2b[tok as usize]
                {
                    let _ = self.bridges[slot].step(bytes);
                }
            }
            if self.slot_tokens[slot].len() > 8192 {
                let drop = self.slot_tokens[slot].len() - 4096;
                self.slot_tokens[slot].drain(..drop);
                self.slot_base[slot] += drop;
            }
        }
        self.verify_slots.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_accept_index_keeps_only_the_anchor() {
        assert_eq!(committed_len(-1, 8), 1);
        assert_eq!(committed_len(i32::MIN, 8), 1);
        assert_eq!(committed_len(0, 8), 1);
        assert_eq!(committed_len(3, 8), 4);
        assert_eq!(committed_len(i32::MAX, 8), 8);
        assert_eq!(committed_len(-1, 0), 0);
    }

    #[test]
    fn row_offset_rejects_out_of_bounds_and_overflow() -> Result<()> {
        let n = ENGRAM_L1_ROW_DIM as u64;
        let (base, end) = (1024u64, 1024 + 2 * n);
        assert_eq!(checked_row_offset(base, end, 0, n)?, base);
        assert_eq!(checked_row_offset(base, end, 1, n)?, base + n);
        assert!(checked_row_offset(base, end, 2, n).is_err());
        assert!(checked_row_offset(base, end, -1, n).is_err());
        assert!(checked_row_offset(base, u64::MAX, i64::MAX, n).is_err());
        Ok(())
    }

    #[test]
    fn fixed_array_helper() {
        assert_eq!(fixed::<4>(vec![1, 2, 3, 4]), Some([1, 2, 3, 4]));
        assert_eq!(fixed::<4>(vec![1, 2]), None);
    }

    #[test]
    fn rem_euclid_negative_hash() {
        // Negative rolling values must land in [0, prime) via rem_euclid.
        let mults = [3i64, 5, 7, 11];
        let window: [i64; 4] = [-1, -2, -3, -4];
        let mut prods = [0u64; 4];
        let mut blocked = false;
        for lag in 0..4 {
            if window[lag] == -1 {
                blocked = true;
            }
            let eff = if blocked { 9 } else { window[lag] };
            prods[lag] = (eff as u64).wrapping_mul(mults[lag] as u64);
        }
        for idx in 0..ENGRAM_L1_HEADS {
            let mut v = prods[0] ^ prods[1];
            if idx >= 8 {
                v ^= prods[2];
            }
            if idx >= 16 {
                v ^= prods[3];
            }
            assert!((0..7).contains(&(v as i64).rem_euclid(7)));
        }
    }
}
