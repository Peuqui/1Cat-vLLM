// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — GPU tests of shared tensor files (device 0; pick the card with
// CUDA_VISIBLE_DEVICES):
//
// * two_packs_read_one_shared_file_in_place: two packs list the same file; neither holds the bytes
//   in its arena, both gather them through the page-locked mapping, and a load that would keep the
//   tensor in VRAM is refused.
// * a_shared_file_is_mapped_read_only: the mapping is `r--s` in the process's address space.
// * a_shared_file_of_the_wrong_size_or_hash_is_refused: a truncated file and a file whose bytes no
//   longer match the recorded hash fail the load instead of being read.
// * a_stage_and_its_draft_pack_keep_their_own_host_buffers: one registry serves two packs that hold
//   a host-resident tensor of the same name; each gets its own buffer.
// * a_shared_file_costs_no_vram_and_no_private_host_copy: with a 256 MiB table, the VRAM a stage
//   and a draft pack take that list the same shared file, against a VRAM load, and the mappings
//   in `/proc/self/smaps`: page-cache pages shared by both, none dirty and private to the process;
//   printed next to the mapping of a host-resident copy.
// * a_second_process_maps_the_same_pages: while this process holds a stage pack's mapping, a child
//   process (a_second_process_maps_the_same_pages_child) loads a draft pack that lists the same
//   file: no VRAM, no private page, every page shared with this process.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use onecat_ops::{DevicePtr, Session, device_free_vram};

use crate::host_resident::gpu_tests::{EMBED_TOKENS, HIDDEN, VOCAB, gather_rows, pseudo_bytes};
use crate::host_shared::SharedHostTensors;
use crate::loader::{LoadOptions, WeightArena};
use crate::onecw_writer::OnecwWriter;
use crate::shared_tensor::{write_shared_only_stage_info, write_shared_tensor};

use super::tests::TempRoot;

const MIB: u64 = 1024 * 1024;

/// Writes `rank0.1cw` into `dir` with the given `(name, bytes, replicated)` tensors.
fn write_rank0(dir: &Path, tensors: &[(&str, &[u8], bool)]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut w = OnecwWriter::create(
        WeightArena::rank_file_path(dir, 0),
        0,
        1,
        1,
        1,
        "test",
        false,
        false,
    )?;
    for (name, data, replicated) in tensors {
        w.add_tensor(
            *name,
            Some(data),
            "fp16",
            "row_major",
            vec![1, (data.len() / 2) as i64],
            data.len() as u64,
            *replicated,
            1.0,
            false,
        )?;
    }
    w.finish()?;
    Ok(())
}

/// Writes `rank0.1cw` into `dir` with the embedding `table` and a 4096 B tensor that stays in the
/// VRAM arena, which cannot be empty.
fn write_rank0_with_table(dir: &Path, table: &[u8]) -> Result<()> {
    let post = pseudo_bytes(4096, 13);
    write_rank0(
        dir,
        &[(EMBED_TOKENS, table, true), ("post.weight", &post, false)],
    )
}

/// A pack in `root/<name>` of `post.weight` (4096 B) that takes the embedding from the shared
/// file of `table`.
fn pack_taking_the_shared_file(
    root: &Path,
    name: &str,
    table: &[u8],
    rows: usize,
    checksum: bool,
) -> Result<PathBuf> {
    let dir = root.join(name);
    write_rank0(&dir, &[("post.weight", &pseudo_bytes(4096, 13), false)])?;
    let shape = vec![rows as i64, (table.len() / rows / 2) as i64];
    let shared = write_shared_tensor(&dir, EMBED_TOKENS, "fp16", shape, table, checksum)?;
    write_shared_only_stage_info(&dir, &[shared])?;
    Ok(dir)
}

fn host_embedding() -> LoadOptions {
    LoadOptions {
        host_resident: vec![EMBED_TOKENS.to_string()],
        ..LoadOptions::default()
    }
}

fn load(sess: &Session, dir: &Path, opts: &LoadOptions) -> Result<WeightArena> {
    WeightArena::load_rank(sess, None, dir, 0, 1, opts)
}

fn load_error(sess: &Session, dir: &Path, opts: &LoadOptions) -> String {
    load(sess, dir, opts)
        .err()
        .map(|e| format!("{e:#}"))
        .unwrap_or_default()
}

fn session() -> Result<Session> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    Ok(sess)
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn two_packs_read_one_shared_file_in_place() -> Result<()> {
    let sess = session()?;
    let root = TempRoot::new("two_packs");
    let table = pseudo_bytes(VOCAB * HIDDEN * 2, 17);
    let stage = pack_taking_the_shared_file(&root.0, "stage0", &table, VOCAB, false)?;
    let draft = pack_taking_the_shared_file(&root.0, "draft", &table, VOCAB, false)?;
    let shared_files = fs::read_dir(&root.0)?
        .filter(|e| e.as_ref().is_ok_and(|e| e.path().is_file()))
        .count();
    assert_eq!(shared_files, 1, "two packs, one shared file");

    let first = load(&sess, &stage, &host_embedding())?;
    let second = load(&sess, &draft, &host_embedding())?;
    for arena in [&first, &second] {
        // The arena holds `post.weight` (4096 B) alone.
        assert_eq!(arena.manifest.arena_bytes, 4096);
        let (meta, ptr) = arena.get(EMBED_TOKENS)?;
        assert_eq!(
            (meta.nbytes, meta.shape.clone()),
            (table.len() as u64, vec![VOCAB as i64, HIDDEN as i64])
        );
        assert_eq!(gather_rows(&sess, DevicePtr::from_raw(ptr), VOCAB)?, table);
    }

    // A load that would keep the embedding in VRAM is refused, naming the shared file.
    let err = load_error(&sess, &stage, &LoadOptions::default());
    assert!(
        err.contains("reads that tensor from VRAM") && err.contains("shared-"),
        "{err}"
    );
    Ok(())
}

/// The mapping of this process that holds an address, from `/proc/self/smaps`.
struct Mapping {
    perms: String,
    path: String,
    /// The `kB` fields (`Rss`, `Private_Dirty`, `Shared_Clean`, ...) in bytes.
    bytes: HashMap<String, u64>,
}

impl Mapping {
    fn at(addr: usize) -> Result<Self> {
        let smaps = fs::read_to_string("/proc/self/smaps")?;
        let mut found: Option<Self> = None;
        for line in smaps.lines() {
            let mut fields = line.split_whitespace();
            let first = fields.next().unwrap_or_default();
            if let Some((start, end)) = first.split_once('-')
                && let (Ok(start), Ok(end)) = (
                    usize::from_str_radix(start, 16),
                    usize::from_str_radix(end, 16),
                )
            {
                if found.is_some() {
                    break;
                }
                if (start..end).contains(&addr) {
                    let perms = fields.next().unwrap_or_default().to_string();
                    let path = fields.nth(3).unwrap_or_default().to_string();
                    found = Some(Self {
                        perms,
                        path,
                        bytes: HashMap::new(),
                    });
                }
            } else if let Some(mapping) = found.as_mut()
                && let Some(key) = first.strip_suffix(':')
                && let (Some(kib), Some("kB")) = (fields.next(), fields.next())
            {
                mapping
                    .bytes
                    .insert(key.to_string(), kib.parse::<u64>()? * 1024);
            }
        }
        found.with_context(|| format!("no mapping holds {addr:#x}"))
    }

    fn get(&self, key: &str) -> u64 {
        self.bytes.get(key).copied().unwrap_or_default()
    }

    fn describe(&self) -> String {
        let keys = ["Rss", "Private_Dirty", "Private_Clean", "Shared_Clean"];
        let sizes: Vec<_> = keys
            .iter()
            .map(|k| format!("{k} {} B", self.get(k)))
            .collect();
        format!("{} '{}', {}", self.perms, self.path, sizes.join(", "))
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn a_shared_file_is_mapped_read_only() -> Result<()> {
    let sess = session()?;
    let root = TempRoot::new("read_only");
    // Not a whole number of pages: the last page is mapped and registered in part.
    let table = pseudo_bytes(VOCAB * HIDDEN * 2 + 1000, 23);
    let path = root.0.join("table.bin");
    fs::write(&path, &table)?;
    let map = sess.map_file_host_readonly(&path, table.len())?;
    assert_eq!(map.as_slice(), &table[..]);
    let mapping = Mapping::at(map.as_slice().as_ptr() as usize)?;
    assert_eq!(mapping.perms, "r--s", "the mapping is read-only and shared");
    assert!(
        sess.map_file_host_readonly(&path, table.len() + 1).is_err(),
        "a file of another size than recorded"
    );
    Ok(())
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn a_shared_file_of_the_wrong_size_or_hash_is_refused() -> Result<()> {
    let sess = session()?;
    let root = TempRoot::new("refused");
    let table = pseudo_bytes(VOCAB * HIDDEN * 2, 29);
    let pack = pack_taking_the_shared_file(&root.0, "stage0", &table, VOCAB, true)?;
    let file = crate::shared_tensor::read_shared_tensors(&pack)?[0].path_in(&pack);
    drop(load(&sess, &pack, &host_embedding())?);

    // Same size, one byte changed: the recorded hash catches it.
    let mut changed = table.clone();
    changed[12345] ^= 0xff;
    fs::write(&file, &changed)?;
    let err = load_error(&sess, &pack, &host_embedding());
    assert!(err.contains("checksum"), "{err}");

    fs::OpenOptions::new()
        .write(true)
        .open(&file)?
        .set_len(table.len() as u64 - 4096)?;
    let err = load_error(&sess, &pack, &host_embedding());
    assert!(err.contains("expected"), "{err}");
    Ok(())
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn a_stage_and_its_draft_pack_keep_their_own_host_buffers() -> Result<()> {
    let sess = session()?;
    let root = TempRoot::new("two_registries");
    let stage_table = pseudo_bytes(VOCAB * HIDDEN * 2, 31);
    let draft_table = pseudo_bytes(VOCAB * HIDDEN * 2, 37);
    let (stage, draft) = (root.0.join("stage"), root.0.join("draft"));
    write_rank0_with_table(&stage, &stage_table)?;
    write_rank0_with_table(&draft, &draft_table)?;
    let opts = LoadOptions {
        host_shared: Arc::new(SharedHostTensors::default()),
        ..host_embedding()
    };
    let stage_arena = load(&sess, &stage, &opts)?;
    let draft_arena = load(&sess, &draft, &opts)?;
    for (arena, table) in [(&stage_arena, &stage_table), (&draft_arena, &draft_table)] {
        let ptr = arena.get(EMBED_TOKENS)?.1;
        assert_eq!(&gather_rows(&sess, DevicePtr::from_raw(ptr), VOCAB)?, table);
    }
    // Ranks loading the same pack still share one buffer.
    let again = load(&sess, &stage, &opts)?;
    assert_eq!(again.get(EMBED_TOKENS)?.1, stage_arena.get(EMBED_TOKENS)?.1);
    Ok(())
}

/// The address the embedding of `arena` is read at: under UVA a host address.
fn host_address(arena: &WeightArena) -> Result<usize> {
    Ok(arena.get(EMBED_TOKENS)?.1 as usize)
}

/// The VRAM the arenas `load` returns take while they live (free bytes of the card before and
/// after), and the arenas.
fn vram_taken<T>(sess: &Session, load: impl FnOnce() -> Result<T>) -> Result<(u64, T)> {
    let free = || -> Result<u64> {
        device_free_vram(sess.device_id()).context("the free VRAM of the card")
    };
    let before = free()?;
    let arenas = load()?;
    Ok((before.saturating_sub(free()?), arenas))
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn a_shared_file_costs_no_vram_and_no_private_host_copy() -> Result<()> {
    let sess = session()?;
    let root = TempRoot::new("cost");
    let rows = 2048;
    let table = pseudo_bytes((256 * MIB) as usize, 41);
    let table_bytes = table.len() as u64;
    let in_pack = root.0.join("in_pack");
    write_rank0_with_table(&in_pack, &table)?;
    let stage = pack_taking_the_shared_file(&root.0, "stage0", &table, rows, false)?;
    let draft = pack_taking_the_shared_file(&root.0, "draft", &table, rows, false)?;

    let (in_vram, arena) = vram_taken(&sess, || load(&sess, &in_pack, &LoadOptions::default()))?;
    drop(arena);
    let copy = load(&sess, &in_pack, &host_embedding())?;
    let copy_mapping = Mapping::at(host_address(&copy)?)?;
    drop(copy);
    // The stage and the draft pack of one run: both list the one file.
    let (mapped_vram, arenas) = vram_taken(&sess, || {
        Ok((
            load(&sess, &stage, &host_embedding())?,
            load(&sess, &draft, &host_embedding())?,
        ))
    })?;
    let mappings = [
        Mapping::at(host_address(&arenas.0)?)?,
        Mapping::at(host_address(&arenas.1)?)?,
    ];
    eprintln!("table: {table_bytes} B");
    eprintln!("table in the VRAM arena: {in_vram} B of VRAM");
    eprintln!("host-resident copy: {}", copy_mapping.describe());
    eprintln!("stage and draft pack with the shared file: {mapped_vram} B of VRAM");
    for (what, mapping) in [("stage", &mappings[0]), ("draft", &mappings[1])] {
        eprintln!("  {what} mapping: {}", mapping.describe());
    }

    assert!(in_vram >= table_bytes, "a VRAM load takes the table");
    // Each of the two arenas holds its 4096 B tensor only, not the table.
    assert!(
        mapped_vram < table_bytes / 16,
        "the shared file takes no VRAM"
    );
    for mapping in &mappings {
        assert!(mapping.path.contains("shared-"), "{}", mapping.describe());
        assert!(
            mapping.get("Rss") >= table_bytes,
            "pinned: every page resident"
        );
        // The pages are the file's page-cache pages, held by both mappings: none is a copy of this
        // process, which every other process that maps the file shares the same way.
        assert_eq!(mapping.get("Private_Dirty"), 0, "{}", mapping.describe());
        assert!(
            mapping.get("Shared_Clean") >= table_bytes,
            "{}",
            mapping.describe()
        );
    }
    Ok(())
}

/// Set for the child process of [`a_second_process_maps_the_same_pages`]: the directory of the
/// packs it loads.
const SECOND_PROCESS_DIR: &str = "ONECAT_SHARED_TENSOR_SECOND_PROCESS_DIR";
const SECOND_PROCESS_ROWS: usize = 2048;
const SECOND_PROCESS_TABLE: u64 = 256 * MIB;

/// The second process: loads the draft pack while the first holds the stage pack, and checks
/// that its mapping of the shared file is the first process's pages, not a copy.
#[test]
#[ignore = "a child process of a_second_process_maps_the_same_pages"]
fn a_second_process_maps_the_same_pages_child() -> Result<()> {
    let Some(root) = std::env::var_os(SECOND_PROCESS_DIR) else {
        return Ok(());
    };
    let sess = session()?;
    let draft = PathBuf::from(root).join("draft");
    let (vram, arena) = vram_taken(&sess, || load(&sess, &draft, &host_embedding()))?;
    let mapping = Mapping::at(host_address(&arena)?)?;
    eprintln!("second process, draft pack: {vram} B of VRAM");
    eprintln!("  draft mapping: {}", mapping.describe());
    assert!(mapping.path.contains("shared-"), "{}", mapping.describe());
    assert!(
        vram < SECOND_PROCESS_TABLE / 16,
        "the shared file takes no VRAM"
    );
    assert_eq!(mapping.get("Private_Dirty"), 0, "{}", mapping.describe());
    // Shared_Clean counts the pages another mapping holds as well: here the first process's.
    assert!(
        mapping.get("Shared_Clean") >= SECOND_PROCESS_TABLE,
        "{}",
        mapping.describe()
    );
    Ok(())
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn a_second_process_maps_the_same_pages() -> Result<()> {
    let sess = session()?;
    let root = TempRoot::new("two_processes");
    let table = pseudo_bytes(SECOND_PROCESS_TABLE as usize, 43);
    let stage = pack_taking_the_shared_file(&root.0, "stage0", &table, SECOND_PROCESS_ROWS, false)?;
    pack_taking_the_shared_file(&root.0, "draft", &table, SECOND_PROCESS_ROWS, false)?;
    let arena = load(&sess, &stage, &host_embedding())?;
    let mapping = Mapping::at(host_address(&arena)?)?;
    eprintln!("first process, stage pack: {}", mapping.describe());
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "shared_tensor::gpu_tests::a_second_process_maps_the_same_pages_child",
            "--ignored",
            "--nocapture",
        ])
        .env(SECOND_PROCESS_DIR, &root.0)
        .status()?;
    assert!(status.success(), "the second process: {status}");
    assert_eq!(Mapping::at(host_address(&arena)?)?.get("Private_Dirty"), 0);
    Ok(())
}
