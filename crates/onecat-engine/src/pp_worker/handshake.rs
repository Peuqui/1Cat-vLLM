// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The startup handshake between stage 0 (the master) and the other stages of a
// pipeline. Every stage is its own process that plans the whole pipeline from its own command line
// and loads its own pack, so the master checks every stage's hello and agrees with all stages on
// the plan values before it hands out a single NCCL id: once the links are being built, a refusal
// would leave the other side of a link waiting.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::ONECAT_NCCL_ID_BYTES;
use onecat_plan::{AgreedPlanValues, EngineConfig, SM70ExecutionPlan, StageLayout};
use tracing::{info, warn};

use super::ib_gate::{MAX_GATE_ADDR_BYTES, decode_gate_addr};
use super::wire::{
    MAX_REJECT_BYTES, TAG_AGREED_VALUES, TAG_NCCL_INIT, TAG_OLD_HELLO, TAG_REJECT, TAG_STAGE_HELLO,
    TAG_STAGE_PLANNED, WireReader, WireWriter, read_frame_up_to, write_frame,
};

/// The bytes of a list of plan values on the wire: their count, then each value.
const VALUES_BYTES: usize = 4 + 8 * AgreedPlanValues::COUNT;

/// What a stage tells the master about itself: its stage, the stage widths it plans with, the
/// layers its pack holds, the values of its plan the stages agree on and the port it listens on for
/// the IB send gate of the stage before it (0: none). The master describes its own stage 0 the same
/// way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StageHello {
    pub(super) stage: usize,
    pub(super) layout: StageLayout,
    pub(super) layers: Range<usize>,
    pub(super) values: AgreedPlanValues,
    pub(super) gate_port: u16,
}

impl StageHello {
    /// This process's stage as its command line, its plan and its pack describe it.
    pub(super) fn of(
        config: &EngineConfig,
        plan: &SM70ExecutionPlan,
        gate_port: u16,
    ) -> Result<Self> {
        Ok(Self {
            stage: config.pp_stage(),
            layout: config.stage_layout.clone(),
            layers: onecat_weights::pack_layer_range(&config.pack_dir)?,
            values: AgreedPlanValues::of(plan),
            gate_port,
        })
    }

    /// The largest hello of a pipeline of a model with `num_layers` layers: no pipeline has more
    /// stages than layers.
    pub(super) fn max_bytes(num_layers: usize) -> usize {
        4 + 4 + 4 * num_layers + 8 + VALUES_BYTES + 4
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        let widths = self.layout.widths();
        let mut w = WireWriter::with_capacity(8 + 4 * widths.len() + 8 + VALUES_BYTES + 4);
        w.u32(self.stage as u32);
        w.u32(widths.len() as u32);
        for &width in widths {
            w.u32(width as u32);
        }
        w.u32(self.layers.start as u32);
        w.u32(self.layers.end as u32);
        put_values(&mut w, &self.values);
        w.u32(u32::from(self.gate_port));
        w.buf
    }

    pub(super) fn decode(payload: &[u8]) -> Result<Self> {
        let mut r = WireReader::new(payload);
        let stage = r.u32()? as usize;
        let num_stages = r.u32()? as usize;
        let widths = (0..num_stages)
            .map(|_| Ok(r.u32()? as usize))
            .collect::<Result<Vec<_>>>()?;
        let layers = r.u32()? as usize..r.u32()? as usize;
        let values = take_values(&mut r).with_context(|| format!("hello of stage {stage}"))?;
        let gate_port = u16::try_from(r.u32()?)
            .with_context(|| format!("invalid PP IB gate port from stage {stage}"))?;
        ensure!(
            r.remaining() == 0,
            "hello of stage {stage} has {} trailing bytes",
            r.remaining()
        );
        ensure!(
            !layers.is_empty(),
            "hello of stage {stage} holds no layers ({}..{})",
            layers.start,
            layers.end
        );
        let layout = StageLayout::new(widths)
            .with_context(|| format!("hello of stage {stage} carries an invalid stage layout"))?;
        Ok(Self {
            stage,
            layout,
            layers,
            values,
            gate_port,
        })
    }

    /// Checks the hello of a downstream stage against the master's own: a downstream stage of the
    /// master's layout that plans with the very same widths and fixed plan values.
    pub(super) fn check_against(&self, master: &StageHello) -> Result<()> {
        let layout = &master.layout;
        let stages = layout.num_stages();
        if self.stage == 0 || self.stage >= stages {
            bail!(
                "PP stage {} is no downstream stage of the {stages}-stage layout {layout}",
                self.stage
            );
        }
        if self.layout.widths() != layout.widths() {
            bail!(
                "PP stage {} plans with the stage widths {} but stage 0 plans with {layout} ({})",
                self.stage,
                self.layout,
                first_difference(layout, &self.layout)
            );
        }
        let differences = self.values.fixed_differences(&master.values);
        if !differences.is_empty() {
            bail!(
                "PP stage {} plans with other values than stage 0: {}; give every stage the same \
                 flags",
                self.stage,
                differences.join(", ")
            );
        }
        Ok(())
    }
}

fn put_values(w: &mut WireWriter, values: &AgreedPlanValues) {
    w.u32(values.values().len() as u32);
    for &value in values.values() {
        w.u64(value);
    }
}

fn take_values(r: &mut WireReader) -> Result<AgreedPlanValues> {
    let count = r.u32()? as usize;
    let values = (0..count).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
    AgreedPlanValues::from_wire(values)
}

pub(super) fn encode_values(values: &AgreedPlanValues) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(VALUES_BYTES);
    put_values(&mut w, values);
    w.buf
}

pub(super) fn decode_values(payload: &[u8]) -> Result<AgreedPlanValues> {
    let mut r = WireReader::new(payload);
    let values = take_values(&mut r)?;
    ensure!(
        r.remaining() == 0,
        "the agreed plan values have {} trailing bytes",
        r.remaining()
    );
    Ok(values)
}

/// Names the first stage whose width differs between two layouts, or the stage counts when they do.
fn first_difference(ours: &StageLayout, theirs: &StageLayout) -> String {
    if ours.num_stages() != theirs.num_stages() {
        return format!(
            "{} stages against {}",
            ours.num_stages(),
            theirs.num_stages()
        );
    }
    let stage = ours
        .widths()
        .iter()
        .zip(theirs.widths())
        .position(|(a, b)| a != b)
        .unwrap_or(0);
    let (ours, theirs) = (ours.widths()[stage], theirs.widths()[stage]);
    format!("pipeline stage {stage} has width {ours} against {theirs}")
}

/// Fails unless the packs of the stages, in stage order, hold every one of the model's
/// `num_layers` layers exactly once.
pub(super) fn check_layer_cover(stages: &[Range<usize>], num_layers: usize) -> Result<()> {
    let mut next = 0;
    for (stage, layers) in stages.iter().enumerate() {
        if layers.start > next {
            bail!(
                "layers {next}..{} are in no stage's pack: PP stage {stage} holds {}..{}",
                layers.start,
                layers.start,
                layers.end
            );
        }
        if layers.start < next {
            bail!(
                "PP stage {stage} holds layers {}..{}, but the stages before it hold up to layer {next}",
                layers.start,
                layers.end
            );
        }
        next = layers.end;
    }
    ensure!(
        next == num_layers,
        "the stage packs hold layers 0..{next}, the model has {num_layers}"
    );
    Ok(())
}

/// The downstream stages the master admitted.
#[derive(Debug)]
pub(super) struct Admitted {
    /// The socket and plan values of each stage, in stage order (stage 1 first).
    pub(super) peers: Vec<(TcpStream, AgreedPlanValues)>,
    /// Where each stage listens for the IB send gate of the stage before it, by stage.
    pub(super) gate_addrs: Vec<Option<SocketAddr>>,
}

/// Master side: accepts one connection per downstream stage, checks every hello against the
/// master's own (`master`) and the layers of all packs against the model's `num_layers`. On a
/// failure every connected stage, the offender included, is told why before the error is returned
/// and before any NCCL id is sent, so none of them waits on a master that is gone.
pub(super) fn accept_peers(
    listener: &TcpListener,
    master: &StageHello,
    num_layers: usize,
) -> Result<Admitted> {
    let downstream = master.layout.num_stages() - 1;
    let mut peers: Vec<Option<(TcpStream, StageHello)>> = (0..=downstream).map(|_| None).collect();
    let mut gate_addrs: Vec<Option<SocketAddr>> = vec![None; downstream + 1];
    let mut connected = 0usize;
    while connected < downstream {
        let (mut sock, addr) = listener.accept()?;
        let _ = sock.set_nodelay(true);
        let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
        let admitted = read_hello(&mut sock, master, num_layers, &peers)
            .with_context(|| format!("invalid PP peer hello from {addr}"));
        let hello = match admitted {
            Ok(hello) => hello,
            Err(err) => {
                let admitted_before = peers.iter_mut().flatten().map(|(sock, _)| sock);
                reject_all(admitted_before.chain([&mut sock]), &err);
                return Err(err);
            }
        };
        info!(
            peer_stage = hello.stage,
            %addr,
            layers = ?hello.layers,
            gate_port = hello.gate_port,
            "PP stage connected"
        );
        let stage = hello.stage;
        gate_addrs[stage] =
            (hello.gate_port != 0).then(|| SocketAddr::new(addr.ip(), hello.gate_port));
        peers[stage] = Some((sock, hello));
        connected += 1;
    }
    let layers: Vec<Range<usize>> = std::iter::once(master.layers.clone())
        .chain(
            peers
                .iter()
                .flatten()
                .map(|(_, hello)| hello.layers.clone()),
        )
        .collect();
    if let Err(err) = check_layer_cover(&layers, num_layers) {
        reject_all(peers.iter_mut().flatten().map(|(sock, _)| sock), &err);
        return Err(err);
    }
    let peers = peers
        .into_iter()
        .flatten()
        .map(|(sock, hello)| (sock, hello.values))
        .collect();
    Ok(Admitted { peers, gate_addrs })
}

fn read_hello(
    sock: &mut TcpStream,
    master: &StageHello,
    num_layers: usize,
    peers: &[Option<(TcpStream, StageHello)>],
) -> Result<StageHello> {
    let (tag, payload) = read_frame_up_to(sock, StageHello::max_bytes(num_layers))
        .context("no hello could be read from the stage; its log says why")?;
    if tag == TAG_OLD_HELLO {
        bail!("the stage sent the hello of an older build; every stage has to run the same build");
    }
    if tag != TAG_STAGE_HELLO {
        bail!("unexpected handshake tag {tag}");
    }
    let hello = StageHello::decode(&payload)?;
    hello.check_against(master)?;
    if peers[hello.stage].is_some() {
        bail!("duplicate connection for PP stage {}", hello.stage);
    }
    Ok(hello)
}

/// Master side, after `accept_peers`: agrees with the stages on the smallest of each sized plan
/// value (`master` holds stage 0's), plans stage 0 with them through `replan_stage_0`, sends them,
/// and waits until every stage plans with them too. Returns the sockets, ready for the NCCL ids; on
/// a failure every stage is told why first.
pub(super) fn agree_on_plan(
    peers: Vec<(TcpStream, AgreedPlanValues)>,
    master: &AgreedPlanValues,
    replan_stage_0: impl FnOnce(&AgreedPlanValues) -> Result<AgreedPlanValues>,
) -> Result<Vec<TcpStream>> {
    let (mut socks, stages): (Vec<TcpStream>, Vec<AgreedPlanValues>) = peers.into_iter().unzip();
    let agreed = AgreedPlanValues::agree(master, &stages);
    let planned: Vec<(usize, &AgreedPlanValues)> =
        std::iter::once(master).chain(&stages).enumerate().collect();
    let lowered = agreed.lowered_for(&planned);
    if !lowered.is_empty() {
        warn!(
            "the PP stages planned with different values; every stage plans with the smallest: \
             {}. Left automatic, a stage's values follow the drafter it finds beside its own pack \
             and, with one stage per node, the cards of its node; set the flags on every stage to \
             choose them",
            lowered.join("; ")
        );
    }
    let agreement = send_and_confirm(&mut socks, master, &agreed, replan_stage_0);
    if let Err(err) = &agreement {
        reject_all(socks.iter_mut(), err);
    }
    agreement.map(|()| socks)
}

fn send_and_confirm(
    socks: &mut [TcpStream],
    master: &AgreedPlanValues,
    agreed: &AgreedPlanValues,
    replan_stage_0: impl FnOnce(&AgreedPlanValues) -> Result<AgreedPlanValues>,
) -> Result<()> {
    plan_with_agreed(0, master, agreed, replan_stage_0)?;
    let payload = encode_values(agreed);
    for (index, sock) in socks.iter_mut().enumerate() {
        write_frame(sock, TAG_AGREED_VALUES, &payload)
            .with_context(|| format!("sending the agreed plan values to PP stage {}", index + 1))?;
    }
    // Every answer is read before a failure is acted on: a refusal sent onto a socket with an
    // unread answer may reach the stage as a reset instead of the reason.
    let answers: Vec<Result<()>> = socks
        .iter_mut()
        .enumerate()
        .map(|(index, sock)| read_planned(sock, index + 1))
        .collect();
    answers.into_iter().collect()
}

fn read_planned(sock: &mut TcpStream, stage: usize) -> Result<()> {
    let (tag, _) = read_frame_up_to(sock, 0).with_context(|| {
        format!(
            "PP stage {stage} closed the handshake while it planned with the agreed values; its \
             log says why"
        )
    })?;
    ensure!(
        tag == TAG_STAGE_PLANNED,
        "PP stage {stage} answered the agreed plan values with tag {tag}"
    );
    Ok(())
}

/// Plans this process's `stage` with the `agreed` values: nothing to do when its plan (`own`)
/// comes to them already, otherwise `replan` plans again with them and must come to them.
pub(super) fn plan_with_agreed(
    stage: usize,
    own: &AgreedPlanValues,
    agreed: &AgreedPlanValues,
    replan: impl FnOnce(&AgreedPlanValues) -> Result<AgreedPlanValues>,
) -> Result<()> {
    let lowered = agreed.lowered_for(&[(stage, own)]);
    if lowered.is_empty() {
        return Ok(());
    }
    info!(
        stage,
        lowered = %lowered.join("; "),
        "PP stage plans again with the values all stages agreed on"
    );
    let differences = replan(agreed)
        .with_context(|| format!("PP stage {stage} cannot plan with the agreed values"))?
        .differences_from_agreed(agreed);
    ensure!(
        differences.is_empty(),
        "PP stage {stage} planned again with the agreed values and came to other ones: {}",
        differences.join(", ")
    );
    Ok(())
}

/// Tells every socket why the master refuses, cut to the length a stage reads.
pub(super) fn reject_all<'a>(
    socks: impl Iterator<Item = &'a mut TcpStream>,
    reason: &anyhow::Error,
) {
    let message = format!("{reason:#}");
    let message = &message[..message.floor_char_boundary(MAX_REJECT_BYTES)];
    for sock in socks {
        let _ = write_frame(sock, TAG_REJECT, message.as_bytes());
    }
}

/// What the master hands a stage that joined.
pub(super) type LinkInit = (Vec<[u8; ONECAT_NCCL_ID_BYTES]>, Option<SocketAddr>);

/// Worker side, the whole handshake: says `hello`, plans with the values all stages agree on
/// (`replan` plans again with them when they are smaller than this stage's), and returns the NCCL
/// ids of the `num_links` links between the stages and where the next stage listens for this one's
/// IB send gate. A refusal of the master surfaces as the error it carries.
pub(super) fn join_pipeline(
    master: &mut TcpStream,
    hello: &StageHello,
    num_links: usize,
    replan: impl FnOnce(&AgreedPlanValues) -> Result<AgreedPlanValues>,
) -> Result<LinkInit> {
    write_frame(master, TAG_STAGE_HELLO, &hello.encode())?;
    let (tag, payload) = read_answer(master, VALUES_BYTES, "this stage's hello")?;
    if tag != TAG_AGREED_VALUES {
        bail!("the PP master answered the hello with tag {tag}");
    }
    let agreed = decode_values(&payload)?;
    plan_with_agreed(hello.stage, &hello.values, &agreed, replan)?;
    write_frame(master, TAG_STAGE_PLANNED, &[])?;
    read_link_ids(master, num_links)
}

/// Reads the master's next answer during the handshake, which may be a refusal: that surfaces as
/// the error it carries.
fn read_answer(master: &mut TcpStream, max_bytes: usize, to: &str) -> Result<(u8, Vec<u8>)> {
    let (tag, payload) =
        read_frame_up_to(master, max_bytes.max(MAX_REJECT_BYTES)).with_context(|| {
            format!(
                "the PP master closed the handshake without an answer to {to}; its log says why"
            )
        })?;
    if tag == TAG_REJECT {
        bail!(
            "the PP master refused this stage: {}",
            String::from_utf8_lossy(&payload)
        );
    }
    Ok((tag, payload))
}

/// The NCCL ids of the `num_links` links between the stages, followed by the gate address of the
/// next stage if it has one.
fn read_link_ids(master: &mut TcpStream, num_links: usize) -> Result<LinkInit> {
    let ids_bytes = num_links * ONECAT_NCCL_ID_BYTES;
    let max_bytes = ids_bytes + MAX_GATE_ADDR_BYTES;
    let (tag, payload) = read_answer(master, max_bytes, "the agreed plan")?;
    if tag != TAG_NCCL_INIT {
        bail!("expected TAG_NCCL_INIT for {num_links} PP links, got tag={tag}");
    }
    let other_build = || {
        format!(
            "TAG_NCCL_INIT holds {} bytes, not the {ids_bytes} of {num_links} PP link ids and a \
             gate address; the master runs another build",
            payload.len()
        )
    };
    let (ids, gate) = payload
        .split_at_checked(ids_bytes)
        .with_context(other_build)?;
    let next_stage_addr = decode_gate_addr(gate).with_context(other_build)?;
    Ok((
        ids.as_chunks::<ONECAT_NCCL_ID_BYTES>().0.to_vec(),
        next_stage_addr,
    ))
}
