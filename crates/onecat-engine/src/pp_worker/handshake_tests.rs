// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The startup handshake of the pipeline stages, on real loopback sockets: the master refuses a stage
// whose widths, fixed plan values or pack layers do not fit, agrees with all stages on the smallest
// of each sized plan value, and hands out NCCL ids only once every stage plans with them; every side
// ends with the reason instead of waiting.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use onecat_ops::ONECAT_NCCL_ID_BYTES;
use onecat_plan::{AgreedPlanValues, EngineConfig, StageLayout};

use super::handshake::{
    StageHello, accept_peers, agree_on_plan, check_layer_cover, decode_values, encode_values,
    join_pipeline, reject_all,
};
use super::ib_gate::encode_gate_addr;
use super::wire::{
    MAX_REJECT_BYTES, TAG_AGREED_VALUES, TAG_NCCL_INIT, TAG_OLD_HELLO, TAG_REJECT, TAG_STAGE_HELLO,
    TAG_STAGE_PLANNED, WireWriter, read_frame, write_frame,
};

/// How long a side waits for the other; a hang is a failure of the test, not a blocked run.
const PATIENCE: Duration = Duration::from_secs(20);

/// The model of these tests has 30 layers; the 1,2,2 pipeline holds ten per stage.
const NUM_LAYERS: usize = 30;

type Ids = Vec<[u8; ONECAT_NCCL_ID_BYTES]>;

/// How a process plans again with the agreed values: the values its new plan comes to.
type Replan = fn(&AgreedPlanValues) -> Result<AgreedPlanValues>;

/// A process whose new plan comes to exactly the agreed values.
fn plans_as_agreed(agreed: &AgreedPlanValues) -> Result<AgreedPlanValues> {
    Ok(agreed.clone())
}

fn layout(widths: &str) -> StageLayout {
    StageLayout::parse(widths).unwrap()
}

/// The master's plan values: block size 16, DCP 1, eight sequences, prefill steps of 2048, a
/// context of 65536.
const SHARED: [u64; 5] = [16, 1, 8, 2048, 65536];

/// The master's values with value `index` replaced by `value`.
fn shared_with(changes: &[(usize, u64)]) -> [u64; 5] {
    let mut values = SHARED;
    for &(index, value) in changes {
        values[index] = value;
    }
    values
}

fn values(values: [u64; 5]) -> AgreedPlanValues {
    AgreedPlanValues::from_wire(values.to_vec()).unwrap()
}

fn hello(stage: usize, widths: &str, layers: Range<usize>, plan: [u64; 5]) -> StageHello {
    StageHello {
        stage,
        layout: layout(widths),
        layers,
        values: values(plan),
        gate_port: 0,
    }
}

/// Stage `stage` of the 1,2,2 pipeline with its ten layers and the master's values.
fn stage(stage: usize) -> StageHello {
    hello(stage, "1,2,2", stage * 10..stage * 10 + 10, SHARED)
}

fn listen() -> (TcpListener, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    (listener, addr)
}

/// Connects from the test thread, so the connection is queued at the master before the next one:
/// the master accepts them in this order.
fn connect(addr: SocketAddr) -> TcpStream {
    let sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(PATIENCE)).unwrap();
    sock
}

/// What a stage ends with: its link ids, and the values it planned again with, if it had to.
struct Joined {
    ids: Ids,
    next_stage_addr: Option<SocketAddr>,
    replanned: Option<AgreedPlanValues>,
}

/// A stage on `sock` that joins a pipeline of two links with `hello`, planning again by `replan`.
fn run_stage_with(
    mut sock: TcpStream,
    hello: StageHello,
    replan: Replan,
) -> JoinHandle<Result<Joined>> {
    thread::spawn(move || {
        let mut replanned = None;
        let (ids, next_stage_addr) = join_pipeline(&mut sock, &hello, 2, |agreed| {
            replanned = Some(agreed.clone());
            replan(agreed)
        })?;
        Ok(Joined {
            ids,
            next_stage_addr,
            replanned,
        })
    })
}

fn run_stage(sock: TcpStream, hello: StageHello) -> JoinHandle<Result<Joined>> {
    run_stage_with(sock, hello, plans_as_agreed)
}

/// The master's side up to the link ids, with the values it planned again with, if it had to.
fn admit(
    listener: &TcpListener,
    master: &StageHello,
    replan: Replan,
) -> Result<(Vec<TcpStream>, Option<AgreedPlanValues>)> {
    let peers = accept_peers(listener, master, NUM_LAYERS)?;
    let mut replanned = None;
    let socks = agree_on_plan(peers.peers, &master.values, |agreed| {
        replanned = Some(agreed.clone());
        replan(agreed)
    })?;
    Ok((socks, replanned))
}

/// Sends every stage ids that name the socket it came in on, so the order is visible.
fn send_ids(socks: &mut [TcpStream]) {
    for (index, sock) in socks.iter_mut().enumerate() {
        let ids = [index as u8 + 1; ONECAT_NCCL_ID_BYTES * 2];
        write_frame(sock, TAG_NCCL_INIT, &ids).unwrap();
    }
}

fn refusal_of(stage: JoinHandle<Result<Joined>>) -> String {
    match stage.join().unwrap() {
        Ok(_) => "the stage joined".to_string(),
        Err(err) => format!("{err:#}"),
    }
}

#[test]
fn a_hello_carries_stage_widths_layers_and_plan_values() {
    let sent = hello(2, "1,2,2", 20..30, SHARED);
    assert_eq!(StageHello::decode(&sent.encode()).unwrap(), sent);
    // A list with an unsupported width is refused while decoding, naming the stage that sent it
    // and the stage of the list the width stands at.
    let mut bad = sent.encode();
    bad[8..12].copy_from_slice(&3u32.to_le_bytes());
    let err = format!("{:#}", StageHello::decode(&bad).unwrap_err());
    assert!(
        err.contains("hello of stage 2")
            && err.contains("pipeline stage 0")
            && err.contains("width 3"),
        "{err}"
    );
    let listening = StageHello {
        gate_port: 40_000,
        ..sent.clone()
    };
    assert_eq!(StageHello::decode(&listening.encode()).unwrap(), listening);
    let mut wide_port = sent.encode();
    let end = wide_port.len();
    wide_port[end - 4..].copy_from_slice(&65_536u32.to_le_bytes());
    let err = format!("{:#}", StageHello::decode(&wide_port).unwrap_err());
    assert!(err.contains("gate port from stage 2"), "{err}");
    let full = sent.encode();
    assert!(StageHello::decode(&full[..full.len() - 3]).is_err());
    assert!(StageHello::decode(&[full.clone(), vec![0; 4]].concat()).is_err());
    let no_layers = hello(2, "1,2,2", 20..20, SHARED).encode();
    let err = format!("{:#}", StageHello::decode(&no_layers).unwrap_err());
    assert!(err.contains("holds no layers"), "{err}");
    // The longest hello the master reads is that of a pipeline with one stage per layer.
    let widest = StageHello {
        stage: 1,
        layout: StageLayout::uniform(1, NUM_LAYERS).unwrap(),
        layers: 1..2,
        values: sent.values.clone(),
        gate_port: u16::MAX,
    };
    assert_eq!(widest.encode().len(), StageHello::max_bytes(NUM_LAYERS));
    // The agreed values travel alone, with nothing behind them.
    let agreed = encode_values(&sent.values);
    assert_eq!(decode_values(&agreed).unwrap(), sent.values);
    assert!(decode_values(&[agreed.clone(), vec![0]].concat()).is_err());
    assert!(decode_values(&agreed[..agreed.len() - 1]).is_err());
}

#[test]
fn the_master_names_every_difference_of_a_stage() {
    let master = stage(0);
    for peer in [1, 2] {
        stage(peer).check_against(&master).unwrap();
    }
    // Stage 2 has the right width for itself (2) but a different list.
    let err = hello(2, "1,4,2", 20..30, SHARED)
        .check_against(&master)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("PP stage 2") && err.contains("pipeline stage 1 has width 2 against 4"),
        "{err}"
    );
    let err = hello(1, "1,2", 10..20, SHARED)
        .check_against(&master)
        .unwrap_err()
        .to_string();
    assert!(err.contains("3 stages against 2"), "{err}");
    for outside in [0, 3] {
        let peer = hello(outside, "1,2,2", 0..10, SHARED);
        assert!(peer.check_against(&master).is_err(), "stage {outside}");
    }
    // Every fixed value that differs is named, with the stage's number first.
    let changes = [(0, 32), (1, 4), (2, 4), (3, 1024), (4, 32768)];
    let err = hello(1, "1,2,2", 10..20, shared_with(&changes))
        .check_against(&master)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(
            "PP stage 1 plans with other values than stage 0: \
             block_size 32 against 16, dcp_size 4 against 1; give every stage the same flags"
        ),
        "{err}"
    );
    // Sized values are agreed on after the hello, smaller or larger.
    for sized in [
        [(2, 4), (3, 1024), (4, 32768)],
        [(2, 16), (3, 4096), (4, 131072)],
    ] {
        hello(1, "1,2,2", 10..20, shared_with(&sized))
            .check_against(&master)
            .unwrap();
    }
}

#[test]
fn the_stage_packs_hold_every_layer_once_in_stage_order() {
    check_layer_cover(&[0..10, 10..20, 20..30], NUM_LAYERS).unwrap();
    // An uneven split is the user's choice and fine as long as it covers the model.
    check_layer_cover(&[0..4, 4..19, 19..30], NUM_LAYERS).unwrap();
    let cases = [
        (
            vec![0..10, 12..20, 20..30],
            "layers 10..12 are in no stage's pack",
        ),
        (vec![0..10, 8..20, 20..30], "PP stage 1 holds layers 8..20"),
        (
            vec![10..20, 0..10, 20..30],
            "layers 0..10 are in no stage's pack",
        ),
        (
            vec![0..10, 10..20, 20..28],
            "hold layers 0..28, the model has 30",
        ),
        (
            vec![0..10, 10..20, 20..31],
            "hold layers 0..31, the model has 30",
        ),
    ];
    for (layers, expected) in cases {
        let err = check_layer_cover(&layers, NUM_LAYERS)
            .unwrap_err()
            .to_string();
        assert!(err.contains(expected), "{layers:?}: {err}");
    }
}

#[test]
fn stages_of_different_widths_connect_in_stage_order() {
    let (listener, addr) = listen();
    // Stage 2 connects first: the sockets still come back stage 1 first.
    let late = run_stage(connect(addr), stage(2));
    let early = run_stage(connect(addr), stage(1));
    let (mut socks, replanned) = admit(&listener, &stage(0), plans_as_agreed).unwrap();
    assert_eq!(socks.len(), 2);
    send_ids(&mut socks);
    let (early, late) = (
        early.join().unwrap().unwrap(),
        late.join().unwrap().unwrap(),
    );
    assert_eq!(early.ids[0], [1; ONECAT_NCCL_ID_BYTES]);
    assert_eq!(late.ids[0], [2; ONECAT_NCCL_ID_BYTES]);
    // All of them planned alike: nobody plans again.
    assert_eq!(
        (replanned, early.replanned, late.replanned),
        (None, None, None)
    );
}

/// Each stage says where it listens for the IB send gate of the stage before it. The master learns
/// these addresses with the hellos and passes each stage the next one's behind its link ids.
#[test]
fn a_stage_learns_the_gate_address_of_the_next_stage_with_its_link_ids() {
    let (listener, addr) = listen();
    let listening = |index, gate_port| StageHello {
        gate_port,
        ..stage(index)
    };
    let first = run_stage(connect(addr), listening(1, 40_001));
    let second = run_stage(connect(addr), listening(2, 40_002));
    let admitted = accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap();
    let gate = |port| Some(SocketAddr::new(addr.ip(), port));
    assert_eq!(admitted.gate_addrs, [None, gate(40_001), gate(40_002)]);
    let gate_addrs = admitted.gate_addrs;
    let mut socks = agree_on_plan(admitted.peers, &values(SHARED), plans_as_agreed).unwrap();
    for (index, sock) in socks.iter_mut().enumerate() {
        let mut payload = vec![0u8; ONECAT_NCCL_ID_BYTES * 2];
        if let Some(next) = gate_addrs.get(index + 2).copied().flatten() {
            encode_gate_addr(next, &mut payload);
        }
        write_frame(sock, TAG_NCCL_INIT, &payload).unwrap();
    }
    assert_eq!(first.join().unwrap().unwrap().next_stage_addr, gate(40_002));
    assert_eq!(second.join().unwrap().unwrap().next_stage_addr, None);
}

/// Stages that planned apart, as automatic values do with different drafters or cards, all plan
/// again with the smallest of each sized value, the master too; who planned exactly those keeps
/// its plan.
#[test]
fn stages_that_planned_apart_all_plan_with_the_smallest_values() {
    let (listener, addr) = listen();
    let first = run_stage(
        connect(addr),
        hello(
            1,
            "1,2,2",
            10..20,
            shared_with(&[(2, 16), (3, 1024), (4, 131072)]),
        ),
    );
    let second = run_stage(
        connect(addr),
        hello(2, "1,2,2", 20..30, shared_with(&[(2, 4)])),
    );
    let (mut socks, master) = admit(&listener, &stage(0), plans_as_agreed).unwrap();
    send_ids(&mut socks);
    let agreed = values(shared_with(&[(2, 4), (3, 1024)]));
    for (name, replanned) in [
        ("master", master),
        ("first", first.join().unwrap().unwrap().replanned),
        ("second", second.join().unwrap().unwrap().replanned),
    ] {
        assert_eq!(replanned.as_ref(), Some(&agreed), "{name}");
    }
    // A stage that planned exactly the agreed values keeps its plan.
    let (listener, addr) = listen();
    let small = run_stage(
        connect(addr),
        hello(1, "1,2,2", 10..20, shared_with(&[(4, 32768)])),
    );
    let matching = run_stage(connect(addr), stage(2));
    let (mut socks, master) = admit(&listener, &stage(0), plans_as_agreed).unwrap();
    send_ids(&mut socks);
    let agreed = values(shared_with(&[(4, 32768)]));
    assert_eq!(master, Some(agreed.clone()));
    assert_eq!(small.join().unwrap().unwrap().replanned, None);
    assert_eq!(matching.join().unwrap().unwrap().replanned, Some(agreed));
}

/// A process that cannot plan with the agreed values, or comes to others, stops the pipeline before
/// any link id: the master tells every stage why.
#[test]
fn a_process_that_cannot_plan_as_agreed_stops_every_stage_before_any_link_id() {
    fn no_room(_: &AgreedPlanValues) -> Result<AgreedPlanValues> {
        bail!("no room on this card")
    }
    fn more_sequences(agreed: &AgreedPlanValues) -> Result<AgreedPlanValues> {
        let mut values = agreed.values().to_vec();
        values[2] += 1;
        AgreedPlanValues::from_wire(values)
    }
    let smaller = shared_with(&[(2, 4)]);
    // Stage 2 fails to plan again and closes; the master names it to stage 1.
    let (listener, addr) = listen();
    let bystander = run_stage(connect(addr), hello(1, "1,2,2", 10..20, SHARED));
    let failing = run_stage_with(connect(addr), hello(2, "1,2,2", 20..30, SHARED), no_room);
    let small_master = hello(0, "1,2,2", 0..10, smaller);
    let err = format!(
        "{:#}",
        admit(&listener, &small_master, plans_as_agreed).unwrap_err()
    );
    let reason = "PP stage 2 closed the handshake while it planned with the agreed values";
    assert!(err.contains(reason), "{err}");
    assert!(refusal_of(bystander).contains(reason));
    let own = refusal_of(failing);
    assert!(
        own.contains("PP stage 2 cannot plan with the agreed values")
            && own.contains("no room on this card"),
        "{own}"
    );
    // The master itself comes to other values: every stage is refused with them.
    let (listener, addr) = listen();
    let first = run_stage(connect(addr), stage(1));
    let second = run_stage(connect(addr), hello(2, "1,2,2", 20..30, smaller));
    let err = format!(
        "{:#}",
        admit(&listener, &stage(0), more_sequences).unwrap_err()
    );
    let reason = "PP stage 0 planned again with the agreed values and came to other ones: \
                  max_concurrency 5 against 4";
    assert!(err.contains(reason), "{err}");
    for side in [first, second] {
        assert!(refusal_of(side).contains(reason));
    }
}

/// A process given `--max-context 131072` that plans again with the agreed values, under a strict
/// plan or without one.
fn given_context(strict_plan: bool, agreed: &AgreedPlanValues) -> Result<AgreedPlanValues> {
    let config = EngineConfig {
        max_concurrency: 0,
        max_context: 131072,
        strict_plan,
        ..EngineConfig::default()
    };
    agreed.applied_to(&config)?;
    Ok(agreed.clone())
}

fn strict_given_context(agreed: &AgreedPlanValues) -> Result<AgreedPlanValues> {
    given_context(true, agreed)
}

fn lenient_given_context(agreed: &AgreedPlanValues) -> Result<AgreedPlanValues> {
    given_context(false, agreed)
}

/// A flag given to one process only is never lowered under a strict plan: that process stops with
/// both numbers, at a stage or at the master, before any link id. Without a strict plan it plans
/// with the agreed value like the others.
#[test]
fn a_strict_plan_stops_every_stage_rather_than_lower_a_given_flag() {
    let large = shared_with(&[(4, 131072)]);
    let numbers = "--max-context 131072 was given, the PP stages agreed on 65536";
    // At stage 1.
    let (listener, addr) = listen();
    let given = run_stage_with(
        connect(addr),
        hello(1, "1,2,2", 10..20, large),
        strict_given_context,
    );
    let bystander = run_stage(connect(addr), stage(2));
    let err = format!(
        "{:#}",
        admit(&listener, &stage(0), plans_as_agreed).unwrap_err()
    );
    let reason = "PP stage 1 closed the handshake while it planned with the agreed values";
    assert!(err.contains(reason), "{err}");
    assert!(refusal_of(bystander).contains(reason));
    let own = refusal_of(given);
    assert!(
        own.contains("PP stage 1 cannot plan with the agreed values") && own.contains(numbers),
        "{own}"
    );
    // At the master: every stage reads the reason.
    let (listener, addr) = listen();
    let first = run_stage(connect(addr), stage(1));
    let second = run_stage(connect(addr), stage(2));
    let master = hello(0, "1,2,2", 0..10, large);
    let err = format!(
        "{:#}",
        admit(&listener, &master, strict_given_context).unwrap_err()
    );
    assert!(
        err.contains("PP stage 0 cannot plan with the agreed values") && err.contains(numbers),
        "{err}"
    );
    for side in [first, second] {
        assert!(refusal_of(side).contains(numbers));
    }
    // Without a strict plan the given flag is lowered.
    let (listener, addr) = listen();
    let given = run_stage_with(
        connect(addr),
        hello(1, "1,2,2", 10..20, large),
        lenient_given_context,
    );
    let other = run_stage(connect(addr), stage(2));
    let (mut socks, master) = admit(&listener, &stage(0), plans_as_agreed).unwrap();
    send_ids(&mut socks);
    assert_eq!(master, None);
    assert_eq!(
        given.join().unwrap().unwrap().replanned,
        Some(values(SHARED))
    );
    assert_eq!(other.join().unwrap().unwrap().replanned, None);
}

/// A stage that answers the agreed values with anything but its confirmation is named, and every
/// stage is refused before any link id.
#[test]
fn a_stage_that_answers_the_agreement_out_of_turn_is_named() {
    let (listener, addr) = listen();
    let bystander = run_stage(connect(addr), stage(1));
    let mut sock = connect(addr);
    let odd = thread::spawn(move || -> Result<u8> {
        write_frame(&mut sock, TAG_STAGE_HELLO, &stage(2).encode())?;
        let (tag, _) = read_frame(&mut sock)?;
        if tag != TAG_AGREED_VALUES {
            bail!("the master answered the hello with tag {tag}");
        }
        write_frame(&mut sock, TAG_OLD_HELLO, &[])?;
        Ok(read_frame(&mut sock)?.0)
    });
    let err = format!(
        "{:#}",
        admit(&listener, &stage(0), plans_as_agreed).unwrap_err()
    );
    let reason = "PP stage 2 answered the agreed plan values with tag 1";
    assert!(err.contains(reason), "{err}");
    assert!(refusal_of(bystander).contains(reason));
    assert_eq!(odd.join().unwrap().unwrap(), TAG_REJECT);
}

/// A refusal reaches the offender and every stage admitted before it, before any id is sent, and
/// all of them end; the master returns the same reason.
#[test]
fn a_stage_with_other_fixed_values_is_refused_by_name_before_any_link_id() {
    let (listener, addr) = listen();
    let bystander = run_stage(connect(addr), stage(1));
    let offender = run_stage(
        connect(addr),
        hello(2, "1,2,2", 20..30, shared_with(&[(0, 32), (1, 4)])),
    );
    let err = format!(
        "{:#}",
        accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap_err()
    );
    let both = "block_size 32 against 16, dcp_size 4 against 1";
    assert!(err.contains("PP stage 2") && err.contains(both), "{err}");
    for (name, side) in [("offender", offender), ("bystander", bystander)] {
        let refusal = refusal_of(side);
        assert!(
            refusal.contains("the PP master refused this stage") && refusal.contains(both),
            "{name}: {refusal}"
        );
    }
}

#[test]
fn a_stage_with_another_width_list_is_refused_by_name() {
    let (listener, addr) = listen();
    let bystander = run_stage(connect(addr), stage(1));
    let offender = run_stage(connect(addr), hello(2, "1,2,4", 20..30, SHARED));
    let err = format!(
        "{:#}",
        accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap_err()
    );
    assert!(err.contains("PP stage 2") && err.contains("1,2,4"), "{err}");
    for side in [offender, bystander] {
        assert!(refusal_of(side).contains("PP stage 2"));
    }
}

/// The layers are checked once every stage has said hello; then all of them are refused.
#[test]
fn packs_that_leave_a_layer_out_are_refused_before_any_link_id() {
    let (listener, addr) = listen();
    let first = run_stage(connect(addr), stage(1));
    let second = run_stage(connect(addr), hello(2, "1,2,2", 21..30, SHARED));
    let err = format!(
        "{:#}",
        accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap_err()
    );
    assert!(
        err.contains("layers 20..21 are in no stage's pack"),
        "{err}"
    );
    for side in [first, second] {
        assert!(refusal_of(side).contains("layers 20..21"));
    }
}

#[test]
fn a_second_connection_for_one_stage_is_refused() {
    let (listener, addr) = listen();
    let first = run_stage(connect(addr), stage(1));
    let second = run_stage(connect(addr), stage(1));
    let err = format!(
        "{:#}",
        accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap_err()
    );
    assert!(err.contains("duplicate connection for PP stage 1"), "{err}");
    for side in [first, second] {
        assert!(refusal_of(side).contains("refused"));
    }
}

/// A stage that stops between connecting and its hello, on its pack check for one, closes the
/// connection: the master ends with that and refuses the stages it admitted.
#[test]
fn a_stage_that_closes_before_its_hello_ends_the_handshake() {
    let (listener, addr) = listen();
    let bystander = run_stage(connect(addr), stage(1));
    drop(connect(addr));
    let (done, ended) = std::sync::mpsc::channel();
    thread::spawn(move || done.send(accept_peers(&listener, &stage(0), NUM_LAYERS).map(|_| ())));
    let err = format!(
        "{:#}",
        ended
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the master still waits for a stage that is gone")
            .unwrap_err()
    );
    let reason = "no hello could be read from the stage; its log says why";
    assert!(err.contains(reason), "{err}");
    assert!(refusal_of(bystander).contains(reason));
}

/// A stage of an earlier build says hello with stage, own width and stage count under the old
/// tag. This master refuses it by name, and the old stage reads the refusal instead of ids.
#[test]
fn the_hello_of_an_older_build_is_refused_by_name() {
    let (listener, addr) = listen();
    let mut old = connect(addr);
    let old_stage = thread::spawn(move || {
        let mut hello = WireWriter::with_capacity(12);
        for value in [1u32, 2, 3] {
            hello.u32(value);
        }
        write_frame(&mut old, TAG_OLD_HELLO, &hello.buf)?;
        read_frame(&mut old)
    });
    let err = format!(
        "{:#}",
        accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap_err()
    );
    assert!(err.contains("the hello of an older build"), "{err}");
    let (tag, reason) = old_stage.join().unwrap().unwrap();
    assert_eq!(tag, TAG_REJECT);
    assert!(String::from_utf8_lossy(&reason).contains("older build"));
}

/// A master that closes the handshake, as one of an earlier build does at this hello and any
/// master that stops without a word, leaves the stage pointing at the master's log; a master that
/// skips the agreement or sends ids of another pipeline is named.
#[test]
fn a_master_that_closes_or_answers_out_of_turn_is_named() {
    let (listener, addr) = listen();
    let stage1 = run_stage(connect(addr), stage(1));
    let (mut sock, _) = listener.accept().unwrap();
    let (tag, _) = read_frame(&mut sock).unwrap();
    assert_eq!(tag, TAG_STAGE_HELLO);
    drop(sock);
    let err = refusal_of(stage1);
    assert!(
        err.contains(
            "the PP master closed the handshake without an answer to this stage's hello; \
             its log says why"
        ),
        "{err}"
    );
    // Closed after the agreement: the stage names that step.
    let stage1 = run_stage(connect(addr), stage(1));
    let (mut sock, _) = listener.accept().unwrap();
    read_frame(&mut sock).unwrap();
    write_frame(
        &mut sock,
        TAG_AGREED_VALUES,
        &encode_values(&values(SHARED)),
    )
    .unwrap();
    assert_eq!(read_frame(&mut sock).unwrap().0, TAG_STAGE_PLANNED);
    drop(sock);
    let err = refusal_of(stage1);
    assert!(
        err.contains("without an answer to the agreed plan"),
        "{err}"
    );
    // Ids straight after the hello.
    let stage1 = run_stage(connect(addr), stage(1));
    let (mut sock, _) = listener.accept().unwrap();
    read_frame(&mut sock).unwrap();
    write_frame(&mut sock, TAG_NCCL_INIT, &[0u8; ONECAT_NCCL_ID_BYTES * 2]).unwrap();
    let err = refusal_of(stage1);
    assert!(err.contains("answered the hello with tag 2"), "{err}");
    // Ids for another number of links.
    let stage1 = run_stage(connect(addr), stage(1));
    let (mut sock, _) = listener.accept().unwrap();
    read_frame(&mut sock).unwrap();
    write_frame(
        &mut sock,
        TAG_AGREED_VALUES,
        &encode_values(&values(SHARED)),
    )
    .unwrap();
    read_frame(&mut sock).unwrap();
    write_frame(&mut sock, TAG_NCCL_INIT, &[0u8; ONECAT_NCCL_ID_BYTES * 3]).unwrap();
    let err = refusal_of(stage1);
    assert!(err.contains("the master runs another build"), "{err}");
}

#[test]
fn a_hello_longer_than_any_pipeline_needs_is_refused_unread() {
    let (listener, addr) = listen();
    let mut sock = connect(addr);
    let sender = thread::spawn(move || {
        // Only the frame header: a length no hello of a 30-layer model can have.
        let mut header = vec![TAG_STAGE_HELLO];
        header.extend(1_000_000u32.to_le_bytes());
        std::io::Write::write_all(&mut sock, &header)?;
        read_frame(&mut sock)
    });
    let err = format!(
        "{:#}",
        accept_peers(&listener, &stage(0), NUM_LAYERS).unwrap_err()
    );
    assert!(err.contains("exceeds hard cap"), "{err}");
    assert_eq!(sender.join().unwrap().unwrap().0, TAG_REJECT);
}

#[test]
fn a_refusal_is_cut_to_the_length_a_stage_reads() {
    let (listener, addr) = listen();
    let stage1 = run_stage(connect(addr), stage(1));
    let (mut sock, _) = listener.accept().unwrap();
    read_frame(&mut sock).unwrap();
    let reason = anyhow!("{}", "ä".repeat(MAX_REJECT_BYTES));
    reject_all([&mut sock].into_iter(), &reason);
    let err = refusal_of(stage1);
    let text = err.trim_start_matches("the PP master refused this stage: ");
    assert!(
        text.len() <= MAX_REJECT_BYTES && text.len() > MAX_REJECT_BYTES - 2,
        "{}",
        text.len()
    );
    assert!(!text.contains('\u{fffd}'), "cut inside a character");
}
