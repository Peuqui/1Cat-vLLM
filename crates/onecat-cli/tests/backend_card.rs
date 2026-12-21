// SPDX-License-Identifier: Apache-2.0
// The card that `--devices` names first decides which backend library the process loads, not the
// first visible card. Observed on the built `onecat` binary through the dynamic loader's trace.

use std::process::{Command, Output};

/// `onecat plan` on the named card, with `visible` as the cards CUDA shows to it. The model does
/// not exist: the command ends after the library is loaded and before anything runs on a card.
fn plan_on(visible: &str, card: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_onecat"))
        .args([
            "plan",
            "--model",
            "no-such-model",
            "--tp",
            "1",
            "--devices",
            card,
        ])
        .env("CUDA_VISIBLE_DEVICES", visible)
        .env("LD_DEBUG", "libs")
        .env_remove("ONECAT_BACKEND_LIB")
        .output()
        .expect("the onecat binary must start")
}

/// File names of the backend libraries the dynamic loader initialised.
fn loaded_backends(output: &Output) -> Vec<String> {
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter_map(|line| line.split_once("calling init: "))
        .filter_map(|(_, path)| path.trim().rsplit('/').next())
        .filter(|name| name.starts_with("lib1cat_sm"))
        .map(str::to_string)
        .collect()
}

/// The visible cards as `CUDA_VISIBLE_DEVICES` entries, each with the library it needs.
fn visible_cards() -> Vec<(String, &'static str)> {
    let devices = onecat_ops::probe_all_devices().expect("the cards must be probed");
    let entries: Vec<String> = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(list) => list.split(',').map(str::to_string).collect(),
        Err(_) => (0..devices.len()).map(|card| card.to_string()).collect(),
    };
    devices
        .iter()
        .zip(entries)
        .filter_map(|(device, entry)| {
            onecat_ops::library_for_capability(device.sm_major, device.sm_minor)
                .map(|library| (entry, library))
        })
        .collect()
}

#[test]
#[ignore = "needs two visible GPUs that need different backend libraries"]
fn the_named_card_chooses_the_library_in_either_order() {
    let cards = visible_cards();
    let first = cards.first().expect("no visible GPU");
    let second = cards
        .iter()
        .find(|card| card.1 != first.1)
        .unwrap_or_else(|| {
            panic!(
                "all visible GPUs need {}: the test needs a second architecture",
                first.1
            )
        });
    // A process loads one library, so each direction is its own run: the named card is the
    // second visible one and needs another library than the first visible one.
    for (other, named) in [(first, second), (second, first)] {
        let output = plan_on(&format!("{},{}", other.0, named.0), "1");
        assert_eq!(
            loaded_backends(&output),
            [named.1],
            "card {} was named, card {} is visible first",
            named.0,
            other.0
        );
    }
}

#[test]
#[ignore = "needs a visible GPU"]
fn a_named_card_the_driver_does_not_show_is_refused() {
    let cards = visible_cards();
    let first = cards.first().expect("no visible GPU");
    let output = plan_on(&first.0, "99");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("card 99 was named to choose the backend library"),
        "{stderr}"
    );
    assert_eq!(loaded_backends(&output), Vec::<String>::new());
}
