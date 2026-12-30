// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A test run again in a child process of this test binary.

use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

/// A test run again in a child process: how it ended, and what it printed.
pub(crate) struct ChildRun {
    pub(crate) status: ExitStatus,
    /// Standard output and standard error together.
    pub(crate) output: String,
}

/// Runs `test` (the full path of an `#[ignore]`d test of this binary) in a child process with `env`
/// set. For a run that ends a card's CUDA context on purpose (a kernel that traps): the context is
/// unusable afterwards, so the rest of the tests must not share the process. A child that has not
/// ended within `timeout` is killed and is an error.
pub(crate) fn run_test_in_child(
    test: &str,
    env: &[(&str, &str)],
    timeout: Duration,
) -> Result<ChildRun> {
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "--include-ignored",
            "--exact",
            test,
            "--nocapture",
            "--test-threads=1",
        ])
        .envs(env.iter().copied())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // The pipes are drained while the child runs, or a chatty child would block on a full pipe.
    let readers: Vec<_> = [
        child
            .stdout
            .take()
            .map(|pipe| Box::new(pipe) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|pipe| Box::new(pipe) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    .map(|mut pipe| {
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = std::io::Read::read_to_string(&mut pipe, &mut text);
            text
        })
    })
    .collect();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if started.elapsed() > timeout {
            child.kill()?;
            child.wait()?;
            bail!("the child process of {test} did not end within {timeout:?}");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let output = readers
        .into_iter()
        .map(|reader| reader.join().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(ChildRun { status, output })
}
