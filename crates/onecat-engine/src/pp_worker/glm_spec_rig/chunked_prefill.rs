// SPDX-License-Identifier: Apache-2.0
// A prefill in several steps, the way the engine splits a long prompt: each chunk continues the
// sequence's KV and recurrent state where the one before stopped.

use anyhow::{Result, ensure};
use onecat_models::StepInput;

use super::{Rig, Role, step_input};

impl Rig {
    /// Prefills `prompt` in chunks of at most `chunk` tokens and returns the token after the last
    /// one. Every chunk reads the logits of its last row, which only the last chunk's counts.
    pub(in crate::pp_worker) fn prefill_chunked(
        &mut self,
        prompt: &[i32],
        chunk: usize,
    ) -> Result<i32> {
        ensure!(chunk > 1, "a chunk of one token is a decode step");
        let mut first = 0;
        for start in (0..prompt.len()).step_by(chunk) {
            let end = (start + chunk).min(prompt.len());
            let input = StepInput {
                logit_token_indices: vec![(end - start) as i32 - 1],
                ..step_input(&prompt[start..end], start, start == 0)
            };
            first = self.run(&input, Role::Prefill, false)?.tokens[0];
        }
        Ok(first)
    }
}
