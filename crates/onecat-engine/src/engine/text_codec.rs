// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Tokenizer access of the engine: encoding prompts and decoding token ids.

use anyhow::Result;

use super::OnecatEngine;

impl OnecatEngine {
    pub fn encode_raw(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.prompt_tokens.encode_prompt(&self.tokenizer, text)?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.tokenizer.encode_ordinary(text)?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    pub fn vocab_pieces(&self) -> Vec<String> {
        (0..self.model_cfg.vocab_size)
            .map(|id| {
                self.tokenizer
                    .decode(&[id as u32], false)
                    .unwrap_or_default()
            })
            .collect()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let formatted = self.model_cfg.family.format_prompt(text);
        self.encode_raw(formatted.as_ref())
    }

    fn decode_inner(&self, token_ids: &[i32], skip_special: bool) -> Result<String> {
        let ids: Vec<u32> = token_ids
            .iter()
            .filter_map(|&t| u32::try_from(t).ok())
            .collect();
        self.tokenizer.decode(&ids, skip_special)
    }

    pub fn decode(&self, token_ids: &[i32]) -> Result<String> {
        self.decode_inner(token_ids, true)
    }

    pub fn decode_raw(&self, token_ids: &[i32]) -> Result<String> {
        self.decode_inner(token_ids, false)
    }

    pub fn decode_token_with_raw_bytes(&self, token_id: i32) -> (String, Option<Vec<u8>>) {
        if token_id < 0 {
            return (String::new(), None);
        }
        crate::scheduler::decode_token_with_raw_bytes(&self.tokenizer, token_id as u32)
    }
}
