// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The model dimensions GLM-5.3 divides across the cards of one tensor-parallel
// stage.
//
// The one place that says which model dimensions a stage of `width` cards divides. The tensor list
// (`glm_weights.rs`) states a `TpSplit` for every tensor it names and sizes the bytes of one rank
// from it; whatever counts the heads and intermediate widths of one rank takes them from
// `GlmTpDims`, so a rule that changes changes here and in the list only. What the cut does NOT
// divide: the latent KV cache (every rank of a stage holds all of it, one latent head serves as K
// and V), the indexer, the router and the mHC streams; the rules for those tensors are
// `TpSplit::Replicated`.

use anyhow::{Result, anyhow};

use crate::model_config::ModelConfig;
use crate::stage_layout::StageLayout;
use crate::tp_split::split_extent;

/// The model dimensions one rank of a stage of `width` cards holds of GLM-5.3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmTpDims {
    width: usize,
    /// KDA value heads of one rank.
    pub kda_heads: usize,
    /// Attention heads of one MLA layer of one rank (the latent KV heads stay whole).
    pub mla_heads: usize,
    /// Intermediate width of the dense MLP of one rank.
    pub dense_inter: usize,
    /// Intermediate width of the shared expert of one rank.
    pub shared_inter: usize,
    /// Intermediate width of every routed expert of one rank.
    pub moe_inter: usize,
    /// Vocabulary rows of the LM head one rank holds: the head divides by rows, so the stage that
    /// holds it has each of its cards read a slice of the vocabulary.
    pub vocab_local: usize,
}

impl GlmTpDims {
    /// The dimensions of a stage of `width` cards. Fails for a width the stage layout does not
    /// accept and for a model dimension `width` does not divide, naming it.
    pub fn new(cfg: &ModelConfig, width: usize) -> Result<Self> {
        StageLayout::check_width(width)?;
        let divide = |total: usize, what: &str| {
            split_extent(total, width, what).map_err(|err| anyhow!("TP{width}: {err}"))
        };
        Ok(Self {
            width,
            kda_heads: divide(cfg.linear_num_value_heads, "KDA value heads")?,
            mla_heads: divide(cfg.num_attention_heads, "attention heads")?,
            dense_inter: divide(cfg.intermediate_size, "dense intermediate size")?,
            shared_inter: divide(
                cfg.shared_expert_intermediate_size,
                "shared-expert intermediate size",
            )?,
            moe_inter: divide(cfg.moe_intermediate_size, "routed-expert intermediate size")?,
            vocab_local: divide(cfg.vocab_size, "vocabulary")?,
        })
    }

    /// Cards of the stage.
    pub fn width(&self) -> usize {
        self.width
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::glm_config;

    fn counts(dims: GlmTpDims) -> (usize, usize, usize, usize, usize) {
        (
            dims.kda_heads,
            dims.mla_heads,
            dims.dense_inter,
            dims.shared_inter,
            dims.moe_inter,
        )
    }

    #[test]
    fn a_stage_of_two_cards_holds_half_the_heads_and_widths() {
        let cfg = glm_config().unwrap();
        let whole = GlmTpDims::new(&cfg, 1).unwrap();
        assert_eq!(counts(whole), (64, 64, 12_288, 2048, 2048));
        let half = GlmTpDims::new(&cfg, 2).unwrap();
        assert_eq!(half.width, 2);
        assert_eq!(counts(half), (32, 32, 6144, 1024, 1024));
        assert_eq!((whole.vocab_local, half.vocab_local), (154_880, 77_440));
    }

    #[test]
    fn a_width_the_layout_refuses_is_refused_with_its_message() {
        let cfg = glm_config().unwrap();
        let layout = StageLayout::check_width(3).unwrap_err().to_string();
        assert_eq!(GlmTpDims::new(&cfg, 3).unwrap_err().to_string(), layout);
    }

    #[test]
    fn every_dimension_a_width_does_not_divide_is_named() {
        type Field = fn(&mut ModelConfig) -> &mut usize;
        let cases: [(Field, &str); 6] = [
            (|c| &mut c.vocab_size, "vocabulary 63"),
            (|c| &mut c.linear_num_value_heads, "KDA value heads 63"),
            (|c| &mut c.num_attention_heads, "attention heads 63"),
            (|c| &mut c.intermediate_size, "dense intermediate size 63"),
            (
                |c| &mut c.shared_expert_intermediate_size,
                "shared-expert intermediate size 63",
            ),
            (
                |c| &mut c.moe_intermediate_size,
                "routed-expert intermediate size 63",
            ),
        ];
        for (field, named) in cases {
            let mut cfg = glm_config().unwrap();
            *field(&mut cfg) = 63;
            let err = GlmTpDims::new(&cfg, 2).unwrap_err().to_string();
            assert_eq!(
                err,
                format!("TP2: {named} do not divide into 2 equal slices")
            );
            assert!(GlmTpDims::new(&cfg, 1).is_ok(), "{named}");
        }
    }
}
