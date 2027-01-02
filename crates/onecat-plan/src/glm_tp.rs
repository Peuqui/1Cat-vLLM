// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The model dimensions GLM-5.3 divides across the cards of one tensor-parallel
// stage.
//
// The one place that says whether a stage of `width` cards can hold the model. The tensor list
// (`glm_weights.rs`) states a `TpSplit` for every tensor it names and sizes the bytes of one rank
// from it. What the cut does NOT divide: the latent KV cache (every rank of a stage holds all of
// it, one latent head serves as K and V), the indexer, the router and the mHC streams; the rules
// for those tensors are `TpSplit::Replicated`.

use anyhow::{Result, anyhow};

use crate::model_config::ModelConfig;
use crate::stage_layout::StageLayout;
use crate::tp_split::split_extent;

/// A stage of GLM-5.3 whose width divides every model dimension the cut divides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmTpDims {
    width: usize,
}

impl GlmTpDims {
    /// Fails for a width the stage layout does not accept and for a model dimension `width` does
    /// not divide, naming it. The vocabulary is one of them: the LM head divides by rows.
    pub fn new(cfg: &ModelConfig, width: usize) -> Result<Self> {
        StageLayout::check_width(width)?;
        for (total, what) in [
            (cfg.linear_num_value_heads, "KDA value heads"),
            (cfg.num_attention_heads, "attention heads"),
            (cfg.intermediate_size, "dense intermediate size"),
            (
                cfg.shared_expert_intermediate_size,
                "shared-expert intermediate size",
            ),
            (cfg.moe_intermediate_size, "routed-expert intermediate size"),
            (cfg.vocab_size, "vocabulary"),
        ] {
            split_extent(total, width, what).map_err(|err| anyhow!("TP{width}: {err}"))?;
        }
        Ok(Self { width })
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
