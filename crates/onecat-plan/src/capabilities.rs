// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Declarative model-family execution capabilities and prompt helpers.

use std::borrow::Cow;

use anyhow::{Result, bail};

use crate::accel::{AccelerationProfile, SpecAccelPolicy};
use crate::config::KvCodecKind;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::state_pool_budget::PrefixStateKind;

const DEEPSEEK_EXTRA_EOS: &[i32] = &[1, 128805];
const GLM_LOOP_EXTRA_EOS: &[i32] = &[154_820, 154_827, 154_829];
const MISTRAL5_EXTRA_EOS: &[i32] = &[2];
const MUSE_GLIMMER_EXTRA_EOS: &[i32] = &[200_001, 200_008];

/// Declarative execution capabilities and policy invariants for a [`ModelFamily`].
///
/// Upper runtime layers (`onecat-engine`) query these capabilities instead of branching
/// directly on concrete `ModelFamily::*` variants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelCapabilities {
    /// Whether adaptive dynamic-K speculative decoding (`--spec-dynamic`) is supported.
    pub supports_dynamic_k: bool,
    /// Whether GPU-resident step `N+1` decode CUDA Graph lookahead chaining is supported.
    pub supports_decode_lookahead: bool,
    /// Whether `StepInput.positions` must remain physical KV indices while M-RoPE offsets
    /// travel separately in `StepInput.rope_pos_deltas`.
    pub uses_physical_kv_positions: bool,
    /// Whether decode CUDA Graph replay remains valid when `StepInput.rope_pos_deltas` is non-empty.
    pub supports_decode_graph_with_rope_deltas: bool,
    /// Whether multi-node Pipeline Parallel (`pp_size > 1`) stage workers support this family.
    pub supports_pipeline_parallel: bool,
    /// Whether a pipeline stage of the family recounts its KV blocks from its own card once its
    /// weights are loaded (`PpStage::for_loaded_stage`) and runs with at most that many; the
    /// other families run the plan's block count unchanged.
    pub pp_stage_recounts_kv: bool,
    /// Whether this family maintains non-GDN recurrent prefix state (e.g. SConv), which prefix
    /// reuse can only restore from snapshot slots.
    pub has_non_gdn_recurrent_prefix_state: bool,
    /// Additional EOS token IDs required beyond `config.json` / `generation_config.json`.
    pub extra_eos_token_ids: &'static [i32],
    /// Whether raw/ChatML prompt text passed to `OnecatEngine::encode` must be translated
    /// into DeepSeek-V4.1's official BOS/role prompt format.
    pub uses_deepseek_prompt_format: bool,
    /// Optional literal BOS token string that must prefix raw completion/bench prompts
    /// when not already present (e.g. `"<bos>"` for Gemma 4).
    pub bos_prefix: Option<&'static str>,
    /// KV codec this family always stores because its rank runner has a fixed KV layout, so
    /// `--kv-codec` cannot select another one (`None` when the requested codec is honored).
    pub fixed_kv_codec: Option<KvCodecKind>,
    /// Whether the family's rank runner implements the L2 pinned-host HiCache KV block (and
    /// recurrent-state) DMA paths that `--hicache-gb` budgets.
    pub supports_l2_hicache: bool,
    /// Whether the family supports decoupled L2 CPU pinned prefix-state offload (`HostStateSlab`).
    pub supports_l2_state_offload: bool,
    /// Whether that state tier exists only when `--hicache-gb` asks for it, with the budget counted
    /// over all ranks of the pipeline. Without a request there is no tier; the drafter windows of
    /// the snapshots on the cards take host RAM all the same (`requested_state_pool`).
    pub l2_state_on_request: bool,
    /// Whether the rank runner only gathers rows from the token embedding (no GEMM, copy or tied
    /// LM head reads it), so the table may sit in host RAM and be read over UVA (`--embed-on-host`).
    pub supports_host_embedding: bool,
    /// Smallest per-row transport scale of the SwiGLU output of the family's DFlash2 drafter (the
    /// `mlp_down_row_scale_floor` of its `DFlash2HostConfig`). The drafter carries the `down_proj`
    /// output in FP16 as `actual / scale`; a floor of 1 is the plain value.
    pub dflash2_mlp_down_row_scale_floor: f32,
    /// Whether requests with an adapter draft too: the rounds of the family check drafts through it.
    pub drafts_with_adapters: bool,
}

impl ModelFamily {
    /// Returns the static declarative execution capabilities for this model family.
    #[inline]
    pub const fn capabilities(self) -> ModelCapabilities {
        match self {
            Self::Qwen35Dense => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: None,
                supports_l2_hicache: true,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::Gemma4 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: Some("<bos>"),
                fixed_kv_codec: None,
                supports_l2_hicache: true,
                supports_l2_state_offload: false,
                l2_state_on_request: false,
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::Qwen4Moe => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: true,
                supports_decode_graph_with_rope_deltas: false,
                supports_pipeline_parallel: false,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: None,
                supports_l2_hicache: true,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::DeepseekV41 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: true,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: DEEPSEEK_EXTRA_EOS,
                uses_deepseek_prompt_format: true,
                bos_prefix: None,
                // MLA compressed KV is always stored INT8 (`flash_v100_mla_dcp_int8_sm70`).
                fixed_kv_codec: Some(KvCodecKind::Int8PerTokenHead),
                supports_l2_hicache: false,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                supports_host_embedding: true,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::GlmLoop => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: true,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: GLM_LOOP_EXTRA_EOS,
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: Some(KvCodecKind::Int8PerTokenHead),
                supports_l2_hicache: false,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                // Its loader does not take host-resident tensors.
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::Inkling2 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                fixed_kv_codec: None,
                supports_l2_hicache: true,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::Mistral5 => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                pp_stage_recounts_kv: false,
                has_non_gdn_recurrent_prefix_state: false,
                extra_eos_token_ids: MISTRAL5_EXTRA_EOS,
                uses_deepseek_prompt_format: false,
                bos_prefix: Some("<s>"),
                fixed_kv_codec: None,
                supports_l2_hicache: true,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: false,
            },
            Self::MuseGlimmer => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: true,
                uses_physical_kv_positions: false,
                supports_decode_graph_with_rope_deltas: true,
                supports_pipeline_parallel: false,
                pp_stage_recounts_kv: false,
                // Its sliding layers keep a ring of their last window (`SwaRingManager`), so a
                // prefix hit also needs that tail restored from a snapshot slot.
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: MUSE_GLIMMER_EXTRA_EOS,
                uses_deepseek_prompt_format: false,
                bos_prefix: Some("<|begin_of_text|>"),
                fixed_kv_codec: None,
                supports_l2_hicache: true,
                supports_l2_state_offload: true,
                l2_state_on_request: false,
                supports_host_embedding: false,
                dflash2_mlp_down_row_scale_floor: 1.0,
                drafts_with_adapters: true,
            },
            Self::Glm5Next => ModelCapabilities {
                supports_dynamic_k: true,
                supports_decode_lookahead: false,
                uses_physical_kv_positions: false,
                // NoPE MLA and KDA: positions never enter the attention, no rope deltas exist.
                supports_decode_graph_with_rope_deltas: false,
                supports_pipeline_parallel: true,
                pp_stage_recounts_kv: true,
                // KDA recurrent state and the indexer's pooled keys are not GDN snapshots.
                has_non_gdn_recurrent_prefix_state: true,
                extra_eos_token_ids: &[],
                uses_deepseek_prompt_format: false,
                bos_prefix: None,
                // The latent rows and the indexer's pooled keys are stored INT8, one FP32 scale per
                // 64 values.
                fixed_kv_codec: Some(KvCodecKind::Int8PerTokenHead),
                supports_l2_hicache: false,
                supports_l2_state_offload: true,
                l2_state_on_request: true,
                // The first stage only gathers rows (`embedding_lookup_fp16`); no GEMM or head reads it.
                supports_host_embedding: true,
                // Layer 0 writes massive activations: the `down_proj` output reaches 5e4 at a row
                // scale of 1 (and 2.3e5 with a window cut) while FP16 ends at 65504. 16 leaves that
                // headroom.
                dflash2_mlp_down_row_scale_floor: 16.0,
                drafts_with_adapters: false,
            },
        }
    }

    #[inline]
    pub const fn supports_dynamic_k(self) -> bool {
        self.capabilities().supports_dynamic_k
    }

    #[inline]
    pub const fn supports_decode_lookahead(self) -> bool {
        self.capabilities().supports_decode_lookahead
    }

    #[inline]
    pub const fn uses_physical_kv_positions(self) -> bool {
        self.capabilities().uses_physical_kv_positions
    }

    #[inline]
    pub const fn supports_decode_graph_with_rope_deltas(self) -> bool {
        self.capabilities().supports_decode_graph_with_rope_deltas
    }

    #[inline]
    pub const fn supports_pipeline_parallel(self) -> bool {
        self.capabilities().supports_pipeline_parallel
    }

    /// Whether this family runs a looped PP4 topology requiring a Stage-2 -> Stage-1 return link.
    #[inline]
    pub const fn uses_looped_pp(self) -> bool {
        matches!(self, Self::GlmLoop)
    }

    /// Number of inter-stage 2-rank IB NCCL links required for `pp_size` pipeline stages.
    #[inline]
    pub const fn pp_link_count(self, pp_size: usize) -> usize {
        if self.uses_looped_pp() && pp_size >= 4 {
            pp_size
        } else {
            pp_size.saturating_sub(1)
        }
    }

    #[inline]
    /// Whether the prefix state is only a sliding-window tail that can still be copied after the
    /// step that wrote it, so a finished answer can become a prefix checkpoint.
    pub const fn snapshots_window_at_request_end(self) -> bool {
        matches!(self, Self::MuseGlimmer | Self::GlmLoop)
    }

    /// How many tokens a prompt pass may run past a prefix checkpoint whose recurrent state it saves
    /// on the way through. 0: the family saves only at the end of a pass, so a checkpoint cuts it.
    pub fn max_rows_after_saved_state(self, accel: Option<&AccelerationProfile>) -> usize {
        match self {
            Self::Mistral5 => usize::MAX,
            // A native MTP drafter has no window of its own to save.
            Self::Qwen4Moe if self.uses_shifted_mtp_prefix(accel) => usize::MAX,
            // The DFlash2 window is saved after the pass, from a ring with at least two 16-token
            // blocks to spare: `dflash2_ring_pages`.
            Self::Qwen4Moe => 32,
            _ => 0,
        }
    }

    pub const fn has_non_gdn_recurrent_prefix_state(self) -> bool {
        self.capabilities().has_non_gdn_recurrent_prefix_state
    }

    #[inline]
    pub const fn dflash2_mlp_down_row_scale_floor(self) -> f32 {
        self.capabilities().dflash2_mlp_down_row_scale_floor
    }

    #[inline]
    pub const fn extra_eos_token_ids(self) -> &'static [i32] {
        self.capabilities().extra_eos_token_ids
    }

    /// KV codec this family always stores, when `--kv-codec` cannot change its KV layout.
    #[inline]
    pub const fn fixed_kv_codec(self) -> Option<KvCodecKind> {
        self.capabilities().fixed_kv_codec
    }

    /// Whether to key hybrid prefixes by the next token and snapshot after MTP prefill.
    /// Qwen4's standalone MTP uses shifted-token KV and recurrent QSA state on target block IDs.
    pub fn uses_shifted_mtp_prefix(self, accel: Option<&AccelerationProfile>) -> bool {
        matches!(self, Self::Qwen4Moe)
            && accel.is_some_and(|a| {
                a.spec.active && a.spec.policy == SpecAccelPolicy::MtpAutoregressive
            })
    }

    /// Whether a requested `--hicache-gb` budget can take effect for this family.
    #[inline]
    pub const fn supports_l2_hicache(self) -> bool {
        self.capabilities().supports_l2_hicache
    }

    /// Whether the family supports decoupled L2 CPU pinned prefix-state offload (`HostStateSlab`).
    #[inline]
    pub const fn supports_l2_state_offload(self) -> bool {
        self.capabilities().supports_l2_state_offload
    }

    /// Resolves the KV codec this family will actually store for a requested `--kv-codec`.
    ///
    /// A family with a fixed KV layout rejects every codec it cannot store instead of silently
    /// ignoring the flag. The CLI default `fp16` cannot be told apart from an explicit
    /// `--kv-codec fp16`, so it is accepted as "no preference" and reported as the fixed layout.
    /// Every other family keeps the request as-is; its codec support is checked by the planner.
    pub fn resolve_kv_codec(self, requested: KvCodecKind) -> Result<KvCodecKind> {
        match self.fixed_kv_codec() {
            Some(fixed) if requested != KvCodecKind::Fp16 && requested != fixed => bail!(
                "{} stores a fixed {} KV cache, so it does not support --kv-codec {} \
                 (omit --kv-codec or pass --kv-codec {})",
                self.as_str(),
                fixed.as_str(),
                requested.as_str(),
                fixed.as_str()
            ),
            Some(fixed) => Ok(fixed),
            None => Ok(requested),
        }
    }

    #[inline]
    pub const fn supports_host_embedding(self) -> bool {
        self.capabilities().supports_host_embedding
    }

    /// Resolves the L2 pinned-host HiCache budget (`--hicache-gb`) this family can actually use.
    ///
    /// Returns the effective budget plus the diagnostic to surface when a positive request is
    /// dropped because the family's rank runner has no host KV/GDN offload path.
    pub fn resolve_hicache_cpu_gb(self, requested_gb: f32) -> (f32, Option<String>) {
        if self.supports_l2_hicache() || requested_gb <= 0.0 {
            return (requested_gb, None);
        }
        (
            0.0,
            Some(format!(
                "L2 HiCache of KV blocks is not supported by {}, so --hicache-gb {requested_gb} \
                 {}",
                self.as_str(),
                if self.supports_l2_state_offload() {
                    "budgets only the host tier of the recurrent prefix state (nothing with \
                     --no-prefix-cache)"
                } else {
                    "is ignored (this family has no host offload path)"
                }
            )),
        )
    }

    /// Applies family-specific prompt formatting prior to tokenization when required.
    pub fn format_prompt(self, text: &str) -> Cow<'_, str> {
        let caps = self.capabilities();
        if caps.uses_deepseek_prompt_format {
            Cow::Owned(format_deepseek_v41_prompt(text))
        } else if let Some(bos) = caps.bos_prefix {
            if text.starts_with(bos) {
                Cow::Borrowed(text)
            } else {
                Cow::Owned(format!("{bos}{text}"))
            }
        } else {
            Cow::Borrowed(text)
        }
    }
}

impl ModelConfig {
    /// Declarative semantic classification of this model's non-KV prefix state.
    #[inline]
    pub fn prefix_state_kind(&self) -> PrefixStateKind {
        match self.family {
            ModelFamily::Gemma4 => PrefixStateKind::None,
            ModelFamily::Qwen35Dense | ModelFamily::Qwen4Moe | ModelFamily::Mistral5 => {
                if self.num_gdn_layers() > 0 {
                    PrefixStateKind::Recurrent
                } else {
                    PrefixStateKind::None
                }
            }
            // GLM-5.3: the state of the KDA layers.
            ModelFamily::DeepseekV41 | ModelFamily::GlmLoop | ModelFamily::Glm5Next => {
                PrefixStateKind::Recurrent
            }
            ModelFamily::MuseGlimmer => PrefixStateKind::SlidingWindow,
            ModelFamily::Inkling2 => PrefixStateKind::HybridRecurrentAndSwa,
        }
    }

    /// Resolves `--embed-on-host` for this model on a `pp_size`-stage pipeline.
    ///
    /// Returns whether the first stage's token embedding sits in host RAM, plus the reason when a
    /// request cannot take effect. A family whose runner reads the table in ways other than a row
    /// gather is an error (the request cannot be honored). A tied head on a single stage needs the
    /// table in VRAM every step, so it stays there and the reason is reported.
    pub fn resolve_embed_on_host(
        &self,
        requested: bool,
        pp_size: usize,
    ) -> Result<(bool, Option<String>)> {
        if !requested {
            return Ok((false, None));
        }
        if !self.family.supports_host_embedding() {
            bail!(
                "--embed-on-host is not enabled for the {} family",
                self.family.as_str()
            );
        }
        if self.tie_word_embeddings && pp_size <= 1 {
            return Ok((
                false,
                Some(
                    "the embedding stays in VRAM: the LM head is tied to it and reads it every step"
                        .to_string(),
                ),
            ));
        }
        Ok((true, None))
    }

    /// Returns `true` when this model keeps per-sequence state outside the KV blocks (GDN
    /// linear-attention layers or family-declared non-GDN state such as SConv), so a reused prefix
    /// must restore that state from a snapshot slot. This holds whatever the snapshot slot count.
    #[inline]
    pub fn has_recurrent_prefix_state(&self) -> bool {
        self.num_gdn_layers() > 0 || self.family.has_non_gdn_recurrent_prefix_state()
    }
}

/// Translates `onecat-serve`'s Qwen ChatML wrapper (or raw prompt) into DeepSeek-V4.1's exact
/// official chat template (`thinking=False` so concise direct answers fit within 128 tokens).
fn format_deepseek_v41_prompt(text: &str) -> String {
    const BOS: &str = "<｜begin▁of▁sentence｜>";
    const EOS: &str = "<｜end▁of▁sentence｜>";
    const SYS: &str = "<｜System｜>";
    const USR: &str = "<｜User｜>";
    const AST: &str = "<｜Assistant｜>";
    const IM_START: &str = "<|im_start|>";
    const IM_END: &str = "<|im_end|>";

    if !text.starts_with(IM_START) {
        if text.starts_with(BOS) {
            return text.to_string();
        }
        return format!("{BOS}{text}");
    }

    let mut out = String::with_capacity(text.len() + 64);
    out.push_str(BOS);
    let mut rest = text;
    let mut ended_with_gen_prompt = false;
    while let Some(after_start) = rest.strip_prefix(IM_START) {
        if let Some(nl) = after_start.find('\n') {
            let role = after_start[..nl].trim();
            let after_role = &after_start[nl + 1..];
            if let Some(end_idx) = after_role.find(IM_END) {
                let content = &after_role[..end_idx];
                match role {
                    "system" => {
                        out.push_str(SYS);
                        out.push_str(content);
                    }
                    "user" => {
                        out.push_str(USR);
                        out.push_str(content);
                    }
                    "assistant" => {
                        out.push_str(AST);
                        out.push_str("</think>");
                        out.push_str(content);
                        out.push_str(EOS);
                    }
                    _ => {
                        out.push_str(USR);
                        out.push_str(content);
                    }
                }
                rest = &after_role[end_idx + IM_END.len()..];
                if let Some(stripped) = rest.strip_prefix('\n') {
                    rest = stripped;
                }
            } else {
                if role == "assistant" {
                    out.push_str(AST);
                    out.push_str("</think>");
                    ended_with_gen_prompt = true;
                }
                break;
            }
        } else {
            break;
        }
    }
    if !ended_with_gen_prompt {
        out.push_str(AST);
        out.push_str("</think>");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the GLM drafter's SwiGLU output outgrows FP16 at a row scale of 1; every other family
    /// keeps the plain value.
    #[test]
    fn only_the_glm_drafter_takes_a_row_scale_floor() {
        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Gemma4,
            ModelFamily::Qwen4Moe,
            ModelFamily::DeepseekV41,
            ModelFamily::GlmLoop,
            ModelFamily::Inkling2,
            ModelFamily::Mistral5,
            ModelFamily::MuseGlimmer,
        ] {
            assert_eq!(family.dflash2_mlp_down_row_scale_floor(), 1.0, "{family:?}");
        }
        assert_eq!(
            ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
            16.0
        );
    }

    #[test]
    fn model_family_capabilities_matrix() {
        let q35 = ModelFamily::Qwen35Dense.capabilities();
        assert!(q35.supports_dynamic_k);
        assert!(q35.supports_decode_lookahead);
        assert!(!q35.uses_physical_kv_positions);
        assert!(q35.supports_decode_graph_with_rope_deltas);
        assert!(!q35.supports_pipeline_parallel);
        assert!(!q35.has_non_gdn_recurrent_prefix_state);
        assert!(q35.extra_eos_token_ids.is_empty());
        assert!(!q35.uses_deepseek_prompt_format);

        let q4 = ModelFamily::Qwen4Moe.capabilities();
        assert!(q4.supports_dynamic_k);
        assert!(!q4.supports_decode_lookahead);
        assert!(q4.uses_physical_kv_positions);
        assert!(!q4.supports_decode_graph_with_rope_deltas);
        assert!(!q4.supports_pipeline_parallel);

        let dsv = ModelFamily::DeepseekV41.capabilities();
        assert!(dsv.supports_dynamic_k);
        assert!(!dsv.supports_decode_lookahead);
        assert!(dsv.supports_pipeline_parallel);
        assert_eq!(dsv.extra_eos_token_ids, &[1, 128805]);
        assert!(dsv.uses_deepseek_prompt_format);
        assert_eq!(dsv.fixed_kv_codec, Some(KvCodecKind::Int8PerTokenHead));
        assert!(!dsv.supports_l2_hicache);

        let ink = ModelFamily::Inkling2.capabilities();
        assert!(ink.supports_decode_lookahead);
        assert!(ink.has_non_gdn_recurrent_prefix_state);

        let g4 = ModelFamily::Gemma4.capabilities();
        assert!(g4.supports_decode_lookahead);
        assert!(!g4.uses_physical_kv_positions);
        assert!(g4.supports_decode_graph_with_rope_deltas);

        let m5 = ModelFamily::Mistral5.capabilities();
        assert!(m5.supports_dynamic_k);
        assert!(m5.supports_decode_lookahead);
        assert!(!m5.uses_physical_kv_positions);
        assert!(m5.supports_decode_graph_with_rope_deltas);
        assert!(!m5.supports_pipeline_parallel);
        assert_eq!(m5.extra_eos_token_ids, &[2]);
        assert_eq!(m5.bos_prefix, Some("<s>"));
        assert!(m5.supports_l2_hicache);

        // Only the fixed-layout MLA family cannot select its KV codec or offload KV to host L2.
        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Gemma4,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::Mistral5,
        ] {
            assert_eq!(family.fixed_kv_codec(), None);
            assert!(family.supports_l2_hicache());
        }
    }

    #[test]
    fn fixed_kv_codec_family_rejects_unstorable_codecs_and_reports_the_fixed_one() {
        let dsv = ModelFamily::DeepseekV41;
        // The CLI default is a no-op on a fixed-layout family and is reported as what it stores.
        assert_eq!(
            dsv.resolve_kv_codec(KvCodecKind::Fp16).unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(
            dsv.resolve_kv_codec(KvCodecKind::Int8PerTokenHead).unwrap(),
            KvCodecKind::Int8PerTokenHead
        );

        let fp8_err = dsv
            .resolve_kv_codec(KvCodecKind::Fp8E4m3)
            .unwrap_err()
            .to_string();
        assert!(
            fp8_err.contains("deepseek_v41 stores a fixed int8_per_token_head KV cache"),
            "got: {fp8_err}"
        );
        assert!(fp8_err.contains("--kv-codec fp8_e4m3"), "got: {fp8_err}");
        assert!(fp8_err.contains("omit --kv-codec"), "got: {fp8_err}");
        assert!(dsv.resolve_kv_codec(KvCodecKind::Nvfp4Planar).is_err());

        // Every other family passes the request through untouched; the planner validates
        // its own codec support (e.g. Qwen4Moe rejecting nvfp4).
        let selectable = [
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::Gemma4,
            ModelFamily::Mistral5,
        ];
        let codecs = [
            KvCodecKind::Fp16,
            KvCodecKind::Int8PerTokenHead,
            KvCodecKind::Fp8E4m3,
            KvCodecKind::Nvfp4Planar,
        ];
        for family in selectable {
            for codec in codecs {
                assert_eq!(family.resolve_kv_codec(codec).unwrap(), codec);
            }
        }
    }

    #[test]
    fn hicache_budget_is_dropped_with_a_diagnostic_only_without_host_offload() {
        // A family that offloads only its recurrent state says what the budget still does.
        let (gb, note) = ModelFamily::DeepseekV41.resolve_hicache_cpu_gb(64.0);
        assert_eq!(gb, 0.0);
        let note = note.expect("a dropped --hicache-gb budget must be diagnosed");
        assert!(
            note.contains("L2 HiCache of KV blocks is not supported by deepseek_v41"),
            "got: {note}"
        );
        assert!(
            note.contains("budgets only the host tier of the recurrent prefix state"),
            "got: {note}"
        );
        assert!(!note.contains("ignored"), "got: {note}");

        // A disabled request is not a dropped one.
        assert_eq!(
            ModelFamily::DeepseekV41.resolve_hicache_cpu_gb(0.0),
            (0.0, None)
        );

        // Families with a host offload path keep the requested budget untouched.
        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::Gemma4,
            ModelFamily::Mistral5,
        ] {
            assert_eq!(family.resolve_hicache_cpu_gb(2.5), (2.5, None));
        }
    }

    #[test]
    fn only_glm_keeps_its_state_tier_on_request() {
        let glm = ModelFamily::Glm5Next.capabilities();
        assert!(glm.supports_l2_state_offload && glm.l2_state_on_request);
        assert!(!ModelFamily::DeepseekV41.capabilities().l2_state_on_request);
    }

    #[test]
    fn format_prompt_borrows_non_deepseek_and_translates_deepseek() {
        let raw = "Hello world";
        assert!(matches!(
            ModelFamily::Qwen35Dense.format_prompt(raw),
            Cow::Borrowed("Hello world")
        ));
        let ds_raw = ModelFamily::DeepseekV41.format_prompt(raw);
        assert_eq!(ds_raw.as_ref(), "<｜begin▁of▁sentence｜>Hello world");

        let chatml = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        let ds_chat = ModelFamily::DeepseekV41.format_prompt(chatml);
        assert_eq!(
            ds_chat.as_ref(),
            "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>"
        );

        let g4_raw = ModelFamily::Gemma4.format_prompt(raw);
        assert_eq!(g4_raw.as_ref(), "<bos>Hello world");
        assert!(matches!(
            ModelFamily::Gemma4.format_prompt("<bos>Hello world"),
            Cow::Borrowed("<bos>Hello world")
        ));

        let m5_raw = ModelFamily::Mistral5.format_prompt(raw);
        assert_eq!(m5_raw.as_ref(), "<s>Hello world");
        assert!(matches!(
            ModelFamily::Mistral5.format_prompt("<s>Hello world"),
            Cow::Borrowed("<s>Hello world")
        ));
    }
}
