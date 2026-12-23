// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Bytes of the GLM-5.3 (Glm5Next) weights in a `.1cw` pack, tensor by tensor.
//
// The one formula of the pack's tensor list: `onecat-weights/src/pack_glm5*.rs` writes exactly
// these tensors (same names, shapes, dtypes and layouts), and a cross-crate test compares every
// tensor size and the arena size with what the packer wrote. Each tensor is sized in its own
// format (`LinearFormat`, from the checkpoint's `quantized_layers`); the writer aligns every
// tensor to `ONECW_TENSOR_ALIGN` bytes in the arena.
//
// Sizes are those of ONE rank of a tensor-parallel stage: every tensor names its `TpSplit`
// (`tp_split.rs`) and is sized from the slice a rank holds; width 1 is the whole tensor.
//
// Packed formats of one layer:
//   - experts (NVFP4): `weight_packed` 0.5 B per value, `weight_scale` in `GLM_EXPERT_SCALES`
//     (six-bit planes: `rows * (1 + 3 * groups / 4)` B per expert, a quarter below the FP8 raster
//     of 1 B per 16 values), `weight_scale_2` FP32 per expert;
//   - MXFP8 linears: FP8 weight 1 B per value, E8M0 scale byte per 1 x 32 values;
//   - block-128 FP8 linears: FP8 weight 1 B per value, FP32 scale per 128 x 128 values;
//   - everything else (indexer projections, `kv_b_proj` halves, `mlp.gate`, `in_proj_bfg_a`,
//     `f_b` / `g_b`, mHC `*_fn`, norms, convolutions, embedding): FP16, 2 B per value;
//   - small vectors (`*_base`, `*_scale`, `A_log`, `dt_bias`, `e_score_correction_bias`): FP32.

use anyhow::{Result, anyhow, bail};

use crate::glm_scratch::{GLM_HC_MIX_COLS, GLM_HC_SCALES, GLM_HC_STREAMS, GLM_KDA_GATE_RANK};
use crate::glm_tp::GlmTpDims;
use crate::model_config::{LayerKind, ModelConfig};
use crate::nvfp4_scales::GLM_EXPERT_SCALES;
use crate::plan::EMBED_TOKENS_TENSOR;
use crate::pp_stages::StageShare;
use crate::quantized_layers::{
    FP8_BLOCK, LM_HEAD_MODULE, LinearFormat, MXFP8_BLOCK_K, TEXT_MODEL_PREFIX,
};
use crate::stage_layout::StageLayout;
use crate::tp_split::TpSplit;

/// Alignment of every tensor in the `.1cw` arena, in bytes (the writer pads each tensor to it).
pub const ONECW_TENSOR_ALIGN: u64 = 256;

/// Values per NVFP4 scale (`group_size` 16).
const NVFP4_GROUP: usize = 16;

/// One tensor of the pack: its canonical name, the bytes one rank holds of it before alignment, and
/// how the cards of a stage divide it (a packed FP8 tensor and its scale tensor share the split).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmPackedTensor {
    pub name: String,
    pub nbytes: u64,
    pub split: TpSplit,
}

/// Arena bytes of `tensors`: every tensor padded to `ONECW_TENSOR_ALIGN`.
pub fn glm_arena_bytes(tensors: &[GlmPackedTensor]) -> u64 {
    tensors
        .iter()
        .map(|t| t.nbytes.next_multiple_of(ONECW_TENSOR_ALIGN))
        .sum()
}

/// Tensor list under construction for one layer (or the embedding / head).
struct Tensors<'a> {
    cfg: &'a ModelConfig,
    /// Cards of the stage the tensors are sized for.
    width: usize,
    /// Canonical prefix, `layers.<i>` (empty outside the decoder layers).
    canon: String,
    /// Source module prefix in the checkpoint, `model.language_model.layers.<i>`.
    source: String,
    out: Vec<GlmPackedTensor>,
}

impl<'a> Tensors<'a> {
    fn layer(cfg: &'a ModelConfig, tp: &GlmTpDims, layer: usize) -> Self {
        Self {
            cfg,
            width: tp.width,
            canon: format!("layers.{layer}"),
            source: format!("{TEXT_MODEL_PREFIX}.layers.{layer}"),
            out: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, nbytes: usize, split: TpSplit) {
        let name = if self.canon.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.canon)
        };
        self.out.push(GlmPackedTensor {
            name,
            nbytes: nbytes as u64,
            split,
        });
    }

    /// The `[rows, cols]` slice one rank holds of tensor `name`; a tensor `split` cannot divide is
    /// an error naming it.
    fn local(
        &self,
        name: &str,
        split: TpSplit,
        rows: usize,
        cols: usize,
    ) -> Result<(usize, usize)> {
        split
            .local_shape(rows, cols, self.width)
            .map_err(|err| anyhow!("'{name}' of {}: {err}", self.canon))
    }

    /// A replicated FP16 vector (norms, biases, mHC mixes).
    fn fp16(&mut self, name: &str, values: usize) {
        self.push(name, values * 2, TpSplit::Replicated);
    }

    /// A replicated FP32 vector.
    fn fp32(&mut self, name: &str, values: usize) {
        self.push(name, values * 4, TpSplit::Replicated);
    }

    /// An FP16 tensor `[rows, cols]` divided by `split`.
    fn fp16_split(&mut self, name: &str, rows: usize, cols: usize, split: TpSplit) -> Result<()> {
        let (rows, cols) = self.local(name, split, rows, cols)?;
        self.push(name, rows * cols * 2, split);
        Ok(())
    }

    /// An FP32 vector of `len` values divided by `split`.
    fn fp32_split(&mut self, name: &str, len: usize, split: TpSplit) -> Result<()> {
        let (len, _) = self.local(name, split, len, 1)?;
        self.push(name, len * 4, split);
        Ok(())
    }

    /// Format the checkpoint lists for `module` (a suffix below this layer's source prefix).
    fn format_of(&self, module: &str) -> LinearFormat {
        let source = if self.source.is_empty() {
            module.to_string()
        } else {
            format!("{}.{module}", self.source)
        };
        self.cfg.quantized_layers.format_of(&source)
    }

    /// Fails unless the checkpoint leaves `module` unquantized: the packer writes it as FP16.
    fn require_fp16(&self, module: &str) -> Result<()> {
        let format = self.format_of(module);
        if format != LinearFormat::Fp16 {
            bail!(
                "'{module}' of {}: the packer writes it as FP16 but the checkpoint lists {format:?}",
                self.canon
            );
        }
        Ok(())
    }

    /// A replicated projection the packer keeps as a plain FP16 tensor.
    fn fp16_linear(&mut self, module: &str, name: &str, values: usize) -> Result<()> {
        self.require_fp16(module)?;
        self.fp16(name, values);
        Ok(())
    }

    /// An FP8 linear `[n, k]` named `name`, stacked from the checkpoint modules `parts` (all in
    /// the same format, as the packer requires): weight and `weight_scale_inv` (an E8M0 byte per
    /// MXFP8 block, an FP32 per block-128 block), sized for the slice `split` leaves a rank. The
    /// slice must tile the scale blocks: a rank's rows and columns are whole multiples of them.
    fn fp8_linear(
        &mut self,
        name: &str,
        parts: &[&str],
        n: usize,
        k: usize,
        split: TpSplit,
    ) -> Result<()> {
        let (n, k) = self.local(name, split, n, k)?;
        let format = self.format_of(parts[0]);
        if let Some(other) = parts.iter().find(|part| self.format_of(part) != format) {
            bail!(
                "'{}' and '{other}' of {} are stacked into '{name}' but have different formats",
                parts[0],
                self.canon
            );
        }
        let scale_bytes = match format {
            LinearFormat::Mxfp8 if k.is_multiple_of(MXFP8_BLOCK_K) => n * (k / MXFP8_BLOCK_K),
            LinearFormat::Fp8Block128
                if n.is_multiple_of(FP8_BLOCK) && k.is_multiple_of(FP8_BLOCK) =>
            {
                (n / FP8_BLOCK) * (k / FP8_BLOCK) * 4
            }
            _ => bail!(
                "'{}' of {}: {format:?} cannot hold a [{n}, {k}] FP8 weight (needs MXFP8 with K a \
                 multiple of {MXFP8_BLOCK_K} or block-128 FP8 with both dimensions a multiple of {FP8_BLOCK})",
                parts[0],
                self.canon
            ),
        };
        self.push(&format!("{name}.weight"), n * k, split);
        self.push(&format!("{name}.weight_scale_inv"), scale_bytes, split);
        Ok(())
    }

    fn kda(&mut self) -> Result<()> {
        let cfg = self.cfg;
        let heads = cfg.linear_num_value_heads;
        let inner = heads * cfg.linear_value_head_dim;
        let h = cfg.hidden_size;
        // Heads divide the rows of q, k, v and the columns of o; the low-rank gate branches are
        // small and every rank keeps them whole.
        self.fp8_linear(
            "self_attn.in_proj_qkv",
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            3 * inner,
            h,
            TpSplit::Rows,
        )?;
        self.fp8_linear(
            "self_attn.o_proj",
            &["self_attn.o_proj"],
            h,
            inner,
            TpSplit::Cols,
        )?;
        // b, f_a and g_a stacked into one FP16 projection: b has a row per head.
        let bfg_rows = heads + 2 * GLM_KDA_GATE_RANK;
        for module in ["b_proj", "f_a_proj", "g_a_proj"] {
            self.require_fp16(&format!("self_attn.{module}"))?;
        }
        self.fp16_split(
            "self_attn.in_proj_bfg_a.weight",
            bfg_rows,
            h,
            TpSplit::RowsThenReplicated {
                replicated_rows: 2 * GLM_KDA_GATE_RANK,
            },
        )?;
        self.fp16_split(
            "self_attn.qkv_conv1d.weight",
            3 * inner,
            cfg.linear_conv_kernel_dim,
            TpSplit::Rows,
        )?;
        for module in ["f_b_proj", "g_b_proj"] {
            self.require_fp16(&format!("self_attn.{module}"))?;
            self.fp16_split(
                &format!("self_attn.{module}.weight"),
                inner,
                GLM_KDA_GATE_RANK,
                TpSplit::Rows,
            )?;
        }
        self.fp16("self_attn.o_norm.weight", cfg.linear_value_head_dim);
        self.fp32_split("self_attn.A_log", heads, TpSplit::Rows)?;
        self.fp32_split("self_attn.dt_bias", inner, TpSplit::Rows)?;
        Ok(())
    }

    fn mla(&mut self) -> Result<()> {
        let cfg = self.cfg;
        let (h, heads) = (cfg.hidden_size, cfg.num_attention_heads);
        let (qr, latent) = (cfg.mla_q_lora_rank, cfg.mla_kv_lora_rank);
        let (nope, v) = (cfg.mla_qk_nope_head_dim, cfg.mla_v_head_dim);
        let (ih, id) = (cfg.index_n_heads, cfg.index_head_dim);
        // Heads divide q_b (rows) and o (columns); the low-rank q_a and the latent projection
        // feed every head and stay whole on every rank.
        for (module, n, k, split) in [
            ("q_a_proj", qr, h, TpSplit::Replicated),
            ("q_b_proj", heads * nope, qr, TpSplit::Rows),
            ("kv_a_proj_with_mqa", latent, h, TpSplit::Replicated),
            ("o_proj", h, heads * v, TpSplit::Cols),
        ] {
            let module_path = format!("self_attn.{module}");
            self.fp8_linear(&module_path, &[&module_path], n, k, split)?;
        }
        self.fp16("self_attn.q_a_layernorm.weight", qr);
        self.fp16("self_attn.kv_a_layernorm.weight", latent);
        self.fp16(
            "self_attn.indexer.index_kpool_compress_ape",
            cfg.index_kpool * id,
        );
        self.fp16("self_attn.indexer.index_kpool_compress_gate", id * h);
        self.fp16("self_attn.indexer.k_norm.weight", id);
        self.fp16("self_attn.indexer.k_norm.bias", id);
        for (module, values) in [
            ("weights_proj", ih * h),
            ("wk", id * h),
            ("wq_b", ih * id * qr),
        ] {
            self.fp16_linear(
                &format!("self_attn.indexer.{module}"),
                &format!("self_attn.indexer.{module}.weight"),
                values,
            )?;
        }
        // `kv_b_proj` is split into the absorbed up-projections `uk` and `uv`, both FP16.
        self.require_fp16("self_attn.kv_b_proj")?;
        self.fp16_split(
            "self_attn.kv_b_proj_uk.weight",
            heads * nope,
            latent,
            TpSplit::Rows,
        )?;
        self.fp16_split(
            "self_attn.kv_b_proj_uv.weight",
            heads * latent,
            v,
            TpSplit::Rows,
        )?;
        Ok(())
    }

    /// Gated MLP at `mlp` (`mlp` or `mlp.shared_experts`): `gate_up_proj` stacked from the gate
    /// and up projections, and `down_proj`.
    fn gated_mlp(&mut self, mlp: &str, inter: usize) -> Result<()> {
        let h = self.cfg.hidden_size;
        self.fp8_linear(
            &format!("{mlp}.gate_up_proj"),
            &[&format!("{mlp}.gate_proj"), &format!("{mlp}.up_proj")],
            2 * inter,
            h,
            TpSplit::Rows,
        )?;
        let down = format!("{mlp}.down_proj");
        self.fp8_linear(&down, &[&down], h, inter, TpSplit::Cols)
    }

    fn dense_mlp(&mut self) -> Result<()> {
        self.gated_mlp("mlp", self.cfg.intermediate_size)
    }

    /// Shared expert, router and the routed NVFP4 experts.
    fn moe_mlp(&mut self) -> Result<()> {
        let cfg = self.cfg;
        let (h, experts, inter) = (cfg.hidden_size, cfg.num_experts, cfg.moe_intermediate_size);
        self.gated_mlp("mlp.shared_experts", cfg.shared_expert_intermediate_size)?;
        self.fp16_linear("mlp.gate", "mlp.gate.weight", experts * h)?;
        self.fp32("mlp.gate.e_score_correction_bias", experts);
        let format = self.format_of("mlp.experts");
        if format != LinearFormat::Nvfp4 {
            bail!(
                "'mlp.experts' of {}: the packer reads NVFP4 experts but the checkpoint lists {format:?}",
                self.canon
            );
        }
        if !h.is_multiple_of(NVFP4_GROUP) || !inter.is_multiple_of(NVFP4_GROUP) {
            bail!(
                "NVFP4 experts need hidden size ({h}) and expert width ({inter}) divisible by {NVFP4_GROUP}"
            );
        }
        for name in EXPERT_MATRICES {
            let (rows, cols, split) = expert_matrix(cfg, name);
            let (rows, cols) = self.local(&format!("mlp.experts.{name}"), split, rows, cols)?;
            if !cols.is_multiple_of(NVFP4_GROUP) {
                bail!(
                    "'mlp.experts.{name}' of {}: a rank's {cols} columns are no whole NVFP4 scale groups of {NVFP4_GROUP}",
                    self.canon
                );
            }
            self.push(
                &format!("mlp.experts.{name}.weight_packed"),
                experts * rows * (cols / 2),
                split,
            );
            self.push(
                &format!("mlp.experts.{name}.weight_scale"),
                experts * GLM_EXPERT_SCALES.bytes_per_expert(rows, cols / NVFP4_GROUP)?,
                split,
            );
            self.fp32(&format!("mlp.experts.{name}.weight_scale_2"), experts);
        }
        Ok(())
    }
}

/// The two routed-expert matrices of an MoE layer, in the order the pack lists them.
const EXPERT_MATRICES: [&str; 2] = ["w13", "w2"];

/// `(rows, cols, split)` of the expert matrix `name`: w13 stacks gate and up (`2 * inter` rows of
/// `h` values, the intermediate width divided), w2 is `h` rows of `inter` (its columns divided).
fn expert_matrix(cfg: &ModelConfig, name: &str) -> (usize, usize, TpSplit) {
    let (h, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    match name {
        "w13" => (2 * inter, h, TpSplit::Rows),
        _ => (h, inter, TpSplit::Cols),
    }
}

/// `(experts, rows, groups)` of the scale tensor of expert matrix `name` (`"w13"` or `"w2"`) of the
/// whole model (one card): the `[E][N][G]` raster the planes encode, so a pack tensor can be
/// checked against it.
pub fn glm_expert_scale_shape(cfg: &ModelConfig, name: &str) -> Result<(usize, usize, usize)> {
    if !EXPERT_MATRICES.contains(&name) {
        bail!("GLM expert matrices are w13 and w2, not '{name}'");
    }
    let (rows, cols, _) = expert_matrix(cfg, name);
    Ok((cfg.num_experts, rows, cols / NVFP4_GROUP))
}

impl ModelConfig {
    /// Whether GLM decoder layer `layer` has a dense feed-forward block instead of routed experts,
    /// as `mlp_layer_types` lists it. The one rule of the weight sizes, the scratch sizes and the
    /// runner: a layer the list does not name (or a config without the list) is an error, never
    /// a guessed kind.
    pub fn glm_dense_mlp(&self, layer: usize) -> Result<bool> {
        let Some(&dense) = self.dense_mlp_layers.get(layer) else {
            bail!(
                "GLM layer {layer} is outside the {} layers mlp_layer_types lists",
                self.dense_mlp_layers.len()
            );
        };
        Ok(dense)
    }
}

/// The tensors `pack_glm5` writes for decoder layer `layer`, routed experts included, sized for
/// one rank of a stage of `tp.width` cards.
pub fn glm_layer_tensors(
    cfg: &ModelConfig,
    tp: &GlmTpDims,
    layer: usize,
) -> Result<Vec<GlmPackedTensor>> {
    let Some(&kind) = cfg.layer_types.get(layer) else {
        bail!(
            "GLM layer {layer} is out of range ({} layers)",
            cfg.layer_types.len()
        );
    };
    let h = cfg.hidden_size;
    let mut t = Tensors::layer(cfg, tp, layer);
    t.fp16("input_layernorm.weight", h);
    t.fp16("post_attention_layernorm.weight", h);
    for hc in ["hc_attn", "hc_ffn"] {
        t.fp16(&format!("{hc}_fn"), GLM_HC_MIX_COLS * GLM_HC_STREAMS * h);
        t.fp32(&format!("{hc}_base"), GLM_HC_MIX_COLS);
        t.fp32(&format!("{hc}_scale"), GLM_HC_SCALES);
    }
    match kind {
        LayerKind::KdaAttention => t.kda()?,
        LayerKind::MlaAttention => t.mla()?,
        other => bail!("layer {layer} is {other:?}, which GLM-5.3 does not have"),
    }
    if cfg.glm_dense_mlp(layer)? {
        t.dense_mlp()?;
    } else {
        t.moe_mlp()?;
    }
    Ok(t.out)
}

/// Name of the target's embedding table inside the drafter pack (`pack_glm5_drafter`): the
/// checkpoint's own `embed_tokens`, in FP16, for the drafter's anchor and mask rows.
pub const GLM5_DRAFTER_EMBEDDING: &str = "dflash2.target_embed_tokens.weight";

/// Directory name of the GLM drafter pack, inside the last stage's pack or beside the stage packs
/// (`locate_draft_dir` finds it there; `onecat pack` and the auto-pack write it there).
pub const GLM5_DRAFTER_SIDECAR: &str = "dflash2";

/// The token embedding `pack_glm5` writes on the first stage (FP16, `[vocab, hidden]`).
pub fn glm_embedding_tensor(cfg: &ModelConfig) -> GlmPackedTensor {
    GlmPackedTensor {
        name: EMBED_TOKENS_TENSOR.to_string(),
        nbytes: cfg.embedding_bytes(),
        split: TpSplit::Replicated,
    }
}

/// The final norm and the LM head `pack_glm5` writes on the last stage, sized for one rank of a
/// stage of `tp.width` cards. The packer always writes the head, whatever `tie_word_embeddings`
/// says. The head divides by vocabulary rows (`TpSplit::Rows`): every card of the stage reads a
/// slice of the vocabulary and the sampler merges the slices (`UnifiedLmHead` sharded), so the
/// 0.65 GB of the head are held once per stage, not once per card. The final norm is small and
/// every rank keeps it whole.
pub fn glm_head_tensors(cfg: &ModelConfig, tp: &GlmTpDims) -> Result<Vec<GlmPackedTensor>> {
    let mut t = Tensors {
        cfg,
        width: tp.width,
        canon: String::new(),
        source: String::new(),
        out: Vec::new(),
    };
    t.fp16("norm.weight", cfg.hidden_size);
    // `format_of` looks the head module up by its bare source name.
    t.fp8_linear(
        LM_HEAD_MODULE,
        &[LM_HEAD_MODULE],
        cfg.vocab_size,
        cfg.hidden_size,
        TpSplit::Rows,
    )?;
    Ok(t.out)
}

/// Arena bytes of every layer, the embedding and the head of a GLM-5.3 model on one rank of a stage
/// of `tp.width` cards, sized once so the stage planner can price thousands of candidate splits
/// without re-listing tensors. It also carries the dimensions of its rank (`tp`), which the state
/// and scratch formulas of the same stage follow.
#[derive(Debug, Clone)]
pub(crate) struct GlmWeightLayout {
    tp: GlmTpDims,
    layers: Vec<u64>,
    /// Per layer what `ModelConfig::glm_dense_mlp` says, read once here where it can fail.
    dense_mlp: Vec<bool>,
    embedding: u64,
    head: u64,
    /// The packed vision tower, which the first stage holds (0 for a load without one).
    vision_tower: u64,
}

impl GlmWeightLayout {
    pub(crate) fn new(cfg: &ModelConfig, width: usize) -> Result<Self> {
        match (cfg.vision_tower_bytes > 0, cfg.vision_workspace.is_some()) {
            (true, false) => bail!(
                "the load holds a vision tower ({} bytes) but its workspace shape is unknown \
                 (vision_workspace is unset): the tower's scratch would be left out of the budget",
                cfg.vision_tower_bytes
            ),
            (false, true) => bail!(
                "a vision workspace is set but the load holds no vision tower \
                 (vision_tower_bytes is 0)"
            ),
            _ => {}
        }
        let tp = GlmTpDims::new(cfg, width)?;
        let layers = (0..cfg.num_hidden_layers)
            .map(|layer| Ok(glm_arena_bytes(&glm_layer_tensors(cfg, &tp, layer)?)))
            .collect::<Result<Vec<_>>>()?;
        let dense_mlp = (0..cfg.num_hidden_layers)
            .map(|layer| cfg.glm_dense_mlp(layer))
            .collect::<Result<Vec<_>>>()?;
        let head = glm_arena_bytes(&glm_head_tensors(cfg, &tp)?);
        Ok(Self {
            tp,
            layers,
            dense_mlp,
            embedding: glm_arena_bytes(&[glm_embedding_tensor(cfg)]),
            head,
            vision_tower: cfg.vision_tower_bytes,
        })
    }

    /// Which layers of the stage have a dense feed-forward block (one flag per layer).
    pub(crate) fn stage_dense_mlp(&self, share: StageShare) -> &[bool] {
        &self.dense_mlp[share.first_layer..share.first_layer + share.num_layers]
    }

    /// The layout of every stage of `layout`, in stage order; a stage the model cannot divide into
    /// its width is an error naming the stage.
    pub(crate) fn per_stage(cfg: &ModelConfig, layout: &StageLayout) -> Result<Vec<Self>> {
        layout
            .widths()
            .iter()
            .enumerate()
            .map(|(stage, &width)| {
                Self::new(cfg, width).map_err(|err| anyhow!("pipeline stage {stage}: {err}"))
            })
            .collect()
    }

    /// The dimensions of one rank of this stage.
    pub(crate) fn tp(&self) -> &GlmTpDims {
        &self.tp
    }

    /// Bytes of the stage's weights on its card. The embedding of the first stage is not counted
    /// with `embed_on_host`: it stays in host memory.
    pub(crate) fn stage_vram_bytes(&self, share: StageShare, embed_on_host: bool) -> u64 {
        let layers: u64 = self.layers[share.first_layer..share.first_layer + share.num_layers]
            .iter()
            .sum();
        let embedding = if share.is_first && !embed_on_host {
            self.embedding
        } else {
            0
        };
        let head = if share.is_last { self.head } else { 0 };
        let vision_tower = if share.is_first { self.vision_tower } else { 0 };
        layers + embedding + head + vision_tower
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::glm_config;
    use crate::quantized_layers::QuantizedLayers;

    /// The dimensions of a stage of one card.
    fn whole(cfg: &ModelConfig) -> GlmTpDims {
        GlmTpDims::new(cfg, 1).unwrap()
    }

    fn size_of(tensors: &[GlmPackedTensor], name: &str) -> u64 {
        tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("no tensor '{name}'"))
            .nbytes
    }

    #[test]
    fn a_kda_moe_layer_sizes_each_tensor_in_its_own_format() {
        let cfg = glm_config().unwrap();
        let t = glm_layer_tensors(&cfg, &whole(&cfg), 10).unwrap();
        // MXFP8: 1 B per value, E8M0 scale byte per 1 x 32.
        assert_eq!(
            size_of(&t, "layers.10.self_attn.in_proj_qkv.weight"),
            3 * 8192 * 4096
        );
        assert_eq!(
            size_of(&t, "layers.10.self_attn.in_proj_qkv.weight_scale_inv"),
            3 * 8192 * 128
        );
        // Block-128 FP8 shared expert: FP32 scale per 128 x 128.
        assert_eq!(
            size_of(
                &t,
                "layers.10.mlp.shared_experts.gate_up_proj.weight_scale_inv"
            ),
            32 * 32 * 4
        );
        // FP16 projections and FP32 vectors.
        assert_eq!(
            size_of(&t, "layers.10.self_attn.in_proj_bfg_a.weight"),
            (64 + 2 * 128) * 4096 * 2
        );
        assert_eq!(size_of(&t, "layers.10.hc_attn_fn"), 24 * 16384 * 2);
        assert_eq!(size_of(&t, "layers.10.self_attn.dt_bias"), 8192 * 4);
        // NVFP4 experts: 0.5 B per value, six-bit scale planes of `rows * (1 + 3 * groups / 4)` B
        // per expert, FP32 global scale per expert.
        assert_eq!(
            size_of(&t, "layers.10.mlp.experts.w13.weight_packed"),
            288 * 4096 * 2048
        );
        assert_eq!(
            size_of(&t, "layers.10.mlp.experts.w13.weight_scale"),
            288 * 4096 * (1 + 3 * 256 / 4)
        );
        assert_eq!(
            size_of(&t, "layers.10.mlp.experts.w2.weight_scale"),
            288 * 4096 * (1 + 3 * 128 / 4)
        );
        assert_eq!(
            size_of(&t, "layers.10.mlp.experts.w2.weight_scale_2"),
            288 * 4
        );
    }

    #[test]
    fn a_sparse_mla_layer_has_block128_projections_and_fp16_indexer() {
        let cfg = glm_config().unwrap();
        let t = glm_layer_tensors(&cfg, &whole(&cfg), 3).unwrap();
        assert_eq!(
            size_of(&t, "layers.3.self_attn.q_b_proj.weight_scale_inv"),
            128 * 12 * 4
        );
        assert_eq!(
            size_of(&t, "layers.3.self_attn.indexer.wq_b.weight"),
            4096 * 1536 * 2
        );
        assert_eq!(
            size_of(&t, "layers.3.self_attn.kv_b_proj_uv.weight"),
            64 * 512 * 256 * 2
        );
    }

    #[test]
    fn the_head_is_mxfp8_and_the_arena_pads_every_tensor() {
        let cfg = glm_config().unwrap();
        let head = glm_head_tensors(&cfg, &GlmTpDims::new(&cfg, 1).unwrap()).unwrap();
        assert_eq!(size_of(&head, "lm_head.weight"), 154_880 * 4096);
        assert_eq!(size_of(&head, "lm_head.weight_scale_inv"), 154_880 * 128);
        // The router bias is 288 FP32 values = 1152 B, padded to 1280.
        let bias = GlmPackedTensor {
            name: "bias".to_string(),
            nbytes: 1152,
            split: TpSplit::Replicated,
        };
        assert_eq!(glm_arena_bytes(&[bias]), 1280);
    }

    #[test]
    fn a_module_the_packer_needs_as_fp8_but_the_checkpoint_does_not_quantize_is_refused() {
        let mut cfg = glm_config().unwrap();
        cfg.quantized_layers = QuantizedLayers::default();
        let err = glm_layer_tensors(&cfg, &whole(&cfg), 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("self_attn.q_proj"), "{err}");
    }

    #[test]
    fn a_layer_mlp_layer_types_does_not_list_is_refused() {
        let mut cfg = glm_config().unwrap();
        assert!(cfg.glm_dense_mlp(0).unwrap());
        assert!(!cfg.glm_dense_mlp(10).unwrap());
        // A config without the list: no layer is taken for an MoE layer.
        cfg.dense_mlp_layers.clear();
        let tp = whole(&cfg);
        let err = glm_layer_tensors(&cfg, &tp, 10).unwrap_err().to_string();
        assert!(err.contains("mlp_layer_types"), "{err}");
    }

    #[test]
    fn a_block128_weight_that_does_not_divide_into_blocks_is_refused() {
        let mut cfg = glm_config().unwrap();
        cfg.mla_q_lora_rank = 1500;
        let err = glm_layer_tensors(&cfg, &whole(&cfg), 3)
            .unwrap_err()
            .to_string();
        assert!(err.contains("q_a_proj"), "{err}");
    }
}
