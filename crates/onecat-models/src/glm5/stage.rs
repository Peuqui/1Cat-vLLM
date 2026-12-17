// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — one pipeline stage of GLM-5.3-Flash: a run of decoder layers on one device.
//
// The first stage embeds the tokens into the four mHC streams, every stage advances the streams
// `[T, 4, hidden]` FP32 through its layers, and the last stage averages the streams, normalises
// them and projects the rows that need logits through the LM head. The streams of a stage are the
// message to the next one.

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatHcCollapseExpandDesc, OnecatStream, Session,
    mem as ops_mem, mhc as ops_mhc, tensor as ops_tensor,
};
use onecat_plan::{LayerKind, ModelConfig};
use onecat_weights::WeightArena;

use super::{
    Glm5Batch, Glm5KdaState, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState,
    Glm5MlaCache,
};
use crate::LinearWeight;

/// Residual streams per token.
const STREAMS: usize = 4;

/// Sizes of the caches and scratch of a stage.
#[derive(Debug, Clone, Copy)]
pub struct Glm5StageCapacity {
    /// Most tokens of one step.
    pub max_tokens: i32,
    /// Longest context of a sequence (bounds the indexer scores).
    pub max_context: i32,
    /// Most rows of one step that need logits (last stage).
    pub max_logit_rows: i32,
    /// Tokens per latent-cache block and number of blocks (MLA layers).
    pub block_size: i32,
    pub num_blocks: i32,
    /// Sequence slots of the recurrent KDA state and of the indexer rings.
    pub num_slots: i32,
    /// Tokens per indexer ring: a multiple of the pool size, at least pool + speculative length.
    pub indexer_ring: i32,
}

/// Final norm and LM head of the last stage.
struct Glm5Head {
    norm: DevicePtr,
    lm_head: LinearWeight,
    rms_eps: f32,
}

/// Weights of one stage bound into its arena.
pub struct Glm5Stage {
    layers: Range<usize>,
    spec: Glm5LayerSpec,
    kinds: Vec<LayerKind>,
    layer: Vec<Glm5Layer>,
    embedding: Option<DevicePtr>,
    vocab_size: i32,
    head: Option<Glm5Head>,
}

impl Glm5Stage {
    /// Binds `layers` (global indices) from `arena`; the first stage also holds the embedding, the
    /// last one the final norm and the LM head.
    pub fn resolve(
        arena: &WeightArena,
        cfg: &ModelConfig,
        spec: &Glm5LayerSpec,
        layers: Range<usize>,
    ) -> Result<Self> {
        if layers.is_empty() || layers.end > cfg.num_hidden_layers {
            bail!(
                "stage layers {layers:?} outside the model's {} layers",
                cfg.num_hidden_layers
            );
        }
        let hidden = i64::from(spec.hc.hidden_size);
        let embedding = if layers.start == 0 {
            let (meta, ptr) = arena.get("embed_tokens.weight")?;
            if meta.shape != [cfg.vocab_size as i64, hidden] {
                bail!("'embed_tokens.weight' has shape {:?}", meta.shape);
            }
            Some(DevicePtr::from_raw(ptr))
        } else {
            None
        };
        let head = if layers.end == cfg.num_hidden_layers {
            let (meta, norm) = arena.get("norm.weight")?;
            if meta.shape != [hidden] {
                bail!("'norm.weight' has shape {:?}", meta.shape);
            }
            Some(Glm5Head {
                norm: DevicePtr::from_raw(norm),
                lm_head: LinearWeight::resolve(arena, "lm_head")?,
                rms_eps: cfg.rms_norm_eps,
            })
        } else {
            None
        };
        let layer = layers
            .clone()
            .map(|index| Glm5Layer::resolve(arena, cfg, spec, index))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            kinds: cfg.layer_types[layers.clone()].to_vec(),
            layers,
            spec: *spec,
            layer,
            embedding,
            vocab_size: cfg.vocab_size as i32,
            head,
        })
    }

    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    pub fn is_first(&self) -> bool {
        self.embedding.is_some()
    }

    pub fn is_last(&self) -> bool {
        self.head.is_some()
    }

    /// Advances the streams in `scratch` by this stage's layers (first stage: from `input.token_ids`)
    /// and, on the last stage, writes the logits of the rows `input.logit_rows` selects.
    pub fn forward(
        &self,
        sess: &Session,
        scratch: &Glm5StageScratch,
        state: &Glm5StageState,
        batch: &Glm5Batch,
        input: &Glm5StageInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let hidden = self.spec.hc.hidden_size;
        let streams = DeviceMutPtr::from_buf(&scratch.streams);
        if let Some(table) = self.embedding {
            ops_tensor::embedding_lookup_fp16(
                input.token_ids,
                table,
                DeviceMutPtr::from_buf(&scratch.embedded),
                batch.num_tokens,
                hidden,
                self.vocab_size,
                stream,
            )?;
            scratch.layer_hc().init_streams(
                &self.spec.hc,
                DevicePtr::from_buf(&scratch.embedded),
                streams,
                batch.num_tokens,
                stream,
            )?;
        }
        for (layer, state) in self.layer.iter().zip(&state.layers) {
            layer.forward(sess, &scratch.layer, state, batch, streams, stream)?;
        }
        match &self.head {
            Some(head) => self.project(sess, head, scratch, batch, input, stream),
            None => Ok(()),
        }
    }

    fn project(
        &self,
        sess: &Session,
        head: &Glm5Head,
        scratch: &Glm5StageScratch,
        batch: &Glm5Batch,
        input: &Glm5StageInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let hidden = self.spec.hc.hidden_size;
        // The collapse with every `pre` weight 1/4 is the stream average; its norm is the final one.
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: scratch.streams.as_ptr().cast(),
                pre_fp32: scratch.quarter.as_ptr().cast(),
                norm_w_fp16: head.norm.as_ptr(),
                out_fp16: scratch.normed.as_mut_ptr(),
                num_tokens: batch.num_tokens,
                hidden_size: hidden,
                eps: head.rms_eps,
                ..Default::default()
            },
            stream,
        )?;
        ops_tensor::qpn_gather_rows_fp16(
            DevicePtr::from_buf(&scratch.normed),
            input.logit_rows,
            DeviceMutPtr::from_buf(&scratch.rows),
            input.num_logit_rows,
            hidden,
            stream,
        )?;
        head.lm_head.forward(
            sess,
            scratch.rows.as_ptr(),
            scratch.logits.as_mut_ptr(),
            input.num_logit_rows,
            scratch.layer.workspace().ptr().as_mut_ptr(),
            super::Glm5Workspace::BYTES,
            stream,
        )
    }
}

/// What the first and the last stage need besides the streams, all `i32` on the device.
#[derive(Debug, Clone, Copy)]
pub struct Glm5StageInput {
    /// `[num_tokens]` token ids (first stage).
    pub token_ids: DevicePtr,
    /// `[num_logit_rows]` indices into the step's tokens whose logits are wanted (last stage).
    pub logit_rows: DevicePtr,
    pub num_logit_rows: i32,
}

/// Activations of a stage.
pub struct Glm5StageScratch {
    layer: Glm5LayerScratch,
    /// The mHC streams `[T, 4, hidden]` FP32: the stage's input from the previous one and its output.
    streams: DeviceBuffer,
    embedded: DeviceBuffer,
    /// `[T, 4]` FP32, all 1/4: the `pre` weights of the stream average.
    quarter: DeviceBuffer,
    normed: DeviceBuffer,
    rows: DeviceBuffer,
    logits: DeviceBuffer,
}

impl Glm5StageScratch {
    pub fn new(
        sess: &Session,
        stage: &Glm5Stage,
        capacity: &Glm5StageCapacity,
        stream: OnecatStream,
    ) -> Result<Self> {
        let hidden = stage.spec.hc.hidden_size as usize;
        let tokens = capacity.max_tokens as usize;
        let rows = capacity.max_logit_rows as usize;
        let last = stage.head.is_some();
        Ok(Self {
            layer: Glm5LayerScratch::new(
                sess,
                &stage.spec,
                capacity.max_tokens,
                capacity.max_context,
            )?,
            streams: sess.alloc_zeroed(tokens * STREAMS * hidden * 4, stream)?,
            embedded: sess.alloc_buffer(if stage.is_first() {
                tokens * hidden * 2
            } else {
                0
            })?,
            quarter: if last {
                let buffer = sess.alloc_buffer(tokens * STREAMS * 4)?;
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf(&buffer),
                    &vec![1.0 / STREAMS as f32; tokens * STREAMS],
                    stream,
                )?;
                buffer
            } else {
                sess.alloc_buffer(0)?
            },
            normed: sess.alloc_buffer(if last { tokens * hidden * 2 } else { 0 })?,
            rows: sess.alloc_buffer(if last { rows * hidden * 2 } else { 0 })?,
            logits: sess.alloc_buffer(if last {
                rows * stage.vocab_size as usize * 2
            } else {
                0
            })?,
        })
    }

    /// The streams the stage reads (non-first stage) and leaves behind: `[T, 4, hidden]` FP32.
    pub fn streams(&self) -> &DeviceBuffer {
        &self.streams
    }

    /// FP16 logits `[num_logit_rows, vocab]` of the last stage.
    pub fn logits(&self) -> &DeviceBuffer {
        &self.logits
    }

    fn layer_hc(&self) -> &super::Glm5HcScratch {
        self.layer.hc()
    }
}

/// Recurrent state and caches of every layer of a stage.
pub struct Glm5StageState {
    layers: Vec<Glm5LayerState>,
}

impl Glm5StageState {
    pub fn new(
        sess: &Session,
        stage: &Glm5Stage,
        capacity: &Glm5StageCapacity,
        stream: OnecatStream,
    ) -> Result<Self> {
        let layers = stage
            .kinds
            .iter()
            .enumerate()
            .map(|(offset, kind)| match kind {
                LayerKind::KdaAttention => Ok(Glm5LayerState::Kda(Glm5KdaState::new(
                    sess,
                    &stage.spec.kda,
                    capacity.num_slots,
                    stream,
                )?)),
                LayerKind::MlaAttention => Ok(Glm5LayerState::Mla(Glm5MlaCache::new(
                    sess,
                    &stage.spec.mla,
                    capacity.block_size,
                    capacity.num_blocks,
                    capacity.num_slots,
                    capacity.indexer_ring,
                    stream,
                )?)),
                other => bail!(
                    "layer {} has attention {other:?}, GLM has KDA and MLA",
                    stage.layers.start + offset
                ),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layers })
    }
}
