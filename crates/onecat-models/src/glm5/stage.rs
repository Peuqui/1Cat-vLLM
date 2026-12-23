// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — one pipeline stage of GLM-5.3-Flash: a run of decoder layers on one device.
//
// The first stage embeds the tokens into the four mHC streams and every stage advances the streams
// `[T, 4, hidden]` FP32 through its layers. The streams of a stage are the message to the next
// one; the last stage's streams go to the LM head (`head.rs`).

use std::ops::Range;

use anyhow::{Result, anyhow, bail};
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, DeviceView, OnecatStream, Session, tensor as ops_tensor,
};
use onecat_plan::{
    GlmStageLayers, GlmStageScratchLayout, IndexerOwned, LayerKind, ModelConfig, glm_indexer_owned,
};
use onecat_vision::VisionBufferViews;
use onecat_weights::WeightArena;

use super::{
    Glm5Batch, Glm5KdaBatch, Glm5KdaReplay, Glm5KdaState, Glm5Layer, Glm5LayerScratch,
    Glm5LayerSpec, Glm5LayerState, Glm5MlaCache, Glm5ScratchPlan, Glm5Workspace,
};
use crate::blocks::scratch_arena::ScratchArena;
use crate::blocks::{AuxTaps, GdnPoolConfig, HybridGdnPool, Nvfp4ExpertsPrepack};

/// Sizes of the caches and scratch of a stage.
#[derive(Debug, Clone, Copy)]
pub struct Glm5StageCapacity {
    /// Most tokens of one step.
    pub max_tokens: i32,
    /// Longest context of a sequence (bounds the indexer scores).
    pub max_context: i32,
    /// Most sequences of one step (sizes the indexer's owned-block lists).
    pub max_seqs: i32,
    /// Tokens per latent-cache block and number of blocks (MLA layers).
    pub block_size: i32,
    pub num_blocks: i32,
    /// Tokens per indexer ring: a multiple of the pool size, at least pool + speculative length.
    pub indexer_ring: i32,
    /// The run splits long prefill steps in two halves; a stage of two or more cards then holds the
    /// scratch of both.
    pub prefill_overlap: bool,
}

impl Glm5StageCapacity {
    /// The owned-block lists of the indexer for these sizes (the planner's formula).
    pub fn owned(&self) -> IndexerOwned {
        glm_indexer_owned(
            self.max_seqs as usize,
            self.max_context as usize,
            self.block_size as usize,
        )
    }
}

/// Blocks of a layer: the attention half, then the feed-forward half.
const BLOCKS_PER_LAYER: usize = 2;

/// One half of a split step: its rows, and what it runs them on.
pub(super) struct Glm5HalfStep<'a> {
    pub sess: &'a Session,
    pub comm: Option<&'a Comm>,
    pub stream: OnecatStream,
    /// The half's partition of the stage scratch (`Glm5StageScratch::split_halves`).
    pub scratch: &'a Glm5LayerScratch,
    /// The half's rows as a batch of their own (`Glm5Batch::rows`).
    pub batch: Glm5Batch,
    /// Where they start in the step, and so in the streams and in the taps.
    pub first_row: usize,
}

/// Weights of one stage bound into its arena.
pub struct Glm5Stage {
    layers: Range<usize>,
    spec: Glm5LayerSpec,
    kinds: Vec<LayerKind>,
    layer: Vec<Glm5Layer>,
    embedding: Option<DevicePtr>,
    /// Holds the last layer of the model: the LM head follows it.
    is_last: bool,
    vocab_size: i32,
}

impl Glm5Stage {
    /// Binds `layers` (global indices) from `arena`; the first stage also holds the embedding. The
    /// routed experts are prepacked for the card of `sess` on the way (see `Glm5MoeLayer::resolve`).
    pub fn resolve(
        sess: &Session,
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
            // `embedding_lookup_fp16` reads the table as FP16 rows.
            Some(super::hc::bind_tensor(
                arena,
                "embed_tokens.weight",
                super::hc::FP16,
                &[cfg.vocab_size as i64, hidden],
            )?)
        } else {
            None
        };
        let stream = sess.compute_stream();
        let mut prepack =
            Nvfp4ExpertsPrepack::new(sess, spec.hc.hidden_size, spec.tp.moe_inter as i32)?;
        let layer = layers
            .clone()
            .map(|index| Glm5Layer::resolve(arena, cfg, spec, index, &mut prepack, stream))
            .collect::<Result<Vec<_>>>()?;
        prepack.finish(stream)?;
        Ok(Self {
            kinds: cfg.layer_types[layers.clone()].to_vec(),
            is_last: layers.end == cfg.num_hidden_layers,
            layers,
            spec: *spec,
            layer,
            embedding,
            vocab_size: cfg.vocab_size as i32,
        })
    }

    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    pub fn is_first(&self) -> bool {
        self.embedding.is_some()
    }

    /// Which layer kinds the stage holds, and so which scratch it needs.
    pub fn scratch_layers(&self) -> GlmStageLayers {
        GlmStageLayers {
            is_first: self.is_first(),
            has_kda: self.kda_layer_count() > 0,
            has_mla: self.kinds.contains(&LayerKind::MlaAttention),
            has_dense: self.layer.iter().any(Glm5Layer::has_dense_mlp),
            has_moe: self.layer.iter().any(|layer| !layer.has_dense_mlp()),
            is_last: self.is_last,
        }
    }

    /// Layers of the stage with KDA attention: the number of layers its `HybridGdnPool` holds.
    pub fn kda_layer_count(&self) -> usize {
        self.kinds
            .iter()
            .filter(|kind| **kind == LayerKind::KdaAttention)
            .count()
    }

    /// Geometry of the pool that holds the recurrent state of this stage's KDA layers: `usable_slots`
    /// sequence slots and `prefix_slots` snapshot slots.
    pub fn kda_pool_config(&self, usable_slots: usize, prefix_slots: usize) -> GdnPoolConfig {
        self.spec
            .kda
            .pool_config(self.kda_layer_count(), usable_slots, prefix_slots)
    }

    /// Applies the tokens the last verify accepted on the slots of `batch` to every KDA layer:
    /// before a step that is no verify (`Glm5KdaReplay::begin_flush` gives the rows).
    pub fn flush_kda_replay(
        &self,
        sess: &Session,
        scratch: &Glm5StageScratch,
        state: &Glm5StageState,
        batch: &Glm5KdaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        for (layer, state) in self.layer.iter().zip(&state.layers) {
            layer.flush_kda_replay(sess, &scratch.layer, state, batch, stream)?;
        }
        Ok(())
    }

    /// Advances the streams in `scratch` by this stage's layers; the first stage starts from the
    /// embeddings of `token_ids` (`[num_tokens]` `i32` on the device). `comm` joins the cards of
    /// the stage; a stage of one card needs none.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        sess: &Session,
        scratch: &Glm5StageScratch,
        state: &Glm5StageState,
        batch: &Glm5Batch,
        token_ids: DevicePtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_with(
            sess,
            scratch,
            state,
            batch,
            token_ids,
            comm,
            stream,
            |_| Ok(()),
            |_| Ok(()),
        )
    }

    /// `forward` that calls `on_embedded` with the embeddings of the tokens (the first stage only)
    /// before the streams start from them, and `before_layer` with the stage-local index of each
    /// layer before it is launched; the scratch tests poison the scratch there to show no layer
    /// reads what an earlier layer left in memory the layout shares.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_with(
        &self,
        sess: &Session,
        scratch: &Glm5StageScratch,
        state: &Glm5StageState,
        batch: &Glm5Batch,
        token_ids: DevicePtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
        on_embedded: impl FnOnce(DeviceMutPtr) -> Result<()>,
        mut before_layer: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        self.start_streams(scratch, token_ids, batch.num_tokens, stream, on_embedded)?;
        let streams = scratch.streams.mut_ptr();
        for (index, (layer, state)) in self.layer.iter().zip(&state.layers).enumerate() {
            before_layer(index)?;
            layer.forward(sess, &scratch.layer, state, batch, streams, comm, stream)?;
            self.capture_tap(scratch, index, 0..batch.num_tokens as usize, stream)?;
        }
        Ok(())
    }

    /// Fills the streams of a step from the embeddings of its tokens; nothing to do on a later
    /// stage, which finds them there. Uses the scratch of the step in one pass.
    pub(super) fn start_streams(
        &self,
        scratch: &Glm5StageScratch,
        token_ids: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
        on_embedded: impl FnOnce(DeviceMutPtr) -> Result<()>,
    ) -> Result<()> {
        let Some(table) = self.embedding else {
            return Ok(());
        };
        ops_tensor::embedding_lookup_fp16(
            token_ids,
            table,
            scratch.embedded.mut_ptr(),
            num_tokens,
            self.spec.hc.hidden_size,
            self.vocab_size,
            stream,
        )?;
        on_embedded(scratch.embedded.mut_ptr())?;
        scratch.layer_hc().init_streams(
            &self.spec.hc,
            scratch.embedded.ptr(),
            scratch.streams.mut_ptr(),
            num_tokens,
            stream,
        )
    }

    /// Takes the drafter's tap after the stage-local layer `index` from the rows `rows` of the
    /// step, if the stage takes one there.
    fn capture_tap(
        &self,
        scratch: &Glm5StageScratch,
        index: usize,
        rows: Range<usize>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(taps) = &scratch.taps else {
            return Ok(());
        };
        let layer = self.layers.start + index;
        taps.capture_after_layer(layer, scratch.streams.ptr(), rows, stream)
    }

    /// Values per row of a block's output, what a row of its all-reduce holds.
    pub(super) fn hidden_size(&self) -> usize {
        self.spec.hc.hidden_size as usize
    }

    /// Blocks of the stage, each with one compute and one all-reduce.
    pub(super) fn num_blocks(&self) -> usize {
        self.layer.len() * BLOCKS_PER_LAYER
    }

    /// Runs block `block` of the stage on the rows of `half`; `computed` is called once, between the
    /// block's compute and its all-reduce. The row chunks of a step in one pass (`overlap.rs`) are
    /// off: here the compute of the other half runs under the all-reduce.
    pub(super) fn forward_block(
        &self,
        block: usize,
        half: &Glm5HalfStep,
        scratch: &Glm5StageScratch,
        state: &Glm5StageState,
        computed: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let index = block / BLOCKS_PER_LAYER;
        let layer = &self.layer[index];
        let (sess, comm, stream) = (half.sess, half.comm, half.stream);
        let num_tokens = half.batch.num_tokens;
        let streams = scratch
            .streams
            .mut_ptr()
            .byte_add(half.first_row * self.spec.hc.stream_row_bytes());
        if block.is_multiple_of(BLOCKS_PER_LAYER) {
            return layer.forward_attention_in_one(
                sess,
                half.scratch,
                &state.layers[index],
                &half.batch,
                streams,
                comm,
                stream,
                computed,
            );
        }
        layer.forward_feed_forward_in_one(
            sess,
            half.scratch,
            num_tokens,
            streams,
            comm,
            stream,
            computed,
        )?;
        let rows = half.first_row..half.first_row + num_tokens as usize;
        self.capture_tap(scratch, index, rows, stream)
    }
}

/// Activations of a stage: views into its one scratch allocation.
pub struct Glm5StageScratch {
    layer: Glm5LayerScratch,
    /// The layer scratch of the halves of a split step (`split_halves`).
    halves: Option<[Glm5LayerScratch; 2]>,
    /// The mHC streams `[T, 4, hidden]` FP32: the stage's input from the previous one and its
    /// output. The PP handover reads and writes this buffer directly.
    streams: DeviceView,
    embedded: DeviceView,
    /// The LM head's GEMM workspace (zero-sized on a stage without head).
    head_workspace: Glm5Workspace,
    /// The drafter's taps of the stage, taken from the streams after the layers they name; they
    /// are the aux lanes of the PP handover. `None` without speculation or before the first tap.
    taps: Option<AuxTaps>,
    /// The vision tower's buffers, on a first stage that reserves them.
    vision: Option<VisionBufferViews>,
    allocated_bytes: usize,
    #[cfg(test)]
    pub(super) arena: ScratchArena,
}

impl Glm5StageScratch {
    pub fn new(
        sess: &Session,
        stage: &Glm5Stage,
        capacity: &Glm5StageCapacity,
        stream: OnecatStream,
    ) -> Result<Self> {
        Self::for_layers(sess, &stage.spec, &stage.scratch_layers(), capacity, stream)
    }

    /// The scratch of a stage that holds the layer kinds `layers`: the sizes and offsets are
    /// `GlmStageScratchBytes::layout`, the planner's formula.
    pub fn for_layers(
        sess: &Session,
        spec: &Glm5LayerSpec,
        layers: &GlmStageLayers,
        capacity: &Glm5StageCapacity,
        stream: OnecatStream,
    ) -> Result<Self> {
        let plan = Glm5ScratchPlan::new(
            spec,
            layers,
            capacity.max_tokens,
            capacity.max_context,
            capacity.owned(),
        )
        .with_halves(spec, layers, capacity.prefill_overlap, capacity.max_context);
        Self::from_layout(sess, &plan, plan.bytes.layout(), stream)
    }

    /// The scratch in `GlmStageScratchBytes::layout_disjoint`: no buffer shares memory with another,
    /// the reference a stage in the shared layout must equal bit for bit.
    #[cfg(test)]
    pub(super) fn for_layers_disjoint(
        sess: &Session,
        spec: &Glm5LayerSpec,
        layers: &GlmStageLayers,
        capacity: &Glm5StageCapacity,
        stream: OnecatStream,
    ) -> Result<Self> {
        let plan = Glm5ScratchPlan::new(
            spec,
            layers,
            capacity.max_tokens,
            capacity.max_context,
            capacity.owned(),
        );
        Self::from_layout(sess, &plan, plan.bytes.layout_disjoint(), stream)
    }

    /// The scratch with a layout of its own choosing for the step in one pass: the tests run a
    /// stage in the shared layout against one in `GlmStageScratchBytes::layout_disjoint`. The
    /// halves of a split step, if `plan` has them, are a second partition of the same allocation.
    pub(super) fn from_layout(
        sess: &Session,
        plan: &Glm5ScratchPlan,
        layout: GlmStageScratchLayout,
        stream: OnecatStream,
    ) -> Result<Self> {
        let split = plan.partitions().split_layout();
        let split_bytes = split.as_ref().map_or(0, |split| split.layout.total());
        let allocated_bytes = layout.layout.total().max(split_bytes);
        let arena = ScratchArena::alloc_bytes(sess, allocated_bytes)?;
        let halves = match (&plan.half, split) {
            (Some(half), Some(split)) => {
                let [a, b] = split.halves;
                Some([
                    Glm5LayerScratch::from_slots(sess, &arena, half, &a)?,
                    Glm5LayerScratch::from_slots(sess, &arena, half, &b)?,
                ])
            }
            _ => None,
        };
        let streams = arena.view(layout.slots.streams)?;
        streams.memset(0, stream)?;
        Ok(Self {
            layer: Glm5LayerScratch::from_slots(sess, &arena, plan, &layout.slots)?,
            halves,
            streams,
            embedded: arena.view(layout.slots.embedded)?,
            head_workspace: Glm5Workspace::from_view(arena.view(layout.slots.head_workspace)?),
            taps: None,
            vision: (plan.bytes.vision.total() > 0)
                .then(|| layout.slots.vision.try_map(|slot| arena.view(*slot)))
                .transpose()?,
            allocated_bytes,
            #[cfg(test)]
            arena,
        })
    }

    /// Makes the stage capture the taps of `taps` in its forward. Its slots are not part of the
    /// scratch allocation (`aux_taps_bytes` is the planner's formula for them).
    pub fn attach_aux_taps(&mut self, taps: Option<AuxTaps>) {
        self.taps = taps;
    }

    /// The taps the stage holds after its layers (`None` when it holds none).
    pub fn aux_taps(&self) -> Option<&AuxTaps> {
        self.taps.as_ref()
    }

    /// The vision tower's buffers: views into this scratch, where its intermediates share memory
    /// with the layers' phases (`GLM_PHASE_VISION`). `None` when the stage reserved none.
    pub fn vision_views(&self) -> Option<VisionBufferViews> {
        self.vision.clone()
    }

    /// The layer scratch of the two halves of a split step, A then B: views into the same
    /// allocation as the one-pass scratch, so a split step and a step in one pass never run at the
    /// same time. Both see the streams of the whole step (`streams`), of which each half takes its
    /// own rows, and share every buffer the tail of a block does not touch
    /// (`onecat-plan/src/glm_split_scratch.rs`): the halves must alternate strictly in the compute.
    /// `None` on a stage that never splits.
    pub fn split_halves(&self) -> Option<&[Glm5LayerScratch; 2]> {
        self.halves.as_ref()
    }

    /// Bytes of the one allocation, for the comparison with the planner's formula.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Sets every byte of the scratch to `value` except the streams, which carry the stage's
    /// state from layer to layer.
    #[cfg(test)]
    pub(super) fn poison_except_streams(&self, value: i32, stream: OnecatStream) -> Result<()> {
        self.arena.fill_except(&self.streams, value, stream)
    }

    /// The streams the stage reads (non-first stage) and leaves behind: `[T, 4, hidden]` FP32.
    pub fn streams(&self) -> &DeviceView {
        &self.streams
    }

    /// Scratch of the LM head's GEMM: zero-sized on a stage that does not hold the last layer.
    pub fn workspace(&self) -> &Glm5Workspace {
        &self.head_workspace
    }

    fn layer_hc(&self) -> &super::Glm5HcScratch {
        self.layer.hc()
    }
}

/// Recurrent state and caches of every layer of a stage.
pub struct Glm5StageState {
    pub(super) layers: Vec<Glm5LayerState>,
}

impl Glm5StageState {
    /// The KDA layers view `kda_pool` (one pool layer per KDA layer of the stage, in order); the
    /// indexer rings of the MLA layers get one slot per sequence slot of the pool (the dummy slot
    /// included), because the same slot numbers address both. The pool's snapshot slots hold no
    /// ring: the pooled keys of a cached prefix are in its KV blocks and its tail ring is empty at
    /// the block boundary a snapshot is taken at.
    pub fn new(
        sess: &Session,
        stage: &Glm5Stage,
        capacity: &Glm5StageCapacity,
        kda_pool: &HybridGdnPool,
        stream: OnecatStream,
    ) -> Result<Self> {
        if kda_pool.layers.len() != stage.kda_layer_count() {
            bail!(
                "GDN pool has {} layers, the stage has {} KDA layers",
                kda_pool.layers.len(),
                stage.kda_layer_count()
            );
        }
        let mut pool_layers = kda_pool.layers.iter();
        let layers = stage
            .kinds
            .iter()
            .enumerate()
            .map(|(offset, kind)| match kind {
                LayerKind::KdaAttention => {
                    let storage = pool_layers.next().ok_or_else(|| {
                        anyhow!("GDN pool has fewer layers than the stage has KDA layers")
                    })?;
                    Ok(Glm5LayerState::Kda(Glm5KdaState::from_pool_layer(
                        &stage.spec.kda,
                        storage,
                        kda_pool.phys_total_slots,
                    )?))
                }
                LayerKind::MlaAttention => Ok(Glm5LayerState::Mla(Glm5MlaCache::new(
                    sess,
                    &stage.spec.mla,
                    capacity.block_size,
                    capacity.num_blocks,
                    kda_pool.phys_dummy_slot + 1,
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

    /// Lets the KDA layers record their verify steps into `replay` (one replay layer per KDA layer,
    /// in order). `replay` must outlive the state.
    pub fn attach_kda_replay(&mut self, replay: &Glm5KdaReplay) -> Result<()> {
        let mut index = 0;
        for layer in &mut self.layers {
            if let Glm5LayerState::Kda(state) = layer {
                state.set_replay(replay.layer(index)?);
                index += 1;
            }
        }
        if index != replay.num_layers() {
            bail!(
                "the stage has {index} KDA layers, the replay {}",
                replay.num_layers()
            );
        }
        Ok(())
    }
}
