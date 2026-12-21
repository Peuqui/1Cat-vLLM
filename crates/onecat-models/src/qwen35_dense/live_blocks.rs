// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The cap of the Qwen3.5 / Qwen3.8 Dense KV budget on the free VRAM of the device.

/// KV blocks that fit into the free VRAM next to what is allocated after the budget: the model's
/// own buffers, the prefill lane, the prefill overlap and a fixed margin.
pub(super) fn live_kv_blocks(
    free_vram_bytes: usize,
    model_bytes: usize,
    prefill_lane_reserve_bytes: usize,
    split_reserve_bytes: usize,
    bytes_per_block: usize,
) -> usize {
    let reserved = model_bytes
        .saturating_add(prefill_lane_reserve_bytes)
        .saturating_add(split_reserve_bytes)
        .saturating_add(512 * 1024 * 1024);
    free_vram_bytes
        .saturating_sub(reserved)
        .checked_div(bytes_per_block)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::live_kv_blocks;

    /// The overlap partner is created after the budget, so the cap on the free VRAM has to leave room
    /// for it like for the prefill lane.
    #[test]
    fn the_free_vram_cap_leaves_room_for_the_prefill_lane_and_the_overlap() {
        let mib = 1024 * 1024usize;
        let (free, model, block) = (8192 * mib, 1024 * mib, mib);
        let blocks = |lane: usize, split: usize| live_kv_blocks(free, model, lane, split, block);

        // 8192 MiB free - 1024 MiB model - 512 MiB margin.
        assert_eq!(blocks(0, 0), 6656);
        assert_eq!(blocks(384 * mib, 0), 6656 - 384);
        assert_eq!(blocks(0, 600 * mib), 6656 - 600);
        assert_eq!(blocks(384 * mib, 600 * mib), 6656 - 984);
        assert_eq!(blocks(free, 0), 0);
        assert_eq!(live_kv_blocks(free, model, 0, 0, 0), 0);
    }
}
