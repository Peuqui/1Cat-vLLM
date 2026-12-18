// SPDX-License-Identifier: Apache-2.0
// Which GDN checkpoint a new one replaces when the snapshot slots are scarce (GLM: a handful).

use super::*;

const BLOCK: usize = 4;

fn pool() -> PagedKvPool {
    PagedKvPool::new(256, BLOCK, true)
}

/// Caches the full blocks of `tokens` as an unpinned chain and returns the hash of each block.
fn commit_chain(pool: &mut PagedKvPool, seq_id: u64, tokens: &[i32]) -> Vec<u64> {
    pool.register_sequence(seq_id, tokens, true).unwrap();
    pool.append_slots(seq_id, tokens.len()).unwrap();
    pool.commit_prefix_blocks(seq_id, tokens);
    pool.free_sequence(seq_id);
    pool.compute_block_hashes(tokens)
}

fn endpoint(cache: &mut HybridPrefixCache, pool: &PagedKvPool, hash: u64, tokens: usize) {
    let slot = cache.alloc_checkpoint_slot(pool).unwrap();
    cache.insert_checkpoint(hash, tokens, HybridStateKind::GdnSlot(slot));
}

/// A new conversation that starts from the longest checkpoint of `resident` and is admitted:
/// the lookup, the pin of the restore and, once the restore copy is done, the unpin.
fn admit_from_checkpoint(
    cache: &mut HybridPrefixCache,
    kv: &PagedKvPool,
    resident: &[u64],
) -> usize {
    let (matched, _) = cache.lookup_longest_prefix_mut(kv, resident).unwrap();
    let hash = resident[matched - 1];
    assert!(cache.pin_for_restore(hash));
    assert!(cache.unpin(hash));
    matched
}

#[test]
fn superseded_resume_point_makes_room_before_another_conversations_resume_point() {
    let mut kv = pool();
    let mut cache = HybridPrefixCache::new_gdn(10, 3);
    let other: Vec<i32> = (1000..1016).collect();
    let session: Vec<i32> = (2000..2032).collect();
    let other_hashes = commit_chain(&mut kv, 1, &other);
    let session_hashes = commit_chain(&mut kv, 2, &session);

    // The other conversation is the least recently used one.
    endpoint(&mut cache, &kv, other_hashes[3], 16);
    endpoint(&mut cache, &kv, session_hashes[3], 16);
    endpoint(&mut cache, &kv, session_hashes[7], 32);
    assert_eq!(cache.free_gdn_slots(), 0);

    // The session's first resume point is obsolete now that its second one exists.
    endpoint(&mut cache, &kv, 0xFEED, 8);
    assert!(cache.contains(other_hashes[3]), "other conversation kept");
    assert!(!cache.contains(session_hashes[3]), "superseded point gone");
    assert!(cache.contains(session_hashes[7]));
}

#[test]
fn shared_prefix_that_served_new_conversations_outlives_newer_resume_points() {
    let mut kv = pool();
    let mut cache = HybridPrefixCache::new_gdn(10, 3);
    let system: Vec<i32> = (3000..3016).collect();
    let with_tail = |tail: i32| -> Vec<i32> {
        system
            .iter()
            .copied()
            .chain(tail..tail + 24)
            .collect::<Vec<_>>()
    };
    let (a, c) = (with_tail(4000), with_tail(5000));
    let a_hashes = commit_chain(&mut kv, 1, &a);
    let c_hashes = commit_chain(&mut kv, 2, &c);
    assert_eq!(a_hashes[3], c_hashes[3], "same system prompt");
    assert!(kv.is_shared_prefix(a_hashes[3]));

    // The system prompt is the oldest checkpoint, but three new conversations started from it.
    endpoint(&mut cache, &kv, a_hashes[3], 16);
    let new_conversation: Vec<i32> = system.iter().copied().chain(6000..6008).collect();
    let resident = kv.peek_prefix_hashes(&new_conversation);
    for _ in 0..3 {
        assert_eq!(admit_from_checkpoint(&mut cache, &kv, &resident), 4);
    }
    endpoint(&mut cache, &kv, a_hashes[9], 40);
    endpoint(&mut cache, &kv, c_hashes[9], 40);

    // Plain LRU would take the system prompt here; the newest resume point is the cheaper loss.
    endpoint(&mut cache, &kv, 0xFEED, 8);
    assert!(cache.contains(a_hashes[3]), "shared prefix kept");
    assert!(
        !cache.contains(a_hashes[9]),
        "oldest unproven resume point went"
    );
    assert!(cache.contains(c_hashes[9]));
}

#[test]
fn credit_of_a_stale_shared_checkpoint_decays_against_newer_ones() {
    let mut kv = pool();
    let mut cache = HybridPrefixCache::new_gdn(10, 2);
    let system: Vec<i32> = (3000..3016).collect();
    let with_tail =
        |tail: i32| -> Vec<i32> { system.iter().copied().chain(tail..tail + 8).collect() };
    let hashes = commit_chain(&mut kv, 1, &with_tail(4000));
    commit_chain(&mut kv, 2, &with_tail(5000));
    let shared = hashes[3];
    assert!(kv.is_shared_prefix(shared));

    // The system prompt started four conversations once and is not used afterwards.
    endpoint(&mut cache, &kv, shared, 16);
    let resident = kv.peek_prefix_hashes(&with_tail(6000));
    for _ in 0..3 {
        admit_from_checkpoint(&mut cache, &kv, &resident);
    }
    endpoint(&mut cache, &kv, 0xA0, 16);

    let mut survived = 0;
    for hash in 0xB0..0xC0u64 {
        if !cache.contains(shared) {
            break;
        }
        endpoint(&mut cache, &kv, hash, 16);
        survived += 1;
    }
    assert!(survived >= 2, "its credit protects it for a while");
    assert!(!cache.contains(shared), "but not forever: {survived}");
}

#[test]
fn only_an_admission_counts_as_a_use_of_a_checkpoint() {
    let mut kv = pool();
    let mut cache = HybridPrefixCache::new_gdn(10, 2);
    let tokens: Vec<i32> = (3000..3016).collect();
    let hashes = commit_chain(&mut kv, 1, &tokens);
    endpoint(&mut cache, &kv, hashes[3], 16);

    // Lookups whose hit the scheduler discards or retries after a failed admission.
    for _ in 0..3 {
        cache.lookup_longest_prefix_mut(&kv, &hashes).unwrap();
    }
    let (_, entry) = cache.lookup_longest_prefix_mut(&kv, &hashes).unwrap();
    assert_eq!(entry.uses, 0);

    assert!(cache.pin_for_restore(hashes[3]));
    let (_, entry) = cache.lookup_longest_prefix_mut(&kv, &hashes).unwrap();
    assert_eq!(entry.uses, 1);
}

/// Conversation `other` (oldest), then the session whose follow-up (sequence 3) resumes from
/// checkpoint `session[3]` and has pinned it for the restore copy of the current step.
fn session_follow_up_step() -> (PagedKvPool, HybridPrefixCache, Vec<u64>, Vec<u64>) {
    let mut kv = pool();
    let mut cache = HybridPrefixCache::new_gdn(10, 3);
    let other: Vec<i32> = (1000..1016).collect();
    let session: Vec<i32> = (2000..2032).collect();
    let other_hashes = commit_chain(&mut kv, 1, &other);
    let session_hashes = commit_chain(&mut kv, 2, &session);
    endpoint(&mut cache, &kv, other_hashes[3], 16);
    endpoint(&mut cache, &kv, session_hashes[3], 16);
    endpoint(&mut cache, &kv, 0xAAAA, 8);

    let follow_up: Vec<i32> = session.iter().copied().chain(2032..2040).collect();
    let resident = kv.peek_prefix_hashes(&follow_up);
    let (matched, _) = cache.lookup_longest_prefix_mut(&kv, &resident).unwrap();
    assert_eq!(matched, 4, "resumes from its checkpoint");
    kv.register_sequence_with_limit(3, &follow_up, matched)
        .unwrap();
    assert!(cache.pin(session_hashes[3]));
    (kv, cache, other_hashes, session_hashes)
}

#[test]
fn own_pinned_resume_point_is_replaced_in_place_within_its_step() {
    let (kv, mut cache, other_hashes, session_hashes) = session_follow_up_step();
    let owner = SlotOwner {
        seq_id: 3,
        restore_pins: &[session_hashes[3]],
    };
    cache
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint, Some(owner), &kv)
        .unwrap();
    assert!(
        !cache.contains(session_hashes[3]),
        "own resume point replaced"
    );
    assert!(cache.contains(other_hashes[3]) && cache.contains(0xAAAA));

    // A pin that is not the restore of this step stays untouchable.
    let (kv, mut cache, other_hashes, session_hashes) = session_follow_up_step();
    cache
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint, None, &kv)
        .unwrap();
    assert!(cache.contains(session_hashes[3]), "pinned point kept");
    assert!(!cache.contains(0xAAAA), "cheapest unpinned point went");
    assert!(cache.contains(other_hashes[3]));
}
