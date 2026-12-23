// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Pictures prepared before. A client sends every earlier picture of a conversation again with
//! each turn (an agent all its screenshots), so without this the server decodes, hashes and
//! resizes all of them again only to find that their tokens are in the prefix cache.

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::Result;
use onecat_engine::VisionImageInput;
use onecat_vision::VisionModelMetadata;
use tokio::sync::Semaphore;

use crate::chat_template::{ImagePart, MediaPart, VisionPixelBounds};
use crate::media_policy::MediaSecurityPolicy;

use super::{
    DecodedMedia, decode_media_part_unprepared, reserve_decoded_bytes, run_bounded_blocking,
    vision_expand,
};

/// RAM for prepared pictures together with the payloads they are found by.
const PICTURE_CACHE_BYTES: usize = 1 << 30;

/// What one picture or video becomes in a prompt, counted from its own first token.
#[derive(Debug, Clone)]
pub struct PreparedPicture {
    pub(super) tokens: Vec<i32>,
    pub(super) input: VisionImageInput,
    pub(super) grid_thw: [i32; 3],
    /// RGB bytes before the resize: what the per-request limit counts, prepared before or not.
    pub(super) decoded_bytes: usize,
}

#[derive(Debug)]
struct Slot {
    bounds: VisionPixelBounds,
    picture: Arc<PreparedPicture>,
    bytes: usize,
    used: u64,
}

#[derive(Debug, Default)]
struct Slots {
    by_payload: HashMap<Box<str>, Slot>,
    bytes: usize,
    clock: u64,
}

/// Prepared pictures of one served model, found by the exact text the client sent. The least
/// recently used ones go when the RAM is full.
#[derive(Debug)]
pub struct PictureCache {
    capacity: usize,
    slots: Mutex<Slots>,
}

impl Default for PictureCache {
    fn default() -> Self {
        Self::with_capacity(PICTURE_CACHE_BYTES)
    }
}

impl PictureCache {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            slots: Mutex::default(),
        }
    }

    pub(super) fn get(
        &self,
        payload: &str,
        bounds: VisionPixelBounds,
    ) -> Option<Arc<PreparedPicture>> {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.clock += 1;
        let now = slots.clock;
        let slot = slots.by_payload.get_mut(payload)?;
        if slot.bounds != bounds {
            return None;
        }
        slot.used = now;
        Some(Arc::clone(&slot.picture))
    }

    pub(super) fn insert(
        &self,
        payload: &str,
        bounds: VisionPixelBounds,
        picture: &Arc<PreparedPicture>,
    ) {
        let bytes = payload.len()
            + picture.input.image.data.len()
            + picture.tokens.len() * size_of::<i32>();
        if bytes > self.capacity {
            return;
        }
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.clock += 1;
        let slot = Slot {
            bounds,
            picture: Arc::clone(picture),
            bytes,
            used: slots.clock,
        };
        slots.bytes += bytes;
        if let Some(old) = slots.by_payload.insert(payload.into(), slot) {
            slots.bytes -= old.bytes;
        }
        while slots.bytes > self.capacity {
            let oldest = slots.by_payload.iter().min_by_key(|(_, s)| s.used);
            let Some(key) = oldest.map(|(k, _)| k.clone()) else {
                break;
            };
            if let Some(old) = slots.by_payload.remove(&key) {
                slots.bytes -= old.bytes;
            }
        }
    }
}

/// The text a picture that came inside the request is found by. `None` for a URL or a file: what
/// is behind those can change.
fn inline_payload(part: &ImagePart) -> Option<&str> {
    if part.raw_bytes.is_some() {
        return None;
    }
    part.base64_data
        .as_deref()
        .or_else(|| part.url.as_deref().filter(|u| u.starts_with("data:")))
}

/// Where the pictures inside a request are looked up, and how new ones are prepared.
#[derive(Debug, Clone, Copy)]
pub(super) struct PictureDesk<'a> {
    pub(super) cache: &'a PictureCache,
    pub(super) meta: &'a VisionModelMetadata,
    pub(super) request_bounds: VisionPixelBounds,
}

/// Decodes one part; a picture inside the request comes from the cache when it was sent before.
pub(super) async fn decode_media_part_bounded(
    part: &MediaPart,
    http: &reqwest::Client,
    policy: &MediaSecurityPolicy,
    fetch_sem: &Semaphore,
    decoded_budget: &AtomicUsize,
    max_decoded_bytes: usize,
    desk: Option<PictureDesk<'_>>,
) -> Result<DecodedMedia> {
    let sent = match part {
        MediaPart::Image { part, bounds } => inline_payload(part).zip(Some(*bounds)),
        _ => None,
    };
    let Some((desk, (payload, bounds))) = desk.zip(sent) else {
        return decode_media_part_unprepared(
            part,
            http,
            policy,
            fetch_sem,
            decoded_budget,
            max_decoded_bytes,
        )
        .await;
    };
    let bounds = bounds.or(desk.request_bounds);
    if let Some(picture) = desk.cache.get(payload, bounds) {
        reserve_decoded_bytes(decoded_budget, picture.decoded_bytes, max_decoded_bytes)?;
        return Ok(DecodedMedia::Prepared(picture));
    }
    let decoded = decode_media_part_unprepared(
        part,
        http,
        policy,
        fetch_sem,
        decoded_budget,
        max_decoded_bytes,
    )
    .await?;
    let DecodedMedia::Image { image, .. } = decoded else {
        return Ok(decoded);
    };
    let eff = bounds.apply_to(desk.meta)?;
    let picture = Arc::new(
        run_bounded_blocking(move || vision_expand::prepare_media_item(false, vec![image], &eff))
            .await?,
    );
    desk.cache.insert(payload, bounds, &picture);
    Ok(DecodedMedia::Prepared(picture))
}

#[cfg(test)]
mod tests {
    use onecat_vision::RgbImage;

    use super::*;

    fn picture(edge: usize) -> Arc<PreparedPicture> {
        let image = RgbImage::solid(edge, edge, [1, 2, 3]).unwrap();
        Arc::new(PreparedPicture {
            tokens: Vec::new(),
            input: VisionImageInput::new(image, 7, 0, 0),
            grid_thw: [1, 1, 1],
            decoded_bytes: 0,
        })
    }

    #[test]
    fn a_picture_is_found_by_its_text_and_bounds() {
        let cache = PictureCache::default();
        let (any, small) = (
            VisionPixelBounds::default(),
            VisionPixelBounds {
                min_pixels: None,
                max_pixels: Some(1024),
            },
        );
        let p = picture(8);
        assert!(cache.get("a", any).is_none());
        cache.insert("a", any, &p);
        assert!(Arc::ptr_eq(&cache.get("a", any).unwrap(), &p));
        assert!(cache.get("b", any).is_none());
        assert!(cache.get("a", small).is_none());
        let q = picture(4);
        cache.insert("a", small, &q);
        assert!(Arc::ptr_eq(&cache.get("a", small).unwrap(), &q));
    }

    #[test]
    fn the_least_recently_used_pictures_go_first() {
        let any = VisionPixelBounds::default();
        let p = picture(10); // 300 bytes and its one-letter payload
        let cache = PictureCache::with_capacity(3 * 301);
        for key in ["a", "b", "c"] {
            cache.insert(key, any, &p);
        }
        assert!(cache.get("a", any).is_some());
        cache.insert("d", any, &p);
        assert!(cache.get("b", any).is_none());
        for key in ["a", "c", "d"] {
            assert!(cache.get(key, any).is_some(), "{key}");
        }
        cache.insert("d", any, &p); // the same again takes no more room
        assert!(cache.get("a", any).is_some());
        cache.insert("e", any, &picture(100)); // larger than the whole cache
        assert!(cache.get("e", any).is_none());
        assert!(cache.get("a", any).is_some());
    }

    #[test]
    fn only_pictures_inside_the_request_have_a_payload() {
        let part = |url: Option<&str>, b64: Option<&str>| ImagePart {
            url: url.map(Into::into),
            media_type: None,
            decoded_bytes: None,
            raw_bytes: None,
            base64_data: b64.map(Into::into),
        };
        assert_eq!(inline_payload(&part(None, Some("QUJD"))), Some("QUJD"));
        let data = "data:image/png;base64,QUJD";
        assert_eq!(inline_payload(&part(Some(data), None)), Some(data));
        assert_eq!(inline_payload(&part(Some("https://a/b.png"), None)), None);
        assert_eq!(inline_payload(&part(Some("file:///b.png"), None)), None);
    }
}
