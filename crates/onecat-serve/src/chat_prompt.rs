// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! From a rendered chat to the tokens and pictures of a request, for every endpoint that takes messages.

use std::time::Instant;

use onecat_engine::VisionImageInput;

use crate::ServeState;
use crate::chat_template::{RenderedPrompt, TemplateMessage};
use crate::otel::ActiveRequestSpan;
use crate::vision_input::{
    VisionPixelBounds, collect_message_media_ordered, has_media, prepare_media_prompt_async,
    vision_expand::encode_rendered_text_safe,
};

/// Messages and the prompt text the chat template made of them.
pub(crate) struct RenderedChat<'a> {
    pub messages: &'a [TemplateMessage],
    pub rendered: &'a RenderedPrompt,
    pub request_bounds: VisionPixelBounds,
}

pub(crate) struct EncodedChatPrompt {
    pub prompt_tokens: Vec<i32>,
    pub vision_images: Vec<VisionImageInput>,
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    pub mrope_position_delta: i32,
}

pub(crate) async fn encode_chat_prompt(
    state: &ServeState,
    span: &ActiveRequestSpan,
    chat: &RenderedChat<'_>,
) -> Result<EncodedChatPrompt, String> {
    let started = Instant::now();
    if has_media(chat.messages) {
        let media_parts =
            collect_message_media_ordered(chat.messages, chat.rendered.message_order.as_deref());
        let p = prepare_media_prompt_async(
            state,
            &media_parts,
            &chat.rendered.text,
            chat.request_bounds,
        )
        .await
        .map_err(|e| e.to_string())?;
        span.record_vision_decode(started.elapsed());
        Ok(EncodedChatPrompt {
            prompt_tokens: p.prompt_tokens,
            vision_images: p.vision_images,
            mrope_positions: (!p.mrope_positions.is_empty()).then_some(p.mrope_positions),
            mrope_position_delta: p.mrope_position_delta,
        })
    } else {
        let prompt_tokens = encode_rendered_text_safe(&state.engine, &chat.rendered.text, true)
            .map_err(|e| e.to_string())?;
        span.record_tokenize(started.elapsed());
        Ok(EncodedChatPrompt {
            prompt_tokens,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
        })
    }
}
