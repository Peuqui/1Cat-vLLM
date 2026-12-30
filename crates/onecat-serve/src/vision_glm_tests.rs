// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM image prompts. Decision: the generic placeholder path stays. The checkpoint's chat template
// receives the placeholder as plain string content and prints it verbatim (its list-content branch
// would print `<|begin_of_image|><|image|><|end_of_image|>`, which the tokenizer turns into three
// single tokens and would still need a second, GLM-only expansion step). The shared expansion then
// replaces the placeholder by image_start_token_id, N x image_token_id, image_end_token_id taken
// from the checkpoint's config.json, which is exactly the V1 token sequence.
//
// The checkpoint's chat template is in `testdata/chat_templates`.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use onecat_vision::VisionModelMetadata;
use serde_json::json;

use super::*;
use crate::chat_template::{
    ChatTemplateRenderer, MediaPart, RenderOptions, TemplateFamily, TemplateFunctionCall,
    TemplateMessage, TemplateToolCall, extract_content_and_images,
};
use crate::media_parse::parse_image_url;
use crate::vision_input::collect_message_media_ordered;

const GLM_TEMPLATE: &str = include_str!("../testdata/chat_templates/glm-5.3-flash.jinja");

const IMAGE_START_TOKEN_ID: i32 = 154830;
const IMAGE_END_TOKEN_ID: i32 = 154831;
const IMAGE_TOKEN_ID: i32 = 154854;

/// Reference text of the same turn rendered by the checkpoint's template under jinja2 (V1 stack),
/// with the template's `<|begin_of_image|><|image|><|end_of_image|>` shown as the generic placeholder.
fn expected_prompt_text() -> String {
    format!(
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>{VISION_PLACEHOLDER}Was ist das?<|assistant|><think>"
    )
}

fn char_tokens(text: &str) -> Result<Vec<i32>> {
    Ok(text.chars().map(|c| c as i32).collect())
}

/// The keys the GLM resolver reads from the checkpoint's files.
const CONFIG: &str = include_str!("../../onecat-vision/testdata/glm5_next/config.json");
const PROCESSOR: &str =
    include_str!("../../onecat-vision/testdata/glm5_next/processor_config.json");

/// The metadata of a directory that holds those files.
fn glm_metadata() -> VisionModelMetadata {
    // Tests run side by side in one process: each call needs a directory of its own.
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let name = format!("onecat-serve-glm-{}-{call}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, content) in [
        ("config.json", CONFIG),
        ("processor_config.json", PROCESSOR),
    ] {
        std::fs::write(dir.join(name), content).unwrap();
    }
    let meta = VisionModelMetadata::from_model_dirs(&dir, Path::new(""), true);
    std::fs::remove_dir_all(&dir).unwrap();
    meta.unwrap()
}

/// Renders the user turn "image, then text" with the checkpoint's template.
fn render_image_turn() -> String {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(GLM_TEMPLATE),
        "",
        "<|endoftext|>",
        TemplateFamily::detect("glm5_next", ""),
    )
    .unwrap();
    assert!(
        renderer.has_hf_template(),
        "the GLM template must compile; no silent fallback to ChatML"
    );

    let content = json!([
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "Was ist das?"}
    ]);
    let (text, parts) = extract_content_and_images(Some(&content));
    assert_eq!(parts.len(), 1);
    let opts = RenderOptions {
        add_generation_prompt: true,
        ..RenderOptions::default()
    };
    renderer
        .render(&[TemplateMessage::simple("user", text)], &opts)
        .unwrap()
        .text
}

#[test]
fn glm_conversation_with_image_expands_to_checkpoint_image_tokens() {
    let meta = glm_metadata();
    let rendered = render_image_turn();

    let image = RgbImage::solid(1400, 700, [10, 20, 30]).unwrap();
    let bounds = VisionPixelBounds::default();
    let prepared = expand_media_prompt_with(
        &rendered,
        vec![DecodedMedia::Image { image, bounds }],
        &meta,
        bounds,
        char_tokens,
    )
    .unwrap();

    // 1400x700 is aligned to 28: 50 x 25 merged positions = grid (100 x 50) / 4.
    let n_image_tokens = 50 * 25;
    let (head, tail) = rendered.split_once(VISION_PLACEHOLDER).unwrap();
    let mut expected: Vec<i32> = head.chars().map(|c| c as i32).collect();
    expected.push(IMAGE_START_TOKEN_ID);
    expected.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, n_image_tokens));
    expected.push(IMAGE_END_TOKEN_ID);
    expected.extend(tail.chars().map(|c| c as i32));
    assert_eq!(prepared.prompt_tokens, expected);

    let entry = &prepared.vision_images[0];
    assert_eq!(
        (entry.token_offset, entry.num_vision_tokens),
        (head.chars().count() + 1, n_image_tokens)
    );
    assert_eq!(entry.grid_thw, Some([1, 25, 50]));
    assert!(
        prepared.mrope_positions.is_empty() && prepared.mrope_position_delta == 0,
        "GLM uses 1D positions"
    );
}

/// The checkpoint's template prints the placeholder of a string content verbatim.
#[test]
fn glm_checkpoint_template_prints_the_placeholder_verbatim() {
    assert_eq!(render_image_turn(), expected_prompt_text());
}

/// Image tokens of one `w` x `h` picture under the pixel bounds of a request.
fn tokens_of(w: usize, h: usize, min_pixels: Option<usize>, max_pixels: Option<usize>) -> usize {
    let meta = glm_metadata();
    let image = RgbImage::solid(w, h, [10, 20, 30]).unwrap();
    let bounds = VisionPixelBounds {
        min_pixels,
        max_pixels,
    };
    let prepared = expand_media_prompt_with(
        VISION_PLACEHOLDER,
        vec![DecodedMedia::Image { image, bounds }],
        &meta,
        VisionPixelBounds::default(),
        char_tokens,
    )
    .unwrap();
    prepared.vision_images[0].num_vision_tokens
}

/// The checkpoint's `max_image_tokens` bounds every picture: a request cannot raise it.
#[test]
fn a_request_cannot_raise_a_glm_picture_above_the_reserved_tokens() {
    assert!(tokens_of(4000, 3000, None, Some(16_777_216)) <= 8000);
}

/// 1 000 000 pixels of one picture are about 1275 patches of 28 x 28, not half of that.
#[test]
fn glm_max_pixels_counts_the_pixels_of_the_picture() {
    let tokens = tokens_of(4000, 3000, None, Some(1_000_000));
    assert!((1150..=1275).contains(&tokens), "{tokens} tokens");
}

/// The checkpoint's `min_image_tokens` is a floor a request cannot go under.
#[test]
fn a_request_cannot_shrink_a_glm_picture_below_min_image_tokens() {
    assert_eq!(
        tokens_of(28, 28, Some(784), None),
        tokens_of(28, 28, None, None)
    );
    assert!(tokens_of(28, 28, Some(784), Some(784)) >= 16);
}

/// The checkpoint's template sorts tool results into the order of their calls; each picture has
/// to stay with its own result. With ids it cannot sort by, it keeps the arrival order.
#[test]
fn glm_tool_result_pictures_follow_the_order_the_template_prints() {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(GLM_TEMPLATE),
        "",
        "<|endoftext|>",
        TemplateFamily::detect("glm5_next", ""),
    )
    .unwrap();
    let call = |id: &str| TemplateToolCall {
        id: id.to_string(),
        kind: "function".to_string(),
        function: TemplateFunctionCall {
            name: "look".to_string(),
            arguments: json!({}),
        },
    };
    let result = |id: Option<&str>, name: &str| {
        let mut message = TemplateMessage::simple("tool", format!("{name}:{VISION_PLACEHOLDER}"));
        message.tool_call_id = id.map(str::to_string);
        message.media.push(MediaPart::Image {
            part: parse_image_url(&format!("https://example.com/{name}.png")),
            bounds: VisionPixelBounds::default(),
        });
        message
    };
    // The results arrive as b, a.
    for (b_id, a_id, printed) in [
        (Some("c2"), Some("c1"), ["a", "b"]),
        (Some("c1"), Some("c1"), ["b", "a"]),
        (None, Some("c1"), ["b", "a"]),
    ] {
        let mut calls = TemplateMessage::simple("assistant", "");
        calls.tool_calls = Some(vec![call("c1"), call("c2")]);
        let messages = [
            TemplateMessage::simple("user", "compare"),
            calls,
            result(b_id, "b"),
            result(a_id, "a"),
        ];
        let out = renderer
            .render(&messages, &RenderOptions::default())
            .unwrap();
        assert!(
            out.text.contains(&format!(
                "<tool_response>{}:{VISION_PLACEHOLDER}</tool_response><tool_response>{}:",
                printed[0], printed[1]
            )),
            "{b_id:?} {a_id:?}: {}",
            out.text
        );
        let urls: Vec<String> =
            collect_message_media_ordered(&messages, out.message_order.as_deref())
                .iter()
                .map(|media| match media {
                    MediaPart::Image { part, .. } => part.url.clone().unwrap(),
                    other => panic!("expected a picture, got {other:?}"),
                })
                .collect();
        assert_eq!(
            urls,
            printed.map(|name| format!("https://example.com/{name}.png")),
            "{b_id:?} {a_id:?}"
        );
    }
}

/// A `min_pixels` of the request can enlarge the content without changing the canvas: the two
/// pictures differ, so their hashes must.
#[test]
fn glm_content_hash_covers_the_content_size_within_the_canvas() {
    let meta = glm_metadata();
    let prepared = |min_pixels: Option<usize>| {
        let image = RgbImage::solid(113, 113, [10, 20, 30]).unwrap();
        let bounds = VisionPixelBounds {
            min_pixels,
            max_pixels: None,
        };
        let out = expand_media_prompt_with(
            VISION_PLACEHOLDER,
            vec![DecodedMedia::Image { image, bounds }],
            &meta,
            VisionPixelBounds::default(),
            char_tokens,
        )
        .unwrap();
        out.vision_images[0].clone()
    };
    let (kept, enlarged) = (prepared(None), prepared(Some(15_000)));
    assert_eq!(kept.grid_thw, enlarged.grid_thw);
    assert_eq!(
        (kept.image.width, kept.image.height),
        (enlarged.image.width, enlarged.image.height)
    );
    assert_ne!(kept.image.data, enlarged.image.data);
    assert_ne!(kept.content_hash, enlarged.content_hash);
}
