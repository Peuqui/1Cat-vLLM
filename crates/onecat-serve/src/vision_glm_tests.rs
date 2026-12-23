// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM image prompts. Decision: the generic placeholder path stays. The checkpoint's chat template
// receives the placeholder as plain string content and prints it verbatim (its list-content branch
// would print `<|begin_of_image|><|image|><|end_of_image|>`, which the tokenizer turns into three
// single tokens and would still need a second, GLM-only expansion step). The shared expansion then
// replaces the placeholder by image_start_token_id, N x image_token_id, image_end_token_id taken
// from the checkpoint's config.json, which is exactly the V1 token sequence.
//
// The checkpoint's files are not shipped. The first test renders a short template written for it,
// which prints a turn the way the checkpoint's template does, and reads the values of the
// checkpoint's config files from the constants below; the second one renders the checkpoint's own
// template and runs only where the checkpoint is (`GLM_CHECKPOINT_DIR`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use onecat_vision::VisionModelMetadata;
use serde_json::json;

use super::*;
use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage,
    extract_content_and_images,
};

/// A turn as the checkpoint's template prints it for string content: the reasoning effort as the
/// system line, then every message behind its role token.
const SHORT_TEMPLATE: &str = "[gMASK]<sop><|system|>Reasoning Effort: Max\
{%- for m in messages -%}<|{{ m.role }}|>{{ m.content }}{%- endfor -%}\
{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}";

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

/// The metadata of a directory that holds the keys the GLM resolver reads from the checkpoint's
/// `config.json` and `processor_config.json`.
fn glm_metadata() -> VisionModelMetadata {
    // One directory per call: the tests run in parallel and each removes its own.
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "onecat-serve-glm-{}-{}",
        std::process::id(),
        CALLS.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, content: serde_json::Value| {
        std::fs::write(dir.join(name), serde_json::to_vec(&content).unwrap()).unwrap();
    };
    write(
        "config.json",
        json!({
            "model_type": "glm5_next",
            "image_start_token_id": IMAGE_START_TOKEN_ID,
            "image_end_token_id": IMAGE_END_TOKEN_ID,
            "image_token_id": IMAGE_TOKEN_ID,
            "vision_config": {
                "model_type": "glm5_next_vision",
                "patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        }),
    );
    write(
        "processor_config.json",
        json!({
            "image_processor": {
                "patch_expand_factor": 1,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "patch_size": 14,
                "min_image_tokens": 16,
                "max_image_tokens": 8000
            }
        }),
    );
    let meta = VisionModelMetadata::from_model_dirs(&dir, Path::new(""));
    std::fs::remove_dir_all(&dir).unwrap();
    meta.unwrap()
}

/// Renders the user turn "image, then text" with `template` and returns the prompt text.
fn render_image_turn(template: &str) -> String {
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(template),
        "",
        "<|endoftext|>",
        TemplateFamily::detect("glm5_next", ""),
    );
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
        .text
}

#[test]
fn glm_conversation_with_image_expands_to_checkpoint_image_tokens() {
    let meta = glm_metadata();
    let rendered = render_image_turn(SHORT_TEMPLATE);
    assert_eq!(rendered, expected_prompt_text());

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

/// The checkpoint's own template compiles and prints the placeholder of a string content verbatim,
/// and the checkpoint's config files resolve to the token ids the test above expands to.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash checkpoint (chat_template.jinja, config.json, processor_config.json)"]
fn glm_checkpoint_template_prints_the_placeholder_verbatim() {
    let checkpoint = PathBuf::from(
        std::env::var_os("GLM_CHECKPOINT_DIR").expect("GLM_CHECKPOINT_DIR is not set"),
    );
    let template = std::fs::read_to_string(checkpoint.join("chat_template.jinja")).unwrap();
    assert_eq!(render_image_turn(&template), expected_prompt_text());

    let meta = VisionModelMetadata::from_model_dirs(&checkpoint, Path::new("")).unwrap();
    assert_eq!(
        (
            meta.vision_start_token_id,
            meta.vision_end_token_id,
            meta.image_token_id
        ),
        (IMAGE_START_TOKEN_ID, IMAGE_END_TOKEN_ID, IMAGE_TOKEN_ID)
    );
}

/// The pixel bounds of a request are image pixels; GLM's canvas budget counts them once per
/// temporal patch and never exceeds the checkpoint's 8000 tokens.
#[test]
fn glm_client_pixel_bounds_are_image_pixels_within_the_checkpoint_budget() {
    let meta = glm_metadata();
    assert_eq!(meta.max_pixels, 12_544_000);
    let apply = |min_pixels, max_pixels| {
        let bounds = VisionPixelBounds {
            min_pixels,
            max_pixels,
        };
        let out = bounds.apply_to(&meta).unwrap();
        (out.min_pixels, out.max_pixels)
    };
    assert_eq!(apply(None, Some(1_000_000)).1, 2_000_000);
    assert_eq!(apply(None, Some(16_777_216)).1, 12_544_000);
    assert_eq!(apply(Some(500_000), None).0, 1_000_000);
    assert_eq!(apply(None, None), (meta.min_pixels, meta.max_pixels));
}
