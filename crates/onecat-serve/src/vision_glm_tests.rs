// SPDX-License-Identifier: Apache-2.0
// GLM image prompts. Decision: the generic placeholder path stays. The checkpoint's chat template
// receives the placeholder as plain string content and prints it verbatim (its list-content branch
// would print `<|begin_of_image|><|image|><|end_of_image|>`, which the tokenizer turns into three
// single tokens and would still need a second, GLM-only expansion step). The shared expansion then
// replaces the placeholder by image_start_token_id, N x image_token_id, image_end_token_id taken
// from the checkpoint's config.json, which is exactly the V1 token sequence.

use std::path::Path;

use onecat_vision::VisionModelMetadata;
use serde_json::json;

use super::*;
use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage,
    extract_content_and_images,
};

const GLM_TESTDATA: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../onecat-vision/testdata/glm5_next"
);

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

#[test]
fn glm_conversation_with_image_expands_to_checkpoint_image_tokens() {
    let meta =
        VisionModelMetadata::from_model_dirs(Path::new(GLM_TESTDATA), Path::new("")).unwrap();
    let template = std::fs::read_to_string(format!("{GLM_TESTDATA}/chat_template.jinja")).unwrap();
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(&template),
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
    let rendered = renderer
        .render(&[TemplateMessage::simple("user", text)], &opts)
        .text;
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
    expected.push(154830);
    expected.extend(std::iter::repeat_n(154854, n_image_tokens));
    expected.push(154831);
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
