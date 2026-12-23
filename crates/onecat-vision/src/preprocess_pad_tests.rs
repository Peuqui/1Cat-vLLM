// SPDX-License-Identifier: Apache-2.0
// Tests of the aligned-canvas preprocessing against golden values that were generated once from a
// reference image processor (CPU) on the synthetic images defined below; the `note` of
// `preprocess_golden.json` names it and holds the recipe.

use serde_json::Value;

use crate::preprocess::{RgbImage, build_rope_2d_tables, fnv1a_64_bytes};

use super::*;

const TESTDATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/glm5_next");

fn hash32(x: u32, y: u32, c: u32) -> u32 {
    let mut v =
        x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ c.wrapping_mul(0xC2B2_AE3D);
    v ^= v >> 15;
    v = v.wrapping_mul(0x2C1B_3C6D);
    v ^= v >> 12;
    v = v.wrapping_mul(0x297A_2D39);
    v ^ (v >> 15)
}

/// Same formula as `synthetic_image` of the golden generator: blocky noise over a gradient.
fn synthetic_image(width: usize, height: usize) -> RgbImage {
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3usize {
                let noise = hash32((x >> 1) as u32, (y >> 1) as u32, c as u32) & 0xFF;
                let gradient = ((x * 255 / width + y * 255 / height + c * 61) % 256) as u32;
                data.push(((noise + 3 * gradient) >> 2) as u8);
            }
        }
    }
    RgbImage::new(width, height, data).unwrap()
}

fn glm_config() -> PadResizeConfig {
    PadResizeConfig::from_metadata(&crate::glm_fixture::metadata().unwrap())
}

fn golden_cases() -> Vec<Value> {
    let raw = std::fs::read_to_string(format!("{TESTDATA}/preprocess_golden.json")).unwrap();
    let golden: Value = serde_json::from_str(&raw).unwrap();
    golden["cases"].as_array().unwrap().clone()
}

fn dim(case: &Value, key: &str) -> usize {
    case[key].as_u64().unwrap() as usize
}

#[test]
fn glm_plan_matches_the_golden_grid_and_token_count() {
    let cfg = glm_config();
    let cases = golden_cases();
    assert_eq!(cases.len(), 10);
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let plan = plan_pad_resize(dim(case, "height"), dim(case, "width"), &cfg).unwrap();
        let grid = case["grid_thw"].as_array().unwrap();
        assert_eq!(grid[0].as_u64(), Some(1), "{name}");
        assert_eq!(
            plan.grid_h as u64,
            grid[1].as_u64().unwrap(),
            "{name} grid_h"
        );
        assert_eq!(
            plan.grid_w as u64,
            grid[2].as_u64().unwrap(),
            "{name} grid_w"
        );
        assert_eq!(
            (plan.canvas_h, plan.canvas_w),
            (dim(case, "canvas_h"), dim(case, "canvas_w")),
            "{name}"
        );
        assert_eq!(
            plan.num_merged_tokens(),
            dim(case, "tokens"),
            "{name} tokens"
        );
        assert!(
            plan.num_merged_tokens() <= 8000,
            "{name} exceeds the checkpoint token budget"
        );
    }
}

#[test]
fn glm_canvas_matches_the_golden_pixels() {
    let cfg = glm_config();
    for case in &golden_cases() {
        let name = case["name"].as_str().unwrap();
        let (w, h) = (dim(case, "width"), dim(case, "height"));
        let plan = plan_pad_resize(h, w, &cfg).unwrap();
        let canvas = render_pad_canvas(&synthetic_image(w, h), &plan).unwrap();
        assert_eq!(
            (canvas.height, canvas.width),
            (dim(case, "canvas_h"), dim(case, "canvas_w")),
            "{name}"
        );
        for s in case["samples"].as_array().unwrap() {
            let s: Vec<usize> = s
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let at = (s[0] * canvas.width + s[1]) * 3;
            assert_eq!(
                &canvas.data[at..at + 3],
                [s[2] as u8, s[3] as u8, s[4] as u8],
                "{name} sample at y={} x={}",
                s[0],
                s[1]
            );
        }
        assert_eq!(
            fnv1a_64_bytes(&canvas.data),
            case["fnv1a64"].as_u64().unwrap(),
            "{name} canvas hash"
        );
    }
}

#[test]
fn glm_extreme_aspect_ratio_keeps_grid_and_rope_tables() {
    let cfg = glm_config();
    for (h, w) in [(20, 200_000), (200_000, 20)] {
        let plan = plan_pad_resize(h, w, &cfg).unwrap();
        assert_eq!(
            (plan.grid_h.min(plan.grid_w), plan.grid_h.max(plan.grid_w)),
            (2, 14_286)
        );
        assert_eq!(plan.num_merged_tokens(), 7_143);
        // The rotary tables follow the real grid, so a side far beyond any fixed table size works in
        // the planner. A client image with such a side is refused when decoded (`MAX_IMAGE_DIM`).
        let rope =
            build_rope_2d_tables(&[(plan.grid_h, plan.grid_w)], 64, 2, 10_000.0, true).unwrap();
        assert_eq!(rope.total_tokens, 2 * 14_286);
    }
}

/// Over the pixel budget the canvas is the largest proportional one whose sides, rounded up to the
/// alignment, still fit. The search is checked against a scan of every content height, on sizes
/// whose sides are no multiples of the alignment.
#[test]
fn an_image_over_the_budget_gets_the_largest_aligned_canvas_that_fits() {
    let cfg = glm_config();
    let factor = cfg.patch_size * cfg.merge_size * cfg.patch_expand_factor;
    let t = cfg.temporal_patch_size;
    for (h, w) in [
        (3001, 4003),
        (4003, 3001),
        (5003, 2999),
        (2999, 5003),
        (2500, 7001),
        (7001, 2500),
    ] {
        assert!(t * h * w > cfg.max_pixels, "{h}x{w} is within the budget");
        let plan = plan_pad_resize(h, w, &cfg).unwrap();
        let fits = |content_h: usize| {
            let content_w = (w * content_h / h).max(1);
            let aligned = (
                content_h.div_ceil(factor) * factor,
                content_w.div_ceil(factor) * factor,
            );
            (t * aligned.0 * aligned.1 <= cfg.max_pixels).then_some(aligned)
        };
        let want = (1..=h).rev().find_map(fits).unwrap();
        assert_eq!((plan.canvas_h, plan.canvas_w), want, "{h}x{w}");
        assert!(
            plan.content_h <= plan.canvas_h && plan.content_w <= plan.canvas_w,
            "{h}x{w}: content {}x{} outside the canvas",
            plan.content_h,
            plan.content_w
        );
    }
}

#[test]
fn glm_plan_rejects_unusable_bounds() {
    let mut cfg = glm_config();
    cfg.min_pixels = cfg.max_pixels + 1;
    assert!(plan_pad_resize(100, 100, &cfg).is_err());
    let mut cfg = glm_config();
    cfg.max_pixels = 28 * 28;
    assert!(plan_pad_resize(5000, 5000, &cfg).is_err());
}

#[test]
fn stretch_mode_fills_the_canvas_without_padding() {
    let mut cfg = glm_config();
    cfg.mode = ResizeMode::Stretch;
    let plan = plan_pad_resize(100, 150, &cfg).unwrap();
    assert_eq!(
        (plan.content_h, plan.content_w),
        (plan.canvas_h, plan.canvas_w)
    );
    assert_eq!(ResizeMode::parse("resize").unwrap(), ResizeMode::Stretch);
    assert!(ResizeMode::parse("crop").is_err());
}
