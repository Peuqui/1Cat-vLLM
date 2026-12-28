// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests of status.rs.

use super::*;

#[test]
fn context_budget_uses_remaining_context_by_default() {
    assert_eq!(
        resolve_context_budget(2000, None, 262_144, None).unwrap(),
        260_144
    );
    assert_eq!(
        resolve_context_budget(2000, None, 262_144, Some(8192)).unwrap(),
        8192
    );
    assert_eq!(
        resolve_context_budget(260_000, Some(8192), 262_144, None).unwrap(),
        2144
    );
    assert_eq!(
        resolve_context_budget(100, Some(512), 262_144, None).unwrap(),
        512
    );
}

#[test]
fn context_budget_rejects_prompt_at_or_above_limit() {
    let err = resolve_context_budget(32_768, Some(16), 32_768, None).unwrap_err();
    assert_eq!(err.prompt_tokens, 32_768);
    assert_eq!(err.max_context, 32_768);
    assert!(err.message().contains("32768"));
    assert_eq!(err.into_openai_response().status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        err.into_anthropic_response().status(),
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn test_rsi0030_structured_json_preserves_high_precision_numbers() {
    use crate::grammar::{JsonSchemaCompiler, JsonSchemaSpec, ResponseFormat};

    let json_obj = JsonSchemaCompiler::compile(&ResponseFormat::JsonObject)
        .unwrap()
        .unwrap();
    let loose_int = JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
        json_schema: Some(Box::new(JsonSchemaSpec {
            name: "ledger".to_string(),
            description: None,
            schema: json!({
                "type": "object",
                "properties": {"ref": {"type": "integer"}},
                "required": ["ref"],
                "additionalProperties": false
            }),
            strict: false,
        })),
        name: None,
        description: None,
        schema: None,
        strict: None,
    })
    .unwrap()
    .unwrap();
    let strict_int = JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
        json_schema: Some(Box::new(JsonSchemaSpec {
            name: "ledger".to_string(),
            description: None,
            schema: json!({
                "type": "object",
                "properties": {"ref": {"type": "integer"}},
                "required": ["ref"],
                "additionalProperties": false
            }),
            strict: true,
        })),
        name: None,
        description: None,
        schema: None,
        strict: None,
    })
    .unwrap()
    .unwrap();
    let loose_num = JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
        json_schema: Some(Box::new(JsonSchemaSpec {
            name: "ledger".to_string(),
            description: None,
            schema: json!({
                "type": "object",
                "properties": {"ref": {"type": "number"}},
                "required": ["ref"],
                "additionalProperties": false
            }),
            strict: false,
        })),
        name: None,
        description: None,
        schema: None,
        strict: None,
    })
    .unwrap()
    .unwrap();

    // > u64::MAX, < i64::MIN, and > 2^53 integers stay byte-for-byte exact.
    for raw in [
        r#"{"ref":18446744073709551617}"#,
        r#"{"ref":-9223372036854775809}"#,
        r#"{"ref":9007199254740993}"#,
    ] {
        for c in [&json_obj, &loose_int, &strict_int] {
            let mut content = raw.to_string();
            finalize_structured_content(c, &mut content, "test");
            assert_eq!(content, raw);
        }
    }

    // High-precision decimals, exponents, and nested arrays/objects stay byte-for-byte exact.
    let long_dec = r#"{"ref":392767522107398.7500031}"#;
    for c in [&json_obj, &loose_num] {
        let mut content = long_dec.to_string();
        finalize_structured_content(c, &mut content, "test");
        assert_eq!(content, long_dec);
    }
    let nested = r#"{"outer":{"ids":[18446744073709551617,-9223372036854775809],"vals":[392767522107398.7500031,1.234567890123456789e-25],"quoted":"73194681231709123344"}}"#;
    let mut nested_out = nested.to_string();
    finalize_structured_content(&json_obj, &mut nested_out, "test");
    assert_eq!(nested_out, nested);
    // Non-strict markdown fence is stripped while still preserving all numeric digits.
    let mut fenced = "```json\n{\"ref\":18446744073709551617}\n```".to_string();
    finalize_structured_content(&json_obj, &mut fenced, "test");
    assert_eq!(fenced, r#"{"ref":18446744073709551617}"#);
    // Invalid/truncated JSON is left untouched cleanly.
    let mut bad = r#"{"ref":18446744073709551617"#.to_string();
    finalize_structured_content(&json_obj, &mut bad, "test");
    assert_eq!(bad, r#"{"ref":18446744073709551617"#);
}
