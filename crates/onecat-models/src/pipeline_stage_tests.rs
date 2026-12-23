// SPDX-License-Identifier: Apache-2.0
// The family-to-runner dispatch of the pipeline engine: which stage runner type a model config
// selects. No GPU; only the selection, `build` is never called.

use anyhow::Result;
use onecat_plan::fixtures::{deepseek_config, glm_config};
use onecat_plan::{ModelConfig, ModelFamily};

use crate::{
    PipelineStage, PipelineStageVisitor, StageBuilder, check_stage_devices, visit_pipeline_stage,
};

/// Names the runner type the dispatch picked.
struct TypeName;

impl PipelineStageVisitor for TypeName {
    type Output = &'static str;

    fn visit<R: PipelineStage + 'static>(self, _build: StageBuilder<R>) -> &'static str {
        std::any::type_name::<R>()
    }
}

#[test]
fn glm_selects_the_glm_runner() -> Result<()> {
    let name = visit_pipeline_stage(&glm_config()?, TypeName)?;
    assert!(name.ends_with("glm5::runner::Glm5Runner"), "{name}");
    Ok(())
}

#[test]
fn deepseek_selects_the_deepseek_runner() -> Result<()> {
    let name = visit_pipeline_stage(&deepseek_config()?, TypeName)?;
    assert!(name.ends_with("DeepseekV41Rank"), "{name}");
    Ok(())
}

#[test]
fn a_family_without_stage_runner_is_refused_by_name() -> Result<()> {
    let cfg = ModelConfig {
        family: ModelFamily::Qwen35Dense,
        ..deepseek_config()?
    };
    let err = visit_pipeline_stage(&cfg, TypeName).unwrap_err();
    assert!(err.to_string().contains("Qwen35Dense"), "{err}");
    Ok(())
}

/// The families without a rule take any cards; no card is queried (the numbers name no card).
#[test]
fn a_family_without_a_stage_rule_accepts_any_cards() -> Result<()> {
    check_stage_devices(&deepseek_config()?, &[900, 901])
}

/// A GLM stage of a V100 and an RTX is refused by the check the stage worker calls; two V100
/// are accepted. Cards in PCI order: 3 and 4 are V100, 0 and 2 are RTX 8000.
#[test]
#[ignore = "needs a V100 pair (3,4) and an RTX (0): gpu_lock.sh 0,3,4"]
fn a_glm_stage_of_mixed_architectures_is_refused() -> Result<()> {
    let cfg = glm_config()?;
    check_stage_devices(&cfg, &[3, 4])?;
    let err = check_stage_devices(&cfg, &[3, 0]).unwrap_err();
    assert!(err.to_string().contains("different architectures"), "{err}");
    Ok(())
}
