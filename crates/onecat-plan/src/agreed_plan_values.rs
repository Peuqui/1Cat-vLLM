// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The values of a plan that every pipeline stage must share with the master and
// that no stage-ready report settles after loading. Every stage process plans on its own; in the
// handshake, before any link between the stages is built, the master refuses a stage whose fixed
// values differ and agrees with all stages on the smallest of each sized value; every process
// whose plan came to more plans again with the agreed values, unless a strict plan would lower a
// value its flag gave it: that process stops, and with it the startup.
//
// Capacity (KV blocks, prefix and GDN slots, graph lengths, captured graphs) is not among them: the
// master takes the minimum of what the stages report when they are ready. Nor is what a process may
// plan differently because no stage sizes anything by the master's: the weight estimate, the usable
// memory (its own `--gpu-memory-util`) and the layer split (the pack decides).

use anyhow::{Result, ensure};

use crate::config::EngineConfig;
use crate::plan::SM70ExecutionPlan;

/// How the stages come to one value.
#[derive(Clone, Copy)]
enum Agreement {
    /// It follows from the packs and the topology; a stage that differs is refused.
    Fixed,
    /// A stage sizes its buffers or numbers its slots by it, and automatic values can differ
    /// between processes; all stages plan again with the smallest, set as `flag`. `given` reads a
    /// value given by its flag (0 when automatic) that a strict plan never alters, as the plan
    /// does on its own; `None` for a value the plan itself lowers to fit.
    Smallest {
        flag: &'static str,
        set: fn(&mut EngineConfig, usize),
        given: Option<fn(&EngineConfig) -> usize>,
    },
}

/// One shared value: its name, how the stages agree on it, where the plan keeps it.
struct SharedValue {
    name: &'static str,
    agreement: Agreement,
    of: fn(&SM70ExecutionPlan) -> usize,
}

/// One line per shared value, in the order of the wire.
const SHARED: [SharedValue; 5] = [
    // KV blocks are addressed by the block tables the master sends to every stage.
    SharedValue {
        name: "block_size",
        agreement: Agreement::Fixed,
        of: |plan| plan.block_size,
    },
    // The master rounds the shared block count to its DCP size; every stage splits its KV by it.
    SharedValue {
        name: "dcp_size",
        agreement: Agreement::Fixed,
        of: |plan| plan.dcp_size,
    },
    // A stage numbers its state slots from it: prefix snapshots start behind its own batch, and the
    // master addresses them behind the smallest batch the stages report.
    SharedValue {
        name: "max_concurrency",
        agreement: Agreement::Smallest {
            flag: "--max-concurrency",
            set: |config, value| config.max_concurrency = value,
            given: Some(|config| config.max_concurrency),
        },
        of: |plan| plan.max_concurrency,
    },
    // A stage sizes its step buffers by it; the master's prefill steps are at most its own.
    SharedValue {
        name: "prefill_chunk",
        agreement: Agreement::Smallest {
            flag: "--prefill-chunk",
            set: |config, value| config.prefill_chunk = value,
            given: None,
        },
        of: |plan| plan.prefill_chunk,
    },
    // A stage sizes the block tables of its sequences by it; the master admits sequences up to its
    // own.
    SharedValue {
        name: "max_context",
        agreement: Agreement::Smallest {
            flag: "--max-context",
            set: |config, value| config.max_context = value,
            given: Some(|config| config.max_context),
        },
        of: |plan| plan.max_context,
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgreedPlanValues {
    values: Vec<u64>,
}

impl AgreedPlanValues {
    /// How many values there are, in the order of the wire.
    pub const COUNT: usize = SHARED.len();

    pub fn of(plan: &SM70ExecutionPlan) -> Self {
        Self {
            values: SHARED.iter().map(|value| (value.of)(plan) as u64).collect(),
        }
    }

    /// The values as another process sent them.
    pub fn from_wire(values: Vec<u64>) -> Result<Self> {
        ensure!(
            values.len() == Self::COUNT,
            "{} shared plan values, expected {}",
            values.len(),
            Self::COUNT
        );
        Ok(Self { values })
    }

    pub fn values(&self) -> &[u64] {
        &self.values
    }

    /// Every fixed value of a stage that differs from the master's, by name with both numbers.
    pub fn fixed_differences(&self, master: &Self) -> Vec<String> {
        self.named_differences(master, |agreement| matches!(agreement, Agreement::Fixed))
    }

    /// Every value of a plan made with the agreed values that still differs from them.
    pub fn differences_from_agreed(&self, agreed: &Self) -> Vec<String> {
        self.named_differences(agreed, |_| true)
    }

    fn named_differences(&self, other: &Self, compared: fn(&Agreement) -> bool) -> Vec<String> {
        SHARED
            .iter()
            .zip(self.values.iter().zip(&other.values))
            .filter(|(value, (ours, theirs))| compared(&value.agreement) && ours != theirs)
            .map(|(value, (ours, theirs))| format!("{} {ours} against {theirs}", value.name))
            .collect()
    }

    /// The values all stages plan with: the master's fixed values (every stage's equal them by
    /// now) and the smallest of each sized value over the master and the downstream `stages`.
    pub fn agree(master: &Self, stages: &[Self]) -> Self {
        let values = stages
            .iter()
            .fold(master.values.clone(), |mut agreed, stage| {
                for ((value, agreed), &theirs) in SHARED.iter().zip(&mut agreed).zip(&stage.values)
                {
                    if matches!(value.agreement, Agreement::Smallest { .. }) {
                        *agreed = (*agreed).min(theirs);
                    }
                }
                agreed
            });
        Self { values }
    }

    /// `config` with every sized value set to the agreed one, as if given by its flag. A strict
    /// plan refuses to lower a value its flag gave `config`, as it refuses to alter it alone.
    pub fn applied_to(&self, config: &EngineConfig) -> Result<EngineConfig> {
        let mut agreed_config = config.clone();
        for (value, &agreed) in SHARED.iter().zip(&self.values) {
            let Agreement::Smallest { flag, set, given } = value.agreement else {
                continue;
            };
            let agreed = agreed as usize;
            if let Some(given) = given {
                let given = given(config);
                ensure!(
                    !config.strict_plan || given <= agreed,
                    "{flag} {given} was given, the PP stages agreed on {agreed}, and a strict plan \
                     never lowers a given value; give every stage the same {flag} or pass \
                     --no-strict to lower it"
                );
            }
            set(&mut agreed_config, agreed);
        }
        Ok(agreed_config)
    }

    /// One line per sized value that the agreement lowers for any of `planned` (stage, values):
    /// the agreed value, its flag, and every stage that planned more, with its number.
    pub fn lowered_for(&self, planned: &[(usize, &Self)]) -> Vec<String> {
        SHARED
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                let Agreement::Smallest { flag, .. } = value.agreement else {
                    return None;
                };
                let agreed = self.values[index];
                let above: Vec<String> = planned
                    .iter()
                    .filter(|(_, values)| values.values[index] > agreed)
                    .map(|(stage, values)| {
                        format!("stage {stage} planned {}", values.values[index])
                    })
                    .collect();
                (!above.is_empty())
                    .then(|| format!("{} {agreed} ({flag}; {})", value.name, above.join(", ")))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Block size 16, DCP 1, eight sequences, prefill steps of 2048, a context of 65536.
    const MASTER: [u64; 5] = [16, 1, 8, 2048, 65536];

    /// The master's values with value `index` replaced by `value`.
    fn with(changes: &[(usize, u64)]) -> AgreedPlanValues {
        let mut values = MASTER;
        for &(index, value) in changes {
            values[index] = value;
        }
        AgreedPlanValues::from_wire(values.to_vec()).unwrap()
    }

    #[test]
    fn only_the_fixed_values_have_to_be_equal_before_the_agreement() {
        let master = with(&[]);
        assert!(master.fixed_differences(&master).is_empty());
        assert_eq!(
            with(&[(0, 32), (1, 4)]).fixed_differences(&master),
            ["block_size 32 against 16", "dcp_size 4 against 1"]
        );
        let sized = with(&[(2, 4), (3, 4096), (4, 32768)]);
        assert!(sized.fixed_differences(&master).is_empty());
        assert_eq!(
            sized.differences_from_agreed(&master),
            [
                "max_concurrency 4 against 8",
                "prefill_chunk 4096 against 2048",
                "max_context 32768 against 65536"
            ]
        );
    }

    #[test]
    fn the_stages_agree_on_the_smallest_of_each_sized_value() {
        let master = with(&[]);
        let first = with(&[(2, 16), (3, 1024)]);
        let second = with(&[(2, 4), (4, 32768)]);
        let agreed = AgreedPlanValues::agree(&master, &[first.clone(), second.clone()]);
        assert_eq!(agreed.values(), [16, 1, 4, 1024, 32768]);
        // Larger values of a stage never raise the agreement above the master's.
        let alone = AgreedPlanValues::agree(&master, std::slice::from_ref(&first));
        assert_eq!(alone.values(), [16, 1, 8, 1024, 65536]);
        assert_eq!(
            agreed.lowered_for(&[(0, &master), (1, &first), (2, &second)]),
            [
                "max_concurrency 4 (--max-concurrency; stage 0 planned 8, stage 1 planned 16)",
                "prefill_chunk 1024 (--prefill-chunk; stage 0 planned 2048, stage 2 planned 2048)",
                "max_context 32768 (--max-context; stage 0 planned 65536, stage 1 planned 65536)"
            ]
        );
        assert!(master.lowered_for(&[(0, &master)]).is_empty());
    }

    fn sized(config: &EngineConfig) -> (usize, usize, usize) {
        (
            config.max_concurrency,
            config.prefill_chunk,
            config.max_context,
        )
    }

    #[test]
    fn the_agreed_values_become_the_flags_of_a_config() {
        let agreed = AgreedPlanValues::from_wire(vec![64, 4, 3, 1536, 40960]).unwrap();
        let automatic = EngineConfig {
            max_concurrency: 0,
            max_context: 0,
            prefill_chunk: 4096,
            strict_plan: true,
            ..EngineConfig::default()
        };
        let config = agreed.applied_to(&automatic).unwrap();
        assert_eq!(sized(&config), (3, 1536, 40960));
        // Fixed values are not flags: they come from the packs and the topology.
        assert_eq!(config.block_size, automatic.block_size);
        // Flags given with the agreed values hold them as they are.
        let given = EngineConfig {
            max_concurrency: 3,
            max_context: 40960,
            ..automatic.clone()
        };
        assert_eq!(sized(&agreed.applied_to(&given).unwrap()), (3, 1536, 40960));
    }

    /// A strict plan never lowers what a flag gave its process, here or when it plans alone; the
    /// prefill step is the exception, as the plan halves it on its own to fit.
    #[test]
    fn a_strict_plan_refuses_to_lower_a_value_its_flag_gave() {
        let agreed = AgreedPlanValues::from_wire(vec![16, 1, 4, 1024, 32768]).unwrap();
        let strict = EngineConfig {
            max_concurrency: 0,
            max_context: 0,
            prefill_chunk: 4096,
            strict_plan: true,
            ..EngineConfig::default()
        };
        for (config, flag, numbers) in [
            (
                EngineConfig {
                    max_concurrency: 8,
                    ..strict.clone()
                },
                "--max-concurrency",
                "8 was given, the PP stages agreed on 4",
            ),
            (
                EngineConfig {
                    max_context: 65536,
                    ..strict.clone()
                },
                "--max-context",
                "65536 was given, the PP stages agreed on 32768",
            ),
        ] {
            let err = agreed.applied_to(&config).unwrap_err().to_string();
            assert!(
                err.contains(&format!("{flag} {numbers}"))
                    && err.contains(&format!("give every stage the same {flag}"))
                    && err.contains("--no-strict"),
                "{err}"
            );
            let lowered = EngineConfig {
                strict_plan: false,
                ..config
            };
            assert_eq!(
                sized(&agreed.applied_to(&lowered).unwrap()),
                (4, 1024, 32768)
            );
        }
        assert_eq!(
            sized(&agreed.applied_to(&strict).unwrap()),
            (4, 1024, 32768)
        );
    }

    #[test]
    fn values_of_another_count_are_refused() {
        for count in [0, AgreedPlanValues::COUNT + 1] {
            let err = AgreedPlanValues::from_wire(vec![1; count]).unwrap_err();
            assert!(err.to_string().contains("shared plan values"), "{err}");
        }
    }
}
