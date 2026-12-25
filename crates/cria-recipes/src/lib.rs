//! Declarative TOML/JSON schemas for `cria.rs`:
//! - [`ModelRecipe`]: architecture topology, hybrid layer patterns, gated multi-branch residuals,
//!   MoE routing, PLE/n-gram tables, MTP draft heads, and tensor-name mappings.
//! - [`QuantRecipe`]: top-down per-tensor mixed-precision OCP Microscaling rules.
//! - [`HardwareRecipe`]: backend, compute capabilities, tiles, multi-GPU policy, and host tiers.

pub mod arch;
pub mod decoder;
pub mod hardware;
pub mod model;
pub mod quant;

pub use decoder::*;
pub use hardware::*;
pub use model::*;
pub use quant::*;

use std::path::PathBuf;
use thiserror::Error;

/// Current supported recipe schema version.
pub const SCHEMA_VERSION: u32 = 1;

/// Errors raised while loading, parsing, compiling, or validating a recipe.
#[derive(Debug, Error)]
pub enum RecipeError {
    #[error("failed to read recipe file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse TOML recipe: {0}")]
    Toml(#[from] toml::de::Error),

    #[error("failed to parse JSON recipe: {0}")]
    Json(#[from] serde_json::Error),

    #[error("unsupported schema_version {got}; expected {expected}")]
    UnsupportedSchemaVersion { got: u32, expected: u32 },

    #[error("invalid recipe: {0}")]
    Validation(String),

    #[error("invalid glob pattern '{pattern}': {source}")]
    Glob {
        pattern: String,
        #[source]
        source: globset::Error,
    },
}

/// Helper to align `value` up to a multiple of `align` (must be > 0).
#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    if align == 0 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

pub const DEFAULT_CHECKPOINT_BYTES: usize = 256 * 1024 * 1024;

/// Tokens that Qwen4 sparse attention selects together. Kernels are compiled for this size.
pub const QSA_GROUP: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn recipes_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("recipes")
    }

    #[test]
    fn all_builtin_model_recipes_validate() {
        let dir = recipes_root().join("models");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("toml") {
                let recipe = ModelRecipe::from_file(&path)
                    .unwrap_or_else(|e| panic!("model recipe {} failed: {e}", path.display()));
                assert_eq!(recipe.schema_version, SCHEMA_VERSION);
                assert!(!recipe.expected_tensor_specs().is_empty());
                count += 1;
            }
        }
        assert!(count >= 3, "expected at least 3 built-in model recipes");
    }

    #[test]
    fn all_builtin_quant_recipes_validate_and_compile() {
        let dir = recipes_root().join("quants");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("toml") {
                let recipe = QuantRecipe::from_file(&path)
                    .unwrap_or_else(|e| panic!("quant recipe {} failed: {e}", path.display()));
                let _matcher = recipe.compile().unwrap();
                count += 1;
            }
        }
        assert!(count >= 2, "expected at least 2 built-in quant recipes");
    }

    #[test]
    fn all_builtin_hardware_recipes_validate() {
        let dir = recipes_root().join("hardware");
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) == Some("toml") {
                let recipe = HardwareRecipe::from_file(&path)
                    .unwrap_or_else(|e| panic!("hardware recipe {} failed: {e}", path.display()));
                assert_eq!(recipe.schema_version, SCHEMA_VERSION);
                count += 1;
            }
        }
        assert!(count >= 5, "expected at least 5 built-in hardware recipes");
    }

    #[test]
    fn families_are_found_by_configuration_and_recipe() {
        for (kind, family) in [
            ("qwen3_moe", "qwen3_moe"),
            ("qwen4_moe", "qwen4_moe"),
            ("muse_glimmer", "muse_glimmer"),
            ("nemotron_h", "nemotron_h"),
        ] {
            let found = arch::detect(&serde_json::json!({ "model_type": kind })).unwrap();
            assert!(found.families().contains(&family), "{kind}");
        }
        assert!(arch::detect(&serde_json::json!({ "model_type": "gpt2" })).is_none());
        assert!(arch::detect(&serde_json::json!({})).is_none());
        for file in std::fs::read_dir(recipes_root().join("models")).unwrap() {
            let model = ModelRecipe::from_file(file.unwrap().path()).unwrap();
            let family = arch::of(&model);
            assert!(family.families().contains(&model.meta.family.as_str()));
        }
    }

    #[test]
    fn qwen4_configuration_finds_the_built_in_recipe() {
        let text = serde_json::json!({
            "vocab_size": 248320, "hidden_size": 2048, "num_hidden_layers": 40
        });
        let mut config = serde_json::json!({ "model_type": "qwen4_moe", "text_config": text });
        let family = arch::detect(&config).unwrap();
        let recipe = family.recipe(&config).unwrap();
        assert_eq!(recipe.meta.id, "qwen4-35b-a3b");
        assert_eq!(recipe.engine(), Engine::Qwen4);
        config["text_config"]["num_hidden_layers"] = 41.into();
        assert!(family.recipe(&config).is_err());
    }

    /// The recipe files for reading and planning say the same as the published configurations.
    #[test]
    fn recipes_match_published_configurations() {
        for (config, recipe) in [
            (
                include_str!("../../cria-ocp/tests/headers/muse-glimmer-1.5-30b-nvfp4.json"),
                "muse-glimmer-1.5-30b.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/nemotron-cascade-3-30b-a3b.json"),
                "nemotron-cascade-3-30b-a3b.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/nemotron-dory2-4b-bf16.json"),
                "nemotron-dory2-4b.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/nemochonk-nano-95b-a7b.json"),
                "nemochonk-nano-95b-a7b.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/nemochonk-flash-422b-a24b.json"),
                "nemochonk-flash-422b-a24b.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/hy4.1-flash.json"),
                "hy4.1-flash.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/deepseek-v4.1-flash.json"),
                "deepseek-v4.1-flash.toml",
            ),
            (
                include_str!("../../cria-ocp/tests/headers/glm-5.4.json"),
                "glm-5.4.toml",
            ),
        ] {
            let config: serde_json::Value = serde_json::from_str(config).unwrap();
            let read = arch::detect(&config).unwrap().recipe(&config).unwrap();
            read.validate().unwrap();
            let path = recipes_root().join("models").join(recipe);
            let written = ModelRecipe::from_file(path).unwrap();
            assert_eq!(read.engine(), Engine::Blocks);
            assert_eq!(
                read.expected_tensor_specs(),
                written.expected_tensor_specs(),
                "{recipe}"
            );
            let layers = read.dimensions.num_layers;
            let (a, b) = (&read.dimensions, &written.dimensions);
            assert_eq!(a.max_position_embeddings, b.max_position_embeddings);
            let (read, written) = (read.decoder.unwrap(), written.decoder.unwrap());
            assert!(
                read.sequence(layers).eq(written.sequence(layers)),
                "{recipe}"
            );
            assert_eq!(read.input_norm, written.input_norm);
            assert_eq!(read.loops, written.loops);
            assert_eq!(read.cycles, written.cycles);
            assert_eq!(read.streams, written.streams);
            assert_eq!(read.draft, written.draft);
            assert!(
                read.draft_sequence().eq(written.draft_sequence()),
                "{recipe}"
            );
            assert_eq!(read.output, written.output);
        }
    }

    /// A setting that changes results is never ignored.
    #[test]
    fn unknown_settings_are_refused() {
        let muse = include_str!("../../cria-ocp/tests/headers/muse-glimmer-1.5-30b-nvfp4.json");
        let mut config: serde_json::Value = serde_json::from_str(muse).unwrap();
        config["text_config"]["attention_bias"] = true.into();
        assert!(arch::detect(&config).unwrap().recipe(&config).is_err());
        let cascade = include_str!("../../cria-ocp/tests/headers/nemotron-cascade-3-30b-a3b.json");
        let dory = include_str!("../../cria-ocp/tests/headers/nemotron-dory2-4b-bf16.json");
        for (config, key, value) in [
            (cascade, "mlp_hidden_act", serde_json::json!("gelu")),
            (cascade, "n_group", 4.into()),
            (cascade, "moe_latent_size", 512.into()),
            (cascade, "hybrid_override_pattern", "MEX".into()),
            (dory, "recurrent_kv_cache_mode", "first_loop".into()),
            (dory, "loop_input_mixing", false.into()),
            (dory, "n_output_layers", 13.into()),
        ] {
            let mut config: serde_json::Value = serde_json::from_str(config).unwrap();
            let family = arch::detect(&config).unwrap();
            assert!(family.recipe(&config).is_ok());
            config[key] = value;
            assert!(family.recipe(&config).is_err(), "{key}");
        }
    }

    #[test]
    fn loops_have_a_limit() {
        let path = recipes_root().join("models/nemotron-dory2-4b.toml");
        let mut looped = ModelRecipe::from_file(path).unwrap().decoder.unwrap();
        assert_eq!([13, 14, 37, 38].map(|l| looped.passes(l)), [1, 4, 4, 1]);
        looped.set_loop(Some(2), false).unwrap();
        assert_eq!(looped.passes(14), 2);
        looped.set_loop(None, true).unwrap();
        assert_eq!(looped.passes(14), 2);
        assert!(looped.loops.as_ref().unwrap().share_keys);
        for passes in [0, 5] {
            assert!(looped.set_loop(Some(passes), false).is_err());
        }
        looped.loops = None;
        assert!(looped.set_loop(Some(1), false).is_err());
        assert!(looped.set_loop(None, false).is_ok());
    }

    #[test]
    fn qwen4_rejects_group_sizes_without_a_kernel() {
        let path = recipes_root().join("models/qwen4-35b-a3b.toml");
        let mut model = ModelRecipe::from_file(path).unwrap();
        for size in [None, Some(0), Some(8)] {
            model.attention.as_mut().unwrap().indexer_block_size = size;
            assert!(model.validate().is_err(), "accepted {size:?}");
        }
    }

    #[test]
    fn qwen4_35b_a3b_core_and_ple_param_counts_and_rules() {
        let model =
            ModelRecipe::from_file(recipes_root().join("models/qwen4-35b-a3b.toml")).unwrap();
        let quant = QuantRecipe::from_file(recipes_root().join("quants/mxfp4-moe-mxfp8-attn.toml"))
            .unwrap();
        let matcher = quant.compile().unwrap();

        let specs = model.expected_tensor_specs();
        let mut core_bytes = 0u64;
        let mut ple_bytes = 0u64;

        for spec in &specs {
            let rule = matcher.resolve(&spec.name);
            let rows = spec.rows();
            let cols = spec.cols();
            let packed = rule.format.packed_sizes(rows, cols);
            let total = (packed.data_bytes + packed.scale_bytes) as u64;
            match rule.tier_hint {
                TierHint::RamOrNvme | TierHint::Nvme => ple_bytes += total,
                _ => core_bytes += total,
            }
        }

        // PLE table is ~10M * 2048 = 20.48B params in FP8 (~20.5 GB)
        let ple_gb = ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let core_gb = core_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            (18.0..=21.0).contains(&ple_gb),
            "unexpected PLE size: {ple_gb:.2} GiB"
        );
        assert!(
            core_gb < 23.0,
            "expected Qwen4-35B-A3B core GPU weights < 23 GiB, got {core_gb:.2} GiB"
        );

        // Spot-check rule priority
        assert_eq!(
            matcher
                .resolve("model.layers.0.gated_residual.proj_down.weight")
                .format,
            QuantFormat::Bf16
        );
        assert_eq!(
            matcher
                .resolve("model.layers.2.ple.ngram_table.weight")
                .tier_hint,
            TierHint::RamOrNvme
        );
        assert_eq!(
            matcher
                .resolve("model.layers.0.mlp.experts.7.gate_proj.weight")
                .format,
            QuantFormat::Mxfp4E2m1
        );
        assert_eq!(
            matcher
                .resolve("model.layers.0.mlp.experts.7.gate_proj.weight")
                .pack_layout,
            PackLayout::ExpertGrouped
        );
        assert_eq!(
            matcher
                .resolve("model.layers.3.self_attn.q_proj.weight")
                .format,
            QuantFormat::Mxfp8E4m3
        );
        assert_eq!(
            matcher
                .resolve("model.layers.0.linear_attn.in_proj_qkv.weight")
                .format,
            QuantFormat::Mxfp8E4m3
        );
        assert_eq!(
            matcher
                .resolve("model.layers.0.linear_attn.conv1d.weight")
                .format,
            QuantFormat::Bf16
        );
    }
}
