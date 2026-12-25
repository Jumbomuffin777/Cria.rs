//! Weights that are published in a format that bundles hold.

#[path = "../../../tests/common/checkpoint.rs"]
mod checkpoint;
#[path = "../../../tests/common/muse_glimmer.rs"]
mod muse_glimmer;

use cria_ocp::{
    OcpBundle, PackOptions, open_source_of, pack_bundle, plan_bundle, validate_text_tensors,
};
use cria_recipes::{QuantFormat, QuantRecipe, arch};
use std::path::Path;

/// Matrices keep their codes and scales, packed or not, and are decoded like the source.
#[test]
fn nvfp4_codes_are_never_changed() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("published");
    std::fs::create_dir(&dir).unwrap();
    muse_glimmer::write(&dir);
    let model = arch::recipe_of(&dir).unwrap();
    let source = open_source_of(&dir, &model).unwrap();
    let count = validate_text_tensors(source.as_ref(), &model).unwrap();
    assert_eq!(count, 3 + muse_glimmer::LAYERS * 12);
    assert_eq!(source.skipped()["vision encoder"], 1);

    let packed = temp.path().join("packed");
    let quant = QuantRecipe::native();
    pack_bundle(
        source.as_ref(),
        &model,
        &quant,
        &packed,
        PackOptions::default(),
    )
    .unwrap();
    let packed = OcpBundle::open(&packed).unwrap();
    let direct = OcpBundle::open(&dir).unwrap();
    packed.verify_all_sha256().unwrap();
    assert!(direct.verify_all_sha256().is_err());
    assert_eq!(direct.manifest.tensors.len(), count);
    let raw = std::fs::read(dir.join("model.safetensors")).unwrap();
    let raw = safetensors::SafeTensors::deserialize(&raw).unwrap();
    for t in source.tensors() {
        let [a, b] = [&packed, &direct].map(|bundle| bundle.tensor_view(&t.name).unwrap());
        assert_eq!((a.data, a.scales), (b.data, b.scales), "{}", t.name);
        assert_eq!(a.entry.tensor_scale, b.entry.tensor_scale);
        assert_eq!(a.entry.format, b.entry.format);
        let values = source.read_f32(&t.name).unwrap();
        assert_eq!(values, packed.dequantize(&t.name).unwrap());
        assert_eq!(values, direct.dequantize(&t.name).unwrap());
        if let &[rows, columns] = &t.shape[..] {
            assert_eq!(a.entry.format, QuantFormat::Nvfp4E2m1);
            let last = &values[(rows - 1) * columns..];
            assert_eq!(direct.row(&t.name, rows - 1).unwrap(), last);
            assert!(direct.row(&t.name, rows).is_err());
            // Ranges may start and end inside a byte.
            let part = source
                .read_range(&t.name, columns + 3, 2 * columns)
                .unwrap();
            assert_eq!(part, values[columns + 3..][..2 * columns]);
        }
    }
    let name = "layers.2.mlp.up_proj.weight";
    let published = raw.tensor(&format!("model.language_model.{name}")).unwrap();
    let view = direct.tensor_view(&format!("model.{name}")).unwrap();
    assert_eq!(view.data, published.data());
}

/// A dry run says where everything will be.
#[test]
fn planned_layout_is_the_packed_layout() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("published");
    std::fs::create_dir(&dir).unwrap();
    muse_glimmer::write(&dir);
    let model = arch::recipe_of(&dir).unwrap();
    let source = open_source_of(&dir, &model).unwrap();
    let recipes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/quants");
    let other = QuantRecipe::from_file(recipes.join("mxfp4-moe-mxfp8-attn.toml")).unwrap();
    for (name, quant) in [("native", QuantRecipe::native()), ("other", other)] {
        let options = PackOptions {
            // Several shards
            max_shard_bytes: 32 * 1024,
            verify: true,
        };
        let (plan, planned) = plan_bundle(source.as_ref(), &model, &quant, &options).unwrap();
        let out = temp.path().join(name);
        let report = pack_bundle(source.as_ref(), &model, &quant, &out, options).unwrap();
        assert_eq!(planned.total_output_bytes, report.total_output_bytes);
        assert_eq!(planned.format_counts, report.format_counts);
        assert!(report.shard_count > 1);
        let packed = OcpBundle::open(&out).unwrap().manifest;
        assert_eq!(plan.shards.len(), packed.shards.len());
        for (a, b) in plan.shards.iter().zip(&packed.shards) {
            assert_eq!((&a.path, a.byte_len), (&b.path, b.byte_len));
        }
        assert_eq!(plan.tensors.len(), packed.tensors.len());
        for (a, b) in plan.tensors.iter().zip(&packed.tensors) {
            assert_eq!((&a.name, a.shard, a.format), (&b.name, b.shard, b.format));
            assert_eq!((a.data_offset, a.data_len), (b.data_offset, b.data_len));
            assert_eq!((a.scale_offset, a.scale_len), (b.scale_offset, b.scale_len));
            assert_eq!(a.padded_shape, b.padded_shape);
        }
    }
}
