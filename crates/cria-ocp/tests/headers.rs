//! Published checkpoints, checked by the headers of their shards alone. `tools/headers.py` wrote the
//! files in `headers`.

use cria_ocp::{PackOptions, SafetensorsSource, TensorSource, plan_bundle, validate_text_tensors};
use cria_recipes::{ModelRecipe, QuantFormat, QuantRecipe, arch};
use safetensors::Dtype;
use sha2::{Digest, Sha256};
use std::path::Path;

/// All tensors of a checkpoint, and the recipe that its configuration gives.
struct Published {
    tensors: Vec<(String, Dtype, Vec<usize>)>,
    model: ModelRecipe,
}

/// Every name that a pattern like `layers.{0-3,7}.weight` stands for.
fn names(pattern: &str) -> Vec<String> {
    let Some((start, rest)) = pattern.split_once('{') else {
        return vec![pattern.to_string()];
    };
    let (numbers, rest) = rest.split_once('}').unwrap();
    let ends = names(rest);
    let mut found = Vec::new();
    for span in numbers.split(',') {
        let (first, last) = span.split_once('-').unwrap_or((span, span));
        for n in first.parse::<usize>().unwrap()..=last.parse().unwrap() {
            found.extend(ends.iter().map(|end| format!("{start}{n}{end}")));
        }
    }
    found
}

fn published(name: &str) -> Published {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/headers");
    let read = |kind: &str| std::fs::read_to_string(dir.join(format!("{name}.{kind}"))).unwrap();
    let text = read("txt");
    let mut lines = text.lines();
    let [_, _, _, count, digest] = lines
        .next()
        .unwrap()
        .split(' ')
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut tensors = Vec::new();
    let mut listed = Vec::new();
    for line in lines {
        let [pattern, dtype, shape] = line.split(' ').collect::<Vec<_>>().try_into().unwrap();
        let sizes = shape.split('x').filter(|s| *s != "scalar");
        let sizes: Vec<usize> = sizes.map(|n| n.parse().unwrap()).collect();
        let kind: Dtype = serde_json::from_value(dtype.into()).unwrap();
        for name in names(pattern) {
            listed.push(format!("{name} {dtype} {shape}"));
            tensors.push((name, kind, sizes.clone()));
        }
    }
    // The short form stands for exactly the published tensors.
    listed.sort();
    assert_eq!(tensors.len().to_string(), count);
    assert_eq!(
        hex::encode(Sha256::digest(listed.join("\n").as_bytes())),
        digest
    );
    let config = serde_json::from_str(&read("json")).unwrap();
    let model = arch::detect(&config).unwrap().recipe(&config).unwrap();
    model.validate().unwrap();
    Published { tensors, model }
}

fn kept(source: &SafetensorsSource, format: QuantFormat) -> usize {
    let tensors = source.tensors().iter();
    tensors
        .filter(|t| source.stored_format(&t.name) == Some(format))
        .count()
}

/// Lay out a bundle, and check that every weight is in it with its published codes.
fn dry_run(source: &SafetensorsSource, model: &ModelRecipe) {
    let options = PackOptions::default();
    let (manifest, report) = plan_bundle(source, model, &QuantRecipe::native(), &options).unwrap();
    assert_eq!(manifest.tensors.len(), source.tensors().len());
    let planes = manifest.tensors.iter().map(|t| t.data_len + t.scale_len);
    assert_eq!(planes.sum::<u64>(), report.total_input_bytes);
    for t in &manifest.tensors {
        assert_eq!(Some(t.format), source.stored_format(&t.name), "{}", t.name);
        let shard = &manifest.shards[t.shard as usize];
        assert!(t.scale_offset + t.scale_len <= shard.byte_len);
        assert!(t.data_offset + t.data_len <= t.scale_offset);
    }
}

#[test]
fn muse_glimmer_15_30b_nvfp4() {
    let Published { tensors, model } = published("muse-glimmer-1.5-30b-nvfp4");
    let count = tensors.len();
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 627);
    // All matrices are NVFP4, and the norms BF16.
    assert_eq!(kept(&source, QuantFormat::Nvfp4E2m1), 418);
    assert_eq!(kept(&source, QuantFormat::Bf16), 209);
    let skipped = source.skipped();
    assert_eq!(skipped["activation scales"], 3 * 52);
    assert_eq!(skipped["vision encoder"], count - 627 - 2 * 418 - 3 * 52);
    dry_run(&source, &model);

    // One tensor more, one less, or one of another shape is an error.
    let refused = |tensors: Vec<_>| {
        let source = SafetensorsSource::from_headers(tensors, &model);
        source
            .and_then(|s| validate_text_tensors(&s, &model))
            .is_err()
    };
    assert!(!refused(tensors.clone()));
    let name = "model.language_model.layers.7.self_attn.gate_proj.weight";
    let at = tensors.iter().position(|t| t.0 == name).unwrap();
    let mut changed = tensors.clone();
    changed[at].2[0] += 1;
    assert!(refused(changed));
    let mut changed = tensors.clone();
    changed.remove(at);
    assert!(refused(changed));
    let mut changed = tensors.clone();
    changed.push((
        "model.language_model.extra.weight".into(),
        Dtype::BF16,
        vec![1],
    ));
    assert!(refused(changed));
    let mut changed = tensors;
    changed[at].0 = name.replace("gate_proj", "other_proj");
    assert!(refused(changed));
}
