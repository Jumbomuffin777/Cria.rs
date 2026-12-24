use cria_ocp::{OcpBundle, PackOptions, open_source, pack_bundle};
use cria_recipes::{ModelRecipe, QuantRecipe};
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[test]
#[ignore = "writes 20.5 GB of verified output, requires 65 GB temporary disk space"]
fn pack_full_ple() {
    let temp = tempfile::tempdir().unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes");
    let model = ModelRecipe::from_file(root.join("models/qwen4-tiny-fixture.toml")).unwrap();
    let quant = QuantRecipe::from_file(root.join("quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    let rows = 1_250_028;
    let bytes = rows * 128 * 2;
    for i in 0..128 {
        let key = format!(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        );
        let header = serde_json::to_vec(
            &serde_json::json!({key:{"shape":[rows,128],"dtype":"BF16","data_offsets":[0,bytes]}}),
        )
        .unwrap();
        let mut file = File::create(temp.path().join(format!("{i}.safetensors"))).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&half::bf16::ONE.to_le_bytes()).unwrap();
        file.set_len(8 + header.len() as u64 + bytes as u64)
            .unwrap();
    }
    let source = open_source(temp.path()).unwrap();
    let dest = temp.path().join("packed");
    let report = pack_bundle(
        source.as_ref(),
        &model,
        &quant,
        &dest,
        PackOptions::default(),
    )
    .unwrap();
    assert_eq!(report.tensor_count, 128);
    let b = OcpBundle::open(dest).unwrap();
    for tensor in &b.manifest.tensors {
        let view = b.tensor_view(&tensor.name).unwrap();
        assert_eq!(view.data.len(), bytes / 2);
        assert_eq!(view.data[0], 0x7e);
        assert_eq!(view.data[bytes / 2 - 1], 0);
    }
}

#[test]
#[ignore = "requires local official Safetensors or sparse header fixtures"]
fn official_index() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes");
    let model = ModelRecipe::from_file(root.join("models/qwen4-35b-a3b.toml")).unwrap();
    let src = open_source(std::env::var("CRIA_QWEN4").unwrap()).unwrap();
    let count = cria_ocp::validate_text_tensors(src.as_ref(), &model).unwrap();
    eprintln!(
        "Validated {count} canonical decoder tensors, {} auxiliary tensors",
        src.tensors().len() - count
    );
}

#[test]
fn fp8_tiles_fused_experts_and_ple_scale() {
    use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    let data = vec![0x38; 129 * 129]; // E4M3 1
    let scales = [0.25f32, 0.5, 2., 4.];
    let fused: Vec<_> = (0..24).map(|i| i as f32).collect();
    let ints = [123456789012345i64, 11, 13];
    let tensors = [
        (
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            TensorView::new(Dtype::F8_E4M3, vec![129, 129], &data).unwrap(),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_z.weight_scale_inv",
            TensorView::new(Dtype::F32, vec![2, 2], bytemuck::cast_slice(&scales)).unwrap(),
        ),
        (
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            TensorView::new(Dtype::F32, vec![2, 4, 3], bytemuck::cast_slice(&fused)).unwrap(),
        ),
        (
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            TensorView::new(Dtype::I64, vec![3], bytemuck::cast_slice(&ints)).unwrap(),
        ),
        (
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            TensorView::new(Dtype::F8_E4M3, vec![1, 2], &data[..2]).unwrap(),
        ),
        (
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
            TensorView::new(Dtype::F32, vec![1], bytemuck::cast_slice(&scales[..1])).unwrap(),
        ),
    ];
    serialize_to_file(tensors, None, &path).unwrap();
    let src = open_source(temp.path()).unwrap();
    let key = "model.layers.0.linear_attn.in_proj_z.weight";
    assert_eq!(src.read_range(key, 127, 3).unwrap(), [0.25, 0.5, 0.25]);
    assert_eq!(src.read_range(key, 129 * 128 + 127, 2).unwrap(), [2., 4.]);
    assert_eq!(
        src.read_f32("model.layers.0.mlp.experts.1.up_proj.weight")
            .unwrap(),
        fused[18..]
    );
    assert_eq!(
        src.read_f32("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
            .unwrap(),
        [0.25, 0.25]
    );
    assert_eq!(
        src.integer_metadata()["model.layers.1.ple.ple_embedding.layer_multipliers"],
        ints
    );
}

#[test]
fn tensor_scale_is_global_across_streaming_tiles() {
    use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
    let temp = tempfile::tempdir().unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes");
    let model = ModelRecipe::from_file(root.join("models/qwen4-tiny-fixture.toml")).unwrap();
    let quant = QuantRecipe::from_file(root.join("quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    let shape = vec![32769, 128];
    let mut data = vec![half::bf16::ONE; 32769 * 128];
    *data.last_mut().unwrap() = half::bf16::from_f32(4.);
    let name = "model.layers.1.ple.ngram_table.weight";
    serialize_to_file(
        [(
            name,
            TensorView::new(Dtype::BF16, shape, bytemuck::cast_slice(&data)).unwrap(),
        )],
        None,
        &temp.path().join("data.safetensors"),
    )
    .unwrap();
    let src = open_source(temp.path()).unwrap();
    let dest = temp.path().join("bundle");
    pack_bundle(src.as_ref(), &model, &quant, &dest, PackOptions::default()).unwrap();
    let result = OcpBundle::open(dest).unwrap().dequantize(name).unwrap();
    assert_eq!(result[0], 1.);
    assert_eq!(result.last().copied(), Some(4.));
}

#[test]
fn fp8_table_keeps_source_codes_and_scale() {
    use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
    let temp = tempfile::tempdir().unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes");
    let model = ModelRecipe::from_file(root.join("models/qwen4-tiny-fixture.toml")).unwrap();
    let quant = QuantRecipe::from_file(root.join("quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    // The largest magnitude is 208, not the E4M3 maximum. Deriving a new scale would round again.
    let codes: Vec<u8> = (0..=255u8)
        .filter(|c| c & 0x7f <= 0x75)
        .cycle()
        .take(64 * 128)
        .collect();
    let scale = [half::bf16::from_f32(0.0123)];
    let prefix = "layers.1.ple.ple_embedding.ngram_embedding";
    let tensors = [
        (
            format!("model.language_model.{prefix}.shard_0.weight"),
            TensorView::new(Dtype::F8_E4M3, vec![64, 128], &codes).unwrap(),
        ),
        (
            format!("model.language_model.{prefix}.weight_scale"),
            TensorView::new(Dtype::BF16, vec![1], bytemuck::cast_slice(&scale)).unwrap(),
        ),
    ];
    serialize_to_file(tensors, None, &temp.path().join("model.safetensors")).unwrap();
    let src = open_source(temp.path()).unwrap();
    let dest = temp.path().join("bundle");
    pack_bundle(src.as_ref(), &model, &quant, &dest, PackOptions::default()).unwrap();
    let bundle = OcpBundle::open(dest).unwrap();
    let name = format!("model.{prefix}.shard_0.weight");
    let view = bundle.tensor_view(&name).unwrap();
    assert_eq!(view.data, codes);
    assert_eq!(view.entry.tensor_scale, Some(scale[0].to_f32()));
    assert_eq!(
        bundle.dequantize(&name).unwrap(),
        src.read_f32(&name).unwrap()
    );
}
