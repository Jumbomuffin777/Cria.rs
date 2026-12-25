//! Small models of every family that runs on the block engine, and what the tests do with them.

#![allow(dead_code)]

#[path = "checkpoint.rs"]
pub mod checkpoint;
#[path = "deepseek_v41.rs"]
pub mod deepseek_v41;
#[path = "dory2.rs"]
pub mod dory2;
#[path = "glm_loop.rs"]
pub mod glm_loop;
#[path = "hy_v4_flash.rs"]
pub mod hy_v4_flash;
#[path = "muse_glimmer.rs"]
pub mod muse_glimmer;
#[path = "nemochonk.rs"]
pub mod nemochonk;
#[path = "nemotron_h.rs"]
pub mod nemotron_h;

use cria_ocp::{OcpBundle, PackOptions, open_source_of, pack_bundle};
use cria_recipes::QuantRecipe;
use cria_runtime::{
    DraftSegment, Executor, Limits, MtpDrafter, NgramLookupDrafter, Output, Outputs, PAGE_TOKENS,
    PageId, Prediction, Segment, SlotConfig, SlotManager, Wanted,
};
use safetensors::SafeTensors;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct Family {
    pub name: &'static str,
    /// Writes a small checkpoint in the published layout.
    pub write: fn(&Path),
    pub vocab: usize,
    pub layers: usize,
    /// Recipes to pack it with. Without one, the published files are used as they are.
    pub quants: &'static [Option<&'static str>],
    /// Whether it has layers that guess tokens.
    pub draft: bool,
}

pub const FAMILIES: &[Family] = &[
    Family {
        name: "muse_glimmer",
        write: muse_glimmer::write,
        vocab: muse_glimmer::VOCAB,
        layers: muse_glimmer::LAYERS,
        quants: &[None],
        draft: false,
    },
    Family {
        name: "nemotron_h",
        write: nemotron_h::write,
        vocab: nemotron_h::VOCAB,
        layers: nemotron_h::PATTERN.len(),
        quants: &[
            None,
            Some("nvfp4-moe-mxfp8-attn"),
            Some("mxfp4-moe-mxfp8-attn"),
        ],
        draft: false,
    },
    Family {
        name: "dory2",
        write: dory2::write,
        vocab: dory2::VOCAB,
        layers: dory2::LAYERS.len(),
        quants: &[None, Some("nvfp4-moe-mxfp8-attn")],
        draft: false,
    },
    Family {
        name: "nemochonk",
        write: nemochonk::write,
        vocab: nemochonk::VOCAB,
        layers: nemochonk::PATTERN.len(),
        // Its FP8 weights are published as full values with scales.
        quants: &[Some("native")],
        draft: true,
    },
    Family {
        name: "hy_v4_flash",
        write: hy_v4_flash::write,
        vocab: hy_v4_flash::VOCAB,
        layers: hy_v4_flash::PICKED.len(),
        // It has a table of integers, which no bundle does.
        quants: &[Some("native"), Some("nvfp4-moe-mxfp8-attn")],
        draft: false,
    },
    Family {
        name: "deepseek_v41",
        write: deepseek_v41::write,
        vocab: deepseek_v41::VOCAB,
        layers: deepseek_v41::RATIOS.len(),
        // Rows share the scales of their FP8 codes, which no bundle does.
        quants: &[Some("native")],
        draft: false,
    },
    Family {
        name: "glm_loop",
        write: glm_loop::write,
        vocab: glm_loop::VOCAB,
        layers: glm_loop::PICKING.len(),
        quants: &[None, Some("nvfp4-moe-mxfp8-attn")],
        draft: false,
    },
];

/// Checkpoints that `tools/tiny_reference.py` writes, and the recipe to pack them with if they need one.
pub const REFERENCES: &[(&str, Option<&str>)] = &[
    ("muse_glimmer", None),
    ("nemotron_h", None),
    ("dory2", None),
    ("nemochonk", Some("native")),
    ("nemochonk_flash", None),
    ("hy_v4_flash", Some("native")),
    ("deepseek_v41", Some("native")),
    ("glm_loop", None),
];

/// Write the checkpoint of `family` into `dir` and open it, packed with a recipe if one is given.
pub fn open(dir: &Path, family: &Family, quant: Option<&str>) -> Arc<OcpBundle> {
    let published = dir.join(family.name);
    std::fs::create_dir_all(&published).unwrap();
    (family.write)(&published);
    Arc::new(load(&published, dir, quant))
}

/// Open a published checkpoint, or pack it into a folder of `dir` first.
pub fn load(published: &Path, dir: &Path, quant: Option<&str>) -> OcpBundle {
    let Some(quant) = quant else {
        return OcpBundle::open(published).unwrap();
    };
    let recipes = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../recipes/quants");
    let quant_recipe = QuantRecipe::from_file(recipes.join(format!("{quant}.toml"))).unwrap();
    let model = cria_recipes::arch::recipe_of(published).unwrap();
    let source = open_source_of(published, &model).unwrap();
    let name = published.file_name().unwrap().to_string_lossy();
    let packed = dir.join(format!("{name}-{quant}"));
    let options = PackOptions::default();
    pack_bundle(source.as_ref(), &model, &quant_recipe, &packed, options).unwrap();
    OcpBundle::open(packed).unwrap()
}

/// Prompts with a common start.
pub fn prompts(vocab: usize) -> Vec<Vec<u32>> {
    let start = tokens(33, vocab);
    (0..4).map(|i| [&start[..], &[i, i + 5]].concat()).collect()
}

/// Who guesses tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Guesses {
    Off,
    Ngram,
    Mtp,
}

/// Everybody who can guess for a family.
pub fn guessers(family: &Family) -> &'static [Guesses] {
    if family.draft {
        &[Guesses::Off, Guesses::Ngram, Guesses::Mtp]
    } else {
        &[Guesses::Off, Guesses::Ngram]
    }
}

/// Greedy answers to [`prompts`] from the scheduler, and how much of the prompts was reused.
pub fn answers(
    engine: Box<dyn Executor>,
    vocab: usize,
    guesses: Guesses,
) -> (Vec<Vec<u32>>, usize) {
    let mut slots = SlotManager::new(engine, SlotConfig::default());
    match guesses {
        Guesses::Off => {}
        Guesses::Ngram => slots = slots.with_drafter(Box::new(NgramLookupDrafter::default())),
        Guesses::Mtp => slots = slots.with_drafter(Box::new(MtpDrafter::default())),
    }
    for prompt in prompts(vocab) {
        slots.submit_prompt(prompt, 12, vec![]).unwrap();
    }
    let outputs = slots.run_to_completion().unwrap();
    let answers = outputs.into_iter().map(|o| o.generated_tokens).collect();
    (answers, slots.metrics().prefix_tokens_reused)
}

/// Tokens without a pattern that a small model could pick up.
pub fn tokens(n: usize, vocab: usize) -> Vec<u32> {
    let token = |i: usize| (i * i * 7 + i * 13 + 5) % vocab;
    (0..n).map(|i| token(i) as u32).collect()
}

/// What the official code made of a checkpoint. Models with a loop can run it in several ways.
pub struct Reference {
    pub passes: Option<usize>,
    pub share_keys: bool,
    pub logits: Vec<Vec<f32>>,
}

impl Reference {
    /// Open the checkpoint in `folder` for this run. `dir` has room for a packed copy.
    pub fn open(&self, folder: &Path, dir: &Path, quant: Option<&str>) -> Arc<OcpBundle> {
        let mut bundle = load(folder, dir, quant);
        let decoder = bundle.manifest.model_recipe.decoder.as_mut().unwrap();
        decoder.set_loop(self.passes, self.share_keys).unwrap();
        Arc::new(bundle)
    }

    /// Tokens per step. With shared keys the size of steps matters, and the official code took one.
    pub fn chunk(&self) -> usize {
        if self.share_keys { 1 } else { 16 }
    }

    pub fn setting(&self) -> String {
        match (self.passes, self.share_keys) {
            (None, false) => String::new(),
            (None, true) => " with shared keys".into(),
            (Some(n), _) => format!(" with {n} passes"),
        }
    }
}

/// Everything that `tools/tiny_reference.py` wrote down about a checkpoint.
pub struct Official {
    pub tokens: Vec<u32>,
    pub runs: Vec<Reference>,
    /// Logits of the draft layers after each token and the one that follows, and then after one more.
    pub drafts: Vec<Vec<Vec<f32>>>,
}

pub fn reference(folder: &Path) -> Official {
    let bytes = std::fs::read(folder.join("reference.st")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let words = |name: &str| {
        let data = file.tensor(name).unwrap().data();
        let words = data.as_chunks::<4>().0.iter();
        words.map(|b| u32::from_le_bytes(*b)).collect::<Vec<_>>()
    };
    let mut names = file.names().into_iter();
    let logits = names.find(|name| name.starts_with("logits")).unwrap();
    let vocab = file.tensor(logits).unwrap().shape()[1];
    let rows = |name: &str| -> Vec<Vec<f32>> {
        let values: Vec<f32> = words(name).into_iter().map(f32::from_bits).collect();
        values.chunks(vocab).map(<[f32]>::to_vec).collect()
    };
    let drafts = ["draft.1", "draft.2"].into_iter();
    let drafts = drafts
        .filter(|name| file.tensor(name).is_ok())
        .map(rows)
        .collect();
    let mut runs = Vec::new();
    for name in file.names() {
        let (passes, share_keys) = match name.strip_prefix("logits") {
            None => continue,
            Some("") => (None, false),
            Some(".shared") => (None, true),
            Some(passes) => (Some(passes[1..].parse().unwrap()), false),
        };
        runs.push(Reference {
            passes,
            share_keys,
            logits: rows(name),
        });
    }
    Official {
        tokens: words("tokens"),
        runs,
        drafts,
    }
}

/// Room for `slots` sequences of `context` tokens.
pub fn limits(slots: usize, context: usize) -> Limits {
    Limits {
        slots,
        rows: 16,
        outputs: 16,
        context,
        pages: slots * context.div_ceil(PAGE_TOKENS),
        drafts: 3,
        snapshots: 6,
        // Taken from the model
        vocab: 0,
        recurrent: false,
    }
}

/// Give `slot` pages of its own. They are not in order, so mistakes in the page table show.
pub fn map(engine: &mut dyn Executor, slot: usize) {
    let limits = engine.limits();
    let per_slot = limits.context.div_ceil(PAGE_TOKENS);
    engine.clear_slot(slot);
    for index in 0..per_slot {
        let page = limits.pages - 1 - (slot * per_slot + index);
        engine.map_page(slot, index, page as PageId);
    }
}

pub fn segment<'a>(slot: usize, tokens: &'a [u32], pos: usize, n: usize) -> Segment<'a> {
    Segment {
        slot,
        pos,
        tokens: &tokens[pos..pos + n],
        previous: &tokens[..pos],
        replay: 0,
        certain: n,
        outputs: Outputs::All,
        greedy: false,
    }
}

pub fn values(output: Output) -> Vec<f32> {
    match output {
        Output::Logits(logits) => logits,
        Output::Best(_) => panic!("asked for logits"),
    }
}

/// Logits after every token, read `chunk` tokens at a time.
pub fn logits(
    engine: &mut dyn Executor,
    slot: usize,
    tokens: &[u32],
    chunk: usize,
) -> Vec<Vec<f32>> {
    map(engine, slot);
    let mut all = Vec::new();
    for pos in (0..tokens.len()).step_by(chunk) {
        let n = chunk.min(tokens.len() - pos);
        let outputs = engine.step(&[segment(slot, tokens, pos, n)]).unwrap();
        assert_eq!(outputs.len(), n);
        all.extend(outputs.into_iter().map(values));
    }
    all
}

/// Logits of the draft layers after each token and the one that follows, and then after `depth - 1`
/// more. Every pass continues the states of the one before.
pub fn draft_logits(engine: &mut dyn Executor, tokens: &[u32], depth: usize) -> Vec<Vec<Vec<f32>>> {
    map(engine, 0);
    let mut all = vec![Vec::new(); depth];
    for pos in 0..tokens.len() - depth {
        let mut step = segment(0, tokens, pos, 1);
        step.outputs = Outputs::None;
        engine.step(&[step]).unwrap();
        for (i, rows) in all.iter_mut().enumerate() {
            rows.push(guess(engine, 0, tokens, pos + i, 1));
        }
    }
    all
}

/// Continue the `n` rows of the last step or pass, which start at `pos`, and return the last logits.
pub fn guess(
    engine: &mut dyn Executor,
    slot: usize,
    tokens: &[u32],
    pos: usize,
    n: usize,
) -> Vec<f32> {
    let segment = DraftSegment {
        slot,
        source: 0,
        pos,
        tokens: &tokens[pos + 1..][..n],
        wanted: Wanted::Logits,
    };
    match engine.draft_pass(&[segment]).unwrap().pop() {
        Some(Prediction::Logits(logits)) => logits,
        other => panic!("asked for logits, got {other:?}"),
    }
}

/// Largest difference between two sets of rows, relative to the largest value.
pub fn distance(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().flatten().fold(1.0f32, |m, v| m.max(v.abs()));
    let pairs = a.iter().zip(b).flat_map(|(a, b)| {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b)
    });
    let worst = pairs.map(|(a, b)| (a - b).abs());
    // A comparison with NaN must not pass.
    worst.fold(0.0, |w, d| if d <= w { w } else { d }) / largest
}
