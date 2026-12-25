//! Decoders that are put together from blocks.
//!
//! Families without an engine of their own describe their layers here. The names and shapes of all
//! weights follow from the blocks, and the block engine runs nothing that is not written down.

use crate::arch::invalid;
use crate::{LogicalTensorSpec, ModelDimensions, RecipeError, TensorCategory};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Layers as lists of blocks. Every block reads the residual stream through a norm, and its output is
/// added to the stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decoder {
    /// Names of the blocks of each layer, in order. The list repeats until all layers are covered.
    pub layers: Vec<Vec<String>>,
    /// The blocks that `layers` names.
    pub blocks: BTreeMap<String, Block>,
    /// Norm of the token embeddings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_norm: Option<Norm>,
    /// Several residual streams instead of one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub streams: Option<Streams>,
    /// Layers in the middle that run more than once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loops: Option<Loops>,
    pub output: Output,
    /// Layers that guess the tokens after the next one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<Draft>,
}

/// Residual streams side by side, which all start as the token's embedding. A block reads a weighted
/// sum of them. It adds its output to each with a weight of its own, while a part of what was there
/// fades. All weights are learned for the block, and are the same for every token.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Streams {
    pub count: usize,
    /// Largest part of a stream that a block can erase.
    pub max_forget: f64,
}

/// Layers that guess further tokens from the last hidden state (multi-token prediction). That state,
/// behind the model's last norm, and the embedding of the token that follows go through a norm each.
/// Together they are projected into the single stream of these layers. The stream's normalized end
/// gives logits through the model's own output matrix, and is the state for the guess after that.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Draft {
    /// Names of the blocks of each layer, in order.
    pub layers: Vec<Vec<String>>,
    pub norm: Norm,
    /// Guesses in a row that the layers were trained for.
    pub depth: usize,
}

/// Elastic latent recurrence: some layers run several times over the same tokens, which improves the
/// result without more weights. The number of passes can be chosen freely up to a limit.
///
/// Every pass reads the state of the last one plus the output of the layers before the loop. What the
/// layers make of it moves the state a learned part of the way. All blocks from the loop on are told
/// which pass it is: their input is scaled, shifted and run through a small adapter, and their output
/// is scaled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Loops {
    /// First layer of the loop, and how many layers it has.
    pub first: usize,
    pub layers: usize,
    pub passes: usize,
    /// Most passes that the model was trained with.
    pub most: usize,
    /// Let all passes of an attention block share one set of keys and values. They are then those of
    /// the last pass. That saves memory, but it is not what the model was trained with, and an answer
    /// can depend on how its prompt was split.
    #[serde(default)]
    pub share_keys: bool,
    /// Channels of the vector that stands for a pass.
    pub condition: usize,
    /// Rank of the adapters.
    pub adapter: usize,
    /// Epsilon of the norm in front of the second and later passes.
    pub eps: f64,
}

/// RMS norm over the channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Norm {
    pub eps: f64,
    /// Whether every channel has a learned factor.
    #[serde(default = "yes")]
    pub weight: bool,
    /// Added to the stored factors.
    #[serde(default)]
    pub offset: f32,
}

/// The end of the model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Output {
    pub norm: Norm,
    /// Factor of the logits.
    #[serde(default = "one")]
    pub scale: f64,
    /// Bends logits smoothly so that none exceeds this size: `cap * tanh(x / cap)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub norm: Norm,
    /// Norm of the output, before it is added to the stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_norm: Option<Norm>,
    #[serde(flatten)]
    pub op: Op,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Op {
    Attention(Attention),
    DeltaProduct(DeltaProduct),
    Mamba2(Mamba2),
    Mlp(Mlp),
    Moe(Moe),
}

/// Attention with groups of query heads that share keys and values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Base of the rotary positions. Without it, tokens do not know how far apart they are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    /// How many tokens a token sees, itself included. All of them without a window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<usize>,
    /// Norm of every query and key head.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_norm: Option<Norm>,
    /// Factor of the queries, after their norm.
    #[serde(default = "one")]
    pub query_scale: f64,
    /// Multiply the output of the heads with `sigmoid(gate_proj * input)`.
    #[serde(default)]
    pub gate: bool,
    /// Choose the tokens to attend to. Without an index, a token sees all earlier ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<Index>,
}

/// Finds the tokens that are worth attending to. Every token has a key for this. A token compares its
/// queries, one per head, with the keys of all tokens up to itself. Positive products are added up with
/// a weight for each head, and the tokens with the largest sums are picked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Index {
    pub heads: usize,
    /// Channels of a key, and of a query.
    pub dim: usize,
    /// Tokens to pick. As long as a sequence is not longer, a token sees all of it.
    pub picks: usize,
    /// Epsilon of the norms of keys, and of the input of the queries. They also subtract the mean.
    pub eps: f64,
    /// Round keys and queries to E4M3 with a power of two as scale, as in training.
    #[serde(default)]
    pub rounded: bool,
}

/// Gated DeltaProduct: every value head has a matrix that maps keys to values. For each token the matrix
/// fades once, takes up several pairs of keys and values one after another, and is read with a query. A
/// short causal convolution runs before it.
///
/// With one pair per token this is Gated DeltaNet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaProduct {
    pub key_heads: usize,
    /// Value heads. Neighbors share keys and queries.
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Pairs of keys and values per token.
    pub steps: usize,
    /// Tokens that the convolution sees.
    pub kernel: usize,
    pub order: StepOrder,
    /// Epsilon of the norm behind the gates, which every key head has for its values.
    pub eps: f64,
    /// Least logarithm of the factor by which a matrix fades for a token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor: Option<f64>,
}

/// How projected keys, values and update strengths are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepOrder {
    /// All heads of the first pair come first. One convolution tensor has the channels of the values,
    /// then of the keys, then of the queries.
    StepsFirst,
    /// All pairs of the first head come first. Queries, keys and values have convolutions of their own.
    HeadsFirst,
}

/// Mamba-2: every head has a state vector per channel, which fades and takes up its input. A short
/// causal convolution runs before it.
///
/// `in_proj` gives gates and inputs for all channels, then the state's input and output weights for
/// each group of heads, then a time step per head.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mamba2 {
    pub heads: usize,
    /// Channels per head.
    pub head_dim: usize,
    /// Values per channel's state vector.
    pub state: usize,
    /// Groups of heads with the same input and output weights. Each group has a norm of its own.
    pub groups: usize,
    /// Tokens that the convolution sees.
    pub kernel: usize,
    /// Epsilon of the norm behind the gates.
    pub eps: f64,
}

/// Feed-forward block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mlp {
    pub hidden: usize,
    pub activation: Activation,
    /// Bound of the hidden channels, see [`Activation`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// `silu(gate_proj * x) * (up_proj * x)`
    Swiglu,
    /// `max(y, 0)²` of `y = up_proj * x`. With a limit, `limit * tanh(y / limit)` takes its place.
    SquaredRelu,
}

/// Mixture of experts: a router picks a few feed-forward blocks per token.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Moe {
    pub experts: usize,
    /// Experts per token.
    pub picks: usize,
    /// Hidden channels of an expert.
    pub hidden: usize,
    pub activation: Activation,
    /// Bound of the hidden channels, see [`Activation`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    pub router: Router,
    /// Hidden channels of an expert that every token uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<usize>,
    /// Channels that the picked experts read and write. One matrix leads there and another one back,
    /// and the experts' sum goes through a norm in between. Without this, experts use the stream's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent: Option<Latent>,
    /// The router and the picked experts read what the block before this one read, through a norm of
    /// their own. Then both blocks can run at the same time. Only the shared expert reads this
    /// block's input.
    #[serde(default)]
    pub early: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Latent {
    pub channels: usize,
    /// Epsilon of the norm behind the experts.
    pub eps: f64,
}

/// Scores are `sigmoid(gate * x)`. The experts with the best scores are picked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Router {
    /// Add a learned value to every score, for the choice alone.
    #[serde(default)]
    pub bias: bool,
    /// Add it before the sigmoid instead of behind it.
    #[serde(default)]
    pub bias_logits: bool,
    /// Divide the scores of the picked experts by their sum.
    #[serde(default)]
    pub normalize: bool,
    /// Factor of the resulting weights.
    #[serde(default = "one")]
    pub scale: f64,
}

/// A weight of a block: name inside the block, shape, what it is for, and its expert.
type Weight = (String, Vec<usize>, TensorCategory, Option<usize>);

fn yes() -> bool {
    true
}

fn one() -> f64 {
    1.0
}

impl Op {
    /// Name of the block inside its layer. A layer has at most one block with the same name.
    pub fn part(&self) -> &'static str {
        match self {
            Self::Attention(_) => "self_attn",
            Self::DeltaProduct(_) | Self::Mamba2(_) => "linear_attn",
            Self::Mlp(_) | Self::Moe(_) => "mlp",
        }
    }

    fn check(&self) -> Result<(), RecipeError> {
        match self {
            Self::Attention(a) => {
                if a.heads == 0
                    || a.kv_heads == 0
                    || a.head_dim == 0
                    || !a.heads.is_multiple_of(a.kv_heads)
                    || (a.rope_theta.is_some() && !a.head_dim.is_multiple_of(2))
                    || a.window == Some(0)
                {
                    return invalid("invalid attention dimensions");
                }
                if let Some(i) = a.index
                    && (i.heads == 0 || i.dim == 0 || i.picks == 0 || a.window.is_some())
                {
                    return invalid("invalid index for attention");
                }
            }
            Self::DeltaProduct(p) => {
                if p.key_heads == 0
                    || p.value_heads == 0
                    || p.key_dim == 0
                    || p.value_dim == 0
                    || p.steps == 0
                    || !p.value_heads.is_multiple_of(p.key_heads)
                    || p.kernel < 2
                {
                    return invalid("invalid DeltaProduct dimensions");
                }
            }
            Self::Mamba2(m) => {
                if m.heads == 0
                    || m.head_dim == 0
                    || m.state == 0
                    || m.groups == 0
                    || !m.heads.is_multiple_of(m.groups)
                    || m.kernel < 2
                {
                    return invalid("invalid Mamba-2 dimensions");
                }
            }
            Self::Mlp(m) => {
                if m.hidden == 0 {
                    return invalid("a feed-forward block needs hidden channels");
                }
            }
            Self::Moe(m) => {
                if m.hidden == 0
                    || m.picks == 0
                    || m.picks > m.experts
                    || m.shared == Some(0)
                    || m.latent.is_some_and(|l| l.channels == 0)
                {
                    return invalid("invalid numbers of experts or hidden channels");
                }
            }
        }
        Ok(())
    }

    /// Names of the logits that mix several residual streams: how much the block reads of each, how
    /// much it writes to each, and how much of each it keeps. See [`Streams`].
    fn mixes(&self) -> &'static [&'static str] {
        match self {
            Self::Moe(m) if m.early => &["read_mix", "write_mix", "keep_mix", "early_read_mix"],
            _ => &["read_mix", "write_mix", "keep_mix"],
        }
    }

    /// Weights without the block's norms.
    fn weights(&self, h: usize) -> Vec<Weight> {
        use TensorCategory::{LinearAttention, Norm, RoutedExpert, Router, SharedExpert};
        let mut weights: Vec<Weight> = Vec::new();
        let mut add = |name: &str, shape: &[usize], category| {
            weights.push((name.to_string(), shape.to_vec(), category, None));
        };
        match self {
            Self::Attention(a) => {
                let attention = TensorCategory::Attention;
                let (queries, keys) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
                add("q_proj.weight", &[queries, h], attention);
                add("k_proj.weight", &[keys, h], attention);
                add("v_proj.weight", &[keys, h], attention);
                add("o_proj.weight", &[h, queries], attention);
                if a.gate {
                    add("gate_proj.weight", &[queries, h], attention);
                }
                if a.head_norm.is_some_and(|n| n.weight) {
                    add("q_norm.weight", &[a.head_dim], Norm);
                    add("k_norm.weight", &[a.head_dim], Norm);
                }
                if let Some(i) = a.index {
                    add("index.q_proj.weight", &[i.heads * i.dim, h], attention);
                    add("index.k_proj.weight", &[i.dim, h], attention);
                    add("index.head_proj.weight", &[i.heads, h], attention);
                    for (name, n) in [("q_norm", h), ("k_norm", i.dim)] {
                        add(&format!("index.{name}.weight"), &[n], Norm);
                        add(&format!("index.{name}.bias"), &[n], Norm);
                    }
                }
            }
            Self::DeltaProduct(p) => {
                let (keys, values) = (p.keys(), p.values());
                for (name, rows) in [
                    ("z", values),
                    ("q", keys),
                    ("k", p.steps * keys),
                    ("v", p.steps * values),
                    ("a", p.value_heads),
                    ("b", p.steps * p.value_heads),
                ] {
                    add(&format!("{name}_proj.weight"), &[rows, h], LinearAttention);
                }
                match p.order {
                    StepOrder::StepsFirst => {
                        let shape = [p.mixed(), 1, p.kernel];
                        add("conv1d.weight", &shape, LinearAttention);
                    }
                    StepOrder::HeadsFirst => {
                        for (name, rows) in
                            [("q", keys), ("k", p.steps * keys), ("v", p.steps * values)]
                        {
                            let name = format!("{name}_conv1d.weight");
                            add(&name, &[rows, p.kernel], LinearAttention);
                        }
                    }
                }
                for name in ["A_log", "dt_bias"] {
                    add(name, &[p.value_heads], LinearAttention);
                }
                add("norm.weight", &[values], Norm);
                add("out_proj.weight", &[h, values], LinearAttention);
            }
            Self::Mamba2(m) => {
                let inner = m.inner();
                add("in_proj.weight", &[m.inputs(), h], LinearAttention);
                add("conv1d.weight", &[m.mixed(), 1, m.kernel], LinearAttention);
                add("conv1d.bias", &[m.mixed()], LinearAttention);
                for name in ["A_log", "D", "dt_bias"] {
                    add(name, &[m.heads], LinearAttention);
                }
                add("norm.weight", &[inner], Norm);
                add("out_proj.weight", &[h, inner], LinearAttention);
            }
            Self::Mlp(m) => {
                for (name, rows, columns) in m.activation.matrices(m.hidden, h) {
                    add(
                        &format!("{name}_proj.weight"),
                        &[rows, columns],
                        SharedExpert,
                    );
                }
            }
            Self::Moe(m) => {
                add("gate.weight", &[m.experts, h], Router);
                if m.router.bias {
                    add("gate.bias", &[m.experts], Router);
                }
                if let Some(hidden) = m.shared {
                    for (name, rows, columns) in m.activation.matrices(hidden, h) {
                        let name = format!("shared_expert.{name}_proj.weight");
                        add(&name, &[rows, columns], SharedExpert);
                    }
                }
                if m.early {
                    add("early_norm.weight", &[h], Norm);
                }
                if let Some(l) = m.latent {
                    add("latent_down.weight", &[l.channels, h], SharedExpert);
                    add("latent_norm.weight", &[l.channels], Norm);
                    add("latent_up.weight", &[h, l.channels], SharedExpert);
                }
                for e in 0..m.experts {
                    for (name, rows, columns) in m.activation.matrices(m.hidden, m.channels(h)) {
                        let name = format!("experts.{e}.{name}_proj.weight");
                        weights.push((name, vec![rows, columns], RoutedExpert, Some(e)));
                    }
                }
            }
        }
        weights
    }
}

impl Activation {
    /// Name, rows and columns of the matrices around this activation.
    pub fn matrices(self, hidden: usize, h: usize) -> Vec<(&'static str, usize, usize)> {
        let mut matrices = vec![("up", hidden, h), ("down", h, hidden)];
        if self == Self::Swiglu {
            matrices.insert(0, ("gate", hidden, h));
        }
        matrices
    }
}

impl Moe {
    /// Channels that the picked experts read and write in a model with `h` of them.
    pub fn channels(&self, h: usize) -> usize {
        self.latent.map_or(h, |l| l.channels)
    }
}

impl DeltaProduct {
    /// Channels of all key heads.
    pub fn keys(&self) -> usize {
        self.key_heads * self.key_dim
    }

    /// Channels of all value heads.
    pub fn values(&self) -> usize {
        self.value_heads * self.value_dim
    }

    /// Channels that go through the convolution: queries, and all pairs of keys and values.
    pub fn mixed(&self) -> usize {
        self.keys() + self.steps * (self.keys() + self.values())
    }

    /// Rows of all input projections: gates, the convolution's channels, decays and update strengths.
    pub fn inputs(&self) -> usize {
        self.values() + self.mixed() + self.value_heads * (1 + self.steps)
    }
}

impl Mamba2 {
    /// Channels of all heads.
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Channels that go through the convolution: inputs, and the state's input and output weights.
    pub fn mixed(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    /// Rows of the input projection: gates, the convolution's channels, and time steps.
    pub fn inputs(&self) -> usize {
        self.inner() + self.mixed() + self.heads
    }
}

impl Decoder {
    /// The blocks of one layer, in the order in which they run.
    pub fn layer(&self, layer: usize) -> impl Iterator<Item = &Block> {
        let names = &self.layers[layer % self.layers.len()];
        names.iter().map(|name| &self.blocks[name])
    }

    /// Layer and block of everything that runs for a model with `layers` layers.
    pub fn sequence(&self, layers: usize) -> impl Iterator<Item = (usize, &Block)> {
        (0..layers).flat_map(|l| self.layer(l).map(move |block| (l, block)))
    }

    /// Start of the names of a block's weights.
    pub fn prefix(layer: usize, block: &Block) -> String {
        format!("model.layers.{layer}.{}", block.op.part())
    }

    /// Start of the names of all weights of the draft layers.
    pub const DRAFT: &'static str = "mtp";

    /// Layer and block of everything that a pass of the draft layers runs.
    pub fn draft_sequence(&self) -> impl Iterator<Item = (usize, &Block)> {
        let layers = self.draft.iter().flat_map(|d| d.layers.iter().enumerate());
        layers.flat_map(move |(l, names)| names.iter().map(move |name| (l, &self.blocks[name])))
    }

    /// Start of the names of the weights of a block in the draft layers.
    pub fn draft_prefix(layer: usize, block: &Block) -> String {
        format!("{}.layers.{layer}.{}", Self::DRAFT, block.op.part())
    }

    pub(crate) fn validate(&self, layers: usize) -> Result<(), RecipeError> {
        if self.layers.is_empty() || !layers.is_multiple_of(self.layers.len()) {
            return invalid("decoder.layers must divide the number of layers");
        }
        if self.input_norm.is_some_and(|n| n.weight) {
            return invalid("the norm of the embeddings cannot have weights");
        }
        if let Some(s) = self.streams
            && (s.count < 2 || self.loops.is_some() || self.input_norm.is_some())
        {
            return invalid("invalid residual streams");
        }
        if let Some(d) = &self.draft
            && (d.layers.is_empty() || d.depth == 0)
        {
            return invalid("invalid draft layers");
        }
        let draft = self.draft.iter().flat_map(|d| &d.layers);
        for names in self.layers.iter().chain(draft) {
            let mut parts = Vec::new();
            for name in names {
                let Some(block) = self.blocks.get(name) else {
                    return invalid(format!("decoder.layers names an unknown block '{name}'"));
                };
                parts.push(block.op.part());
            }
            let count = parts.len();
            parts.sort_unstable();
            parts.dedup();
            if parts.is_empty() || parts.len() < count {
                return invalid(format!("a layer cannot consist of the blocks {names:?}"));
            }
        }
        if let Some(l) = &self.loops {
            let single = (l.first..layers).all(|layer| self.layer(layer).count() == 1);
            if l.layers == 0
                || l.first + l.layers > layers
                || !(1..=l.most).contains(&l.passes)
                || l.condition == 0
                || !l.condition.is_multiple_of(2)
                || l.adapter == 0
                || !single
            {
                return invalid("invalid loop over layers");
            }
        }
        // What such a block reads early is kept in one place until it runs.
        let early = |block: &Block| matches!(&block.op, Op::Moe(m) if m.early);
        let main: Vec<bool> = self.sequence(layers).map(|(_, b)| early(b)).collect();
        let draft: Vec<bool> = self.draft_sequence().map(|(_, b)| early(b)).collect();
        for blocks in [main, draft] {
            if blocks.first() == Some(&true) || blocks.windows(2).any(|pair| pair[0] && pair[1]) {
                return invalid("a block that reads early needs another kind in front of it");
            }
        }
        self.blocks.values().try_for_each(|block| block.op.check())
    }

    /// How often `layer` runs for a token.
    pub fn passes(&self, layer: usize) -> usize {
        match &self.loops {
            Some(l) if (l.first..l.first + l.layers).contains(&layer) => l.passes,
            _ => 1,
        }
    }

    /// Choose how a model with a loop runs. Without a number it makes as many passes as before.
    pub fn set_loop(&mut self, passes: Option<usize>, share_keys: bool) -> Result<(), RecipeError> {
        if passes.is_none() && !share_keys {
            return Ok(());
        }
        let Some(l) = &mut self.loops else {
            return invalid("this model has no loop");
        };
        let passes = passes.unwrap_or(l.passes);
        if !(1..=l.most).contains(&passes) {
            return invalid(format!("this model makes 1 to {} passes", l.most));
        }
        l.passes = passes;
        l.share_keys |= share_keys;
        Ok(())
    }

    /// Every weight of the model, under its name in a bundle.
    pub(crate) fn tensors(&self, d: &ModelDimensions) -> Vec<LogicalTensorSpec> {
        let h = d.hidden_size;
        let mut specs = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, category, layer, expert| {
            specs.push(LogicalTensorSpec {
                name,
                shape,
                category,
                layer,
                expert,
            })
        };
        let embedding = "model.embed_tokens.weight".to_string();
        add(
            embedding,
            vec![d.vocab_size, h],
            TensorCategory::Embedding,
            None,
            None,
        );
        let main = self.sequence(d.num_layers);
        let main = main.map(|(l, block)| (Some(l), Self::prefix(l, block), block));
        let draft = self.draft_sequence();
        let draft = draft.map(|(l, block)| (None, Self::draft_prefix(l, block), block));
        for (l, prefix, block) in main.chain(draft) {
            let norms = [
                ("input_norm", Some(block.norm)),
                ("output_norm", block.output_norm),
            ];
            for (name, norm) in norms {
                if norm.is_some_and(|n| n.weight) {
                    let name = format!("{prefix}.{name}.weight");
                    add(name, vec![h], TensorCategory::Norm, l, None);
                }
            }
            for (name, shape, category, expert) in block.op.weights(h) {
                add(format!("{prefix}.{name}"), shape, category, l, expert);
            }
            // The draft layers have a single stream.
            let streams = self.streams.filter(|_| l.is_some());
            for name in streams.iter().flat_map(|_| block.op.mixes()) {
                let count = self.streams.map_or(1, |s| s.count);
                let name = format!("{prefix}.{name}");
                add(name, vec![count], TensorCategory::Residual, l, None);
            }
        }
        if let Some(s) = self.streams {
            let name = "model.read_mix".to_string();
            add(name, vec![s.count], TensorCategory::Residual, None, None);
        }
        if self.draft.is_some() {
            for name in ["embed_norm", "state_norm", "norm"] {
                let name = format!("{}.{name}.weight", Self::DRAFT);
                add(name, vec![h], TensorCategory::Norm, None, None);
            }
            let name = format!("{}.in_proj.weight", Self::DRAFT);
            add(name, vec![h, 2 * h], TensorCategory::Residual, None, None);
        }
        if let Some(l) = &self.loops {
            use TensorCategory::Residual;
            let c = l.condition;
            for layer in l.first..d.num_layers {
                let prefix = format!("model.layers.{layer}.condition");
                for (name, rows, columns, bias) in [
                    ("scale", h, c, true),
                    ("shift", h, c, true),
                    ("gate", h, c, true),
                    ("adapter", l.adapter, c, true),
                    ("up", h, l.adapter, false),
                    ("down", l.adapter, h, false),
                ] {
                    let weight = format!("{prefix}.{name}.weight");
                    add(weight, vec![rows, columns], Residual, Some(layer), None);
                    if bias {
                        let bias = format!("{prefix}.{name}.bias");
                        add(bias, vec![rows], Residual, Some(layer), None);
                    }
                }
            }
            for (name, rows, columns) in [
                ("conditioner.0", c, 2 * c),
                ("conditioner.2", c, c),
                ("entry_scale", h, c),
                ("entry_shift", h, c),
                ("input_mix", h, c),
                ("exit_gate", h, c),
                ("update", h, h),
            ] {
                let prefix = format!("model.loops.{name}");
                let shape = vec![rows, columns];
                add(format!("{prefix}.weight"), shape, Residual, None, None);
                add(format!("{prefix}.bias"), vec![rows], Residual, None, None);
            }
            for name in ["entry_norm.weight", "update_rate"] {
                let name = format!("model.loops.{name}");
                add(name, vec![h], Residual, None, None);
            }
        }
        if self.output.norm.weight {
            let name = "model.norm.weight".to_string();
            add(name, vec![h], TensorCategory::Norm, None, None);
        }
        if !d.tie_word_embeddings {
            let name = "lm_head.weight".to_string();
            let shape = vec![d.vocab_size, h];
            add(name, shape, TensorCategory::LmHead, None, None);
        }
        specs
    }
}
