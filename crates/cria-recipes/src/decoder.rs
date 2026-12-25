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
    pub output: Output,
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
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// `silu(gate_proj * x) * (up_proj * x)`
    Swiglu,
    /// `max(up_proj * x, 0)²`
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
    pub router: Router,
    /// Hidden channels of an expert that every token uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<usize>,
}

/// Scores are `sigmoid(gate * x)`. The experts with the best scores are picked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Router {
    /// Add a learned value to every score, for the choice alone.
    #[serde(default)]
    pub bias: bool,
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
            Self::Mamba2(_) => "linear_attn",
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
                if m.hidden == 0 || m.picks == 0 || m.picks > m.experts || m.shared == Some(0) {
                    return invalid("invalid numbers of experts or hidden channels");
                }
            }
        }
        Ok(())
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
                for e in 0..m.experts {
                    for (name, rows, columns) in m.activation.matrices(m.hidden, h) {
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

    pub(crate) fn validate(&self, layers: usize) -> Result<(), RecipeError> {
        if self.layers.is_empty() || !layers.is_multiple_of(self.layers.len()) {
            return invalid("decoder.layers must divide the number of layers");
        }
        if self.input_norm.is_some_and(|n| n.weight) {
            return invalid("the norm of the embeddings cannot have weights");
        }
        for names in &self.layers {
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
        self.blocks.values().try_for_each(|block| block.op.check())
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
        for (l, block) in self.sequence(d.num_layers) {
            let prefix = Self::prefix(l, block);
            let norms = [
                ("input_norm", Some(block.norm)),
                ("output_norm", block.output_norm),
            ];
            for (name, norm) in norms {
                if norm.is_some_and(|n| n.weight) {
                    let name = format!("{prefix}.{name}.weight");
                    add(name, vec![h], TensorCategory::Norm, Some(l), None);
                }
            }
            for (name, shape, category, expert) in block.op.weights(h) {
                add(format!("{prefix}.{name}"), shape, category, Some(l), expert);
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
