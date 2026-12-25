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
    /// The same without telling the layers which run it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycles: Option<Cycles>,
    pub output: Output,
    /// Layers that guess the tokens after the next one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<Draft>,
}

/// Residual streams side by side, which all start as the token's embedding. A block reads a weighted
/// sum of them, and adds its output to each with another weight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Streams {
    pub count: usize,
    pub mixing: Mixing,
}

/// Where the weights of a block for its streams come from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Mixing {
    /// They are learned, and the same for every token. When a block writes, a part of what was there
    /// fades.
    Fixed {
        /// Largest part of a stream that a block can erase.
        max_forget: f64,
    },
    /// They follow from the streams themselves (hyper-connections): a matrix reads all streams of a
    /// token, which are brought to length one per channel. Nothing fades.
    Hyper {
        /// Largest weight with which a block writes. It reads with weights of up to one.
        magnitude: f64,
        /// Added to every weight.
        least: f64,
        /// Epsilon of the norm.
        eps: f64,
    },
    /// Like `Hyper`, but streams also pass over into each other when a block writes. More rows of the
    /// matrix give the weights for that. They are balanced until every stream gives and takes as much
    /// as any other. A block reads with the weights that were made for the block in front of it, and the
    /// first one reads the first stream.
    Balanced {
        magnitude: f64,
        /// Added to the weights for reading, and to those that are balanced.
        least: f64,
        /// How often rows and columns are brought to a sum of one.
        rounds: usize,
        eps: f64,
    },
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

/// Layers in the middle that run a fixed number of times. After every run, the state moves a part of the
/// way from where it was to the result. A matrix for each run tells from the state how far.
///
/// From the second run on, an attention block sees two things at once: the tokens that it picked in the
/// first run, as they were there, and the last tokens as they are in its own run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cycles {
    /// First of these layers, and how many there are.
    pub first: usize,
    pub layers: usize,
    pub count: usize,
    /// How many tokens of its own run a token sees from the second run on, itself included.
    pub window: usize,
    /// Epsilon of the norm in front of the matrices.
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
    LatentAttention(LatentAttention),
    Lookup(Lookup),
    Mamba2(Mamba2),
    Mlp(Mlp),
    Moe(Moe),
    VectorAttention(VectorAttention),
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

/// Attention that keeps one short vector per token for all heads (multi-head latent attention). A matrix
/// makes a key and a value for each head from it. Another part of the keys is the same for all heads,
/// and turns with the position. Its channels turn in pairs of neighbors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentAttention {
    pub heads: usize,
    /// Channels of a head's keys and queries that do not turn, and then of those that do.
    pub plain: usize,
    pub rotary: usize,
    /// Channels of a head's values.
    pub value: usize,
    /// Channels of the vector that is kept, and of the one that queries are made from.
    pub latent: usize,
    pub query_latent: usize,
    /// Epsilon of the norms of both.
    pub eps: f64,
    pub rope_theta: f64,
    /// How many tokens a token sees, itself included. All of them without a window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<usize>,
    /// Every head has a learned score for seeing nothing.
    #[serde(default)]
    pub sink: bool,
    /// Multiply the output of the heads with `sigmoid(gate_proj * input)`.
    #[serde(default)]
    pub gate: bool,
    /// Choose the tokens to attend to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<LatentIndex>,
    /// See the tokens that the last index has picked for a block in front of this one.
    #[serde(default)]
    pub follows: bool,
}

/// Finds the tokens that are worth attending to, like [`Index`]. Queries come from the same vector as those
/// of attention, and some channels of keys and queries turn with the position, as they do there.
///
/// Neighbors can form groups with one key, which is a learned mixture of the keys of its tokens. Then a
/// token always sees its own group up to itself, and the best earlier groups. Without groups, the norm of
/// the keys also takes away the mean and adds a bias.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatentIndex {
    pub heads: usize,
    pub dim: usize,
    /// Tokens to see.
    pub picks: usize,
    /// Tokens per group.
    pub group: usize,
    /// Epsilon of the norms of a token's key, and of a group's.
    pub eps: f64,
    /// The first channels turn, and not the last ones.
    #[serde(default)]
    pub leading: bool,
}

/// Attention with a single vector per token, which is its key and its value for all heads. The last
/// channels turn with the position, in pairs of neighbors, and the output of every head is turned back.
/// Vectors are rounded to E4M3 as in training, with a power of two as scale for every 32 channels.
///
/// A token sees the last few tokens. Beyond that there are vectors that stand for groups of tokens. One
/// block makes them, and those after it read the same ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorAttention {
    pub heads: usize,
    /// Channels of a vector, and of every query. The last `rotary` ones turn.
    pub dim: usize,
    pub rotary: usize,
    /// Channels of the vector that queries are made from.
    pub query_latent: usize,
    /// Epsilon of all norms.
    pub eps: f64,
    pub positions: Positions,
    /// How many tokens a token sees one by one, itself included.
    pub window: usize,
    /// Neighboring heads share a matrix with `out_latent` rows. Another matrix makes the output from what
    /// all `out_groups` of them give.
    pub out_groups: usize,
    pub out_latent: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<Groups>,
}

/// Base of the rotary positions, and how they were stretched for longer sequences.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Positions {
    pub theta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn: Option<Yarn>,
}

/// Channels that turn slowly do so even slower, by `factor`. Those that turn at least `fast` times within
/// the original context stay as they are, and there is a ramp down to those that turn `slow` times.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Yarn {
    pub factor: f64,
    pub original: usize,
    pub fast: f64,
    pub slow: f64,
}

/// Vectors that stand for groups of neighboring tokens. They are mixtures of what a matrix makes of the
/// tokens, with weights from another matrix, and are kept in E2M1 with an E4M3 scale for every 16
/// channels. A token sees all complete groups, or the best ones if there are too many.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Groups {
    /// Tokens per group.
    pub size: usize,
    /// Whether the block makes the vectors, from its own input. Otherwise it reads those of the last block
    /// that did.
    #[serde(default)]
    pub source: bool,
    /// Picks groups. A block without an index sees what the last one picked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<GroupIndex>,
}

/// Finds the groups that are worth attending to, as [`Index`] does it with tokens. The block that makes the
/// vectors makes a key from each. Keys and queries are rounded to E2M1 with a power of two as scale for
/// every 32 channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroupIndex {
    pub heads: usize,
    pub dim: usize,
    /// Groups to pick.
    pub picks: usize,
    /// Several indexes in a row can share a first choice of larger areas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub areas: Option<Areas>,
}

/// Areas of neighboring groups, which count as much as their best group. The newest one is always kept.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Areas {
    /// Groups per area.
    pub size: usize,
    /// Areas to keep.
    pub picks: usize,
    /// Whether this index chooses the areas, by the way. The others only look into those of the last one
    /// that did.
    #[serde(default)]
    pub source: bool,
}

/// Embeddings for the last few tokens, which are looked up by their hash and added to the streams. How
/// much a stream takes up depends on how well it fits a key that is made from the embeddings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lookup {
    #[serde(default)]
    pub form: LookupForm,
    /// Tokens in the longest run. All runs from two tokens on are looked up.
    pub longest: usize,
    /// Channels of an embedding.
    pub dim: usize,
    /// Rows of the table that each hash can reach, for the shortest run first.
    pub rows: Vec<usize>,
    /// Seed of the hash's factors. The checkpoint does not have them, so they are drawn again.
    pub seed: u64,
    /// Stands for tokens before the start.
    pub pad: u32,
    /// Tokens that have a number in the hash. All others count as `pad`.
    pub tokens: usize,
    /// How many different numbers there have to be. Similar tokens share one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numbers: Option<usize>,
    /// Epsilon of all norms.
    pub eps: f64,
}

/// What happens to the embeddings of a [`Lookup`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupForm {
    /// They are rounded to E4M3 with a scale for each one, and there is a norm for every hash. The value and
    /// the keys come from matrices with biases, and the value goes through a norm as well. A stream takes up
    /// a learned share of it in any case. The token `pad` itself has no embeddings.
    #[default]
    Normed,
    /// They are used as they are stored. One matrix gives the keys of all streams, and then the value. Only
    /// the streams and their keys go through norms.
    Plain,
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
    /// `silu(gate_proj * x) * (up_proj * x)`. A limit cuts off larger values of both products, and
    /// smaller negative ones of the second.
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
    /// Bound of the hidden channels of the picked experts, see [`Activation`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    pub router: Router,
    /// Hidden channels of an expert that every token uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<usize>,
    /// Bound of its hidden channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_limit: Option<f64>,
    /// Channels that the picked experts read and write. One matrix leads there and another one back.
    /// Without this, experts use the stream's.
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
    /// Epsilon of a norm for the sum of the experts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps: Option<f64>,
}

/// Scores are functions of `gate * x`. The experts with the best ones are picked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Router {
    #[serde(default)]
    pub score: Score,
    /// Add a learned value to every score, for the choice alone.
    #[serde(default)]
    pub bias: bool,
    /// Add it to `gate * x` instead.
    #[serde(default)]
    pub bias_logits: bool,
    /// Divide the scores of the picked experts by their sum.
    #[serde(default)]
    pub normalize: bool,
    /// Factor of the resulting weights.
    #[serde(default = "one")]
    pub scale: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Score {
    #[default]
    Sigmoid,
    /// `sqrt(ln(1 + exp(y)))`
    RootSoftplus,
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
            Self::Attention(_) | Self::LatentAttention(_) | Self::VectorAttention(_) => "self_attn",
            Self::Lookup(_) => "lookup",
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
            Self::LatentAttention(a) => {
                let sizes = [
                    a.heads,
                    a.plain,
                    a.value,
                    a.latent,
                    a.query_latent,
                    a.rotary,
                ];
                if sizes.contains(&0) || !a.rotary.is_multiple_of(2) || a.window == Some(0) {
                    return invalid("invalid dimensions of latent attention");
                }
                if let Some(i) = a.index
                    && (i.heads == 0
                        || i.group == 0
                        || i.dim <= a.rotary
                        || i.picks <= i.group
                        || !i.picks.is_multiple_of(i.group)
                        || (i.leading && i.group > 1))
                {
                    return invalid("invalid index for latent attention");
                }
                let views = [a.window.is_some(), a.index.is_some(), a.follows];
                if views.into_iter().filter(|view| *view).count() > 1 {
                    return invalid("latent attention can only choose tokens in one way");
                }
            }
            Self::Lookup(l) => {
                if l.longest < 2
                    || l.dim == 0
                    || l.rows.is_empty()
                    || l.rows.contains(&0)
                    || !l.rows.len().is_multiple_of(l.longest - 1)
                    || l.pad as usize >= l.tokens
                {
                    return invalid("invalid lookup of runs of tokens");
                }
            }
            Self::VectorAttention(a) => {
                let sizes = [
                    a.heads,
                    a.query_latent,
                    a.window,
                    a.out_groups,
                    a.out_latent,
                ];
                if sizes.contains(&0)
                    || a.rotary >= a.dim
                    || !a.rotary.is_multiple_of(2)
                    || !a.dim.is_multiple_of(32)
                    || !a.heads.is_multiple_of(a.out_groups)
                {
                    return invalid("invalid dimensions of vector attention");
                }
                let Some(g) = a.groups else {
                    return Ok(());
                };
                let index = g.index.is_none_or(|i| {
                    let areas = i.areas.is_none_or(|areas| {
                        areas.size > 0 && areas.picks > 0 && areas.size * areas.picks >= i.picks
                    });
                    i.heads > 0
                        && i.picks > 0
                        && i.dim > a.rotary
                        && i.dim.is_multiple_of(32)
                        && areas
                });
                if g.size == 0 || !index || (g.source && g.index.is_none()) {
                    return invalid("invalid groups of vector attention");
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
            // It writes to every stream on its own.
            Self::Lookup(_) => &[],
            Self::Moe(m) if m.early => &["read_mix", "write_mix", "keep_mix", "early_read_mix"],
            _ => &["read_mix", "write_mix", "keep_mix"],
        }
    }

    /// Weights without the block's norms.
    fn weights(&self, h: usize, streams: usize) -> Vec<Weight> {
        use TensorCategory::{LinearAttention, Norm, Ple, RoutedExpert, Router, SharedExpert};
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
            Self::LatentAttention(a) => {
                let attention = TensorCategory::Attention;
                let (queries, values) = (a.heads * (a.plain + a.rotary), a.heads * a.value);
                add("q_down_proj.weight", &[a.query_latent, h], attention);
                add("q_norm.weight", &[a.query_latent], Norm);
                add("q_up_proj.weight", &[queries, a.query_latent], attention);
                add("kv_down_proj.weight", &[a.latent + a.rotary, h], attention);
                add("kv_norm.weight", &[a.latent], Norm);
                let both = a.heads * (a.plain + a.value);
                add("kv_up_proj.weight", &[both, a.latent], attention);
                add("o_proj.weight", &[h, values], attention);
                if a.gate {
                    add("gate_proj.weight", &[values, h], attention);
                }
                if a.sink {
                    add("sink", &[a.heads], attention);
                }
                if let Some(i) = a.index {
                    let n = i.dim;
                    add(
                        "index.q_proj.weight",
                        &[i.heads * n, a.query_latent],
                        attention,
                    );
                    add("index.k_proj.weight", &[n, h], attention);
                    add("index.head_proj.weight", &[i.heads, h], attention);
                    add("index.k_norm.weight", &[n], Norm);
                    if i.group == 1 {
                        add("index.k_norm.bias", &[n], Norm);
                        return weights;
                    }
                    add("index.pool.value_proj.weight", &[n, n], attention);
                    add("index.pool.gate_proj.weight", &[n, n], attention);
                    add("index.pool.places", &[i.group, n], attention);
                    add("index.pool.norm.weight", &[n], Norm);
                }
            }
            Self::VectorAttention(a) => {
                let attention = TensorCategory::Attention;
                add("q_down_proj.weight", &[a.query_latent, h], attention);
                add("q_norm.weight", &[a.query_latent], Norm);
                let queries = a.heads * a.dim;
                add("q_up_proj.weight", &[queries, a.query_latent], attention);
                add("kv_proj.weight", &[a.dim, h], attention);
                add("kv_norm.weight", &[a.dim], Norm);
                add("sink", &[a.heads], attention);
                let out = a.out_groups * a.out_latent;
                add(
                    "o_down_proj.weight",
                    &[out, queries / a.out_groups],
                    attention,
                );
                add("o_up_proj.weight", &[h, out], attention);
                let Some(g) = a.groups else {
                    return weights;
                };
                if g.source {
                    add("groups.kv_proj.weight", &[a.dim, h], attention);
                    if g.size > 1 {
                        add("groups.gate_proj.weight", &[a.dim, h], attention);
                    }
                    add("groups.norm.weight", &[a.dim], Norm);
                }
                if let Some(i) = g.index {
                    if g.source {
                        add("groups.k_proj.weight", &[i.dim, a.dim], attention);
                        add("groups.k_norm.weight", &[i.dim], Norm);
                    }
                    let queries = i.heads * i.dim;
                    add("index.q_proj.weight", &[queries, a.query_latent], attention);
                    add("index.head_proj.weight", &[i.heads, h], attention);
                }
            }
            Self::Lookup(l) => {
                add("embed.weight", &[l.rows.iter().sum(), l.dim], Ple);
                add("tokens", &[l.tokens], Ple);
                let inputs = l.rows.len() * l.dim;
                if l.form == LookupForm::Plain {
                    add("kv_proj.weight", &[(streams + 1) * h, inputs], Ple);
                    add("key_norm.weight", &[streams, h], Norm);
                    add("stream_norm.weight", &[streams, h], Norm);
                    return weights;
                }
                for i in 0..l.rows.len() {
                    add(&format!("embed_norm.{i}.weight"), &[l.dim], Norm);
                }
                add("value_proj.weight", &[h, inputs], Ple);
                add("value_proj.bias", &[h], Ple);
                add("value_factors", &[h], Ple);
                for s in 0..streams {
                    add(&format!("key_proj.{s}.weight"), &[h, inputs], Ple);
                    add(&format!("key_proj.{s}.bias"), &[h], Ple);
                    add(&format!("key_norm.{s}.weight"), &[h], Norm);
                    add(&format!("stream_norm.{s}.weight"), &[h], Norm);
                    add(&format!("stream_factors.{s}"), &[h], Ple);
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
                    if l.eps.is_some() {
                        add("latent_norm.weight", &[l.channels], Norm);
                    }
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
        // Not every block can work with every kind of streams.
        for block in self.blocks.values() {
            let own = self
                .streams
                .is_some_and(|s| !matches!(s.mixing, Mixing::Fixed { .. }));
            let fits = match &block.op {
                Op::Lookup(_) => own && block.output_norm.is_none(),
                Op::Moe(m) => !(m.early && own),
                _ => true,
            };
            if !fits || (block.output_norm.is_some() && self.streams.is_some() && !own) {
                return invalid("a block does not fit the residual streams");
            }
        }
        self.check_groups(layers)?;
        self.check_cycles(layers)?;
        if let Some(d) = &self.draft {
            let known = |name: &String| self.blocks.get(name).map(|block| &block.op);
            let lookup = |name| matches!(known(name), Some(Op::Lookup(_)));
            if d.layers.is_empty() || d.depth == 0 || d.layers.iter().flatten().any(lookup) {
                return invalid("invalid draft layers");
            }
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
            let lookup = |name: &String| {
                let block = self.blocks.get(name);
                block.is_some_and(|block| matches!(block.op, Op::Lookup(_)))
            };
            if names.iter().skip(1).any(lookup) || (names.len() == 1 && lookup(&names[0])) {
                return invalid("a lookup belongs in front of the other blocks of a layer");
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

    /// Blocks can only read groups, picks and areas that an earlier one has left.
    fn check_groups(&self, layers: usize) -> Result<(), RecipeError> {
        let mut made = None;
        let mut picked = false;
        let mut areas = None;
        for (layer, block) in self.sequence(layers) {
            let Op::VectorAttention(a) = &block.op else {
                continue;
            };
            let Some(g) = a.groups else { continue };
            let kind = (g.size, a.dim);
            if g.source {
                (made, picked) = (Some(kind), false);
            }
            if let Some(i) = g.index {
                picked = true;
                match i.areas {
                    Some(own) if own.source => areas = Some((kind, own.size, own.picks)),
                    Some(own) if areas != Some((kind, own.size, own.picks)) => {
                        return invalid(format!("layer {layer} has no areas to look into"));
                    }
                    _ => {}
                }
            }
            if made != Some(kind) || !picked {
                return invalid(format!("layer {layer} has no groups to read"));
            }
        }
        let grouped = |block: &Block| match &block.op {
            Op::VectorAttention(a) => a.groups.is_some(),
            _ => false,
        };
        if self.draft_sequence().any(|(_, block)| grouped(block))
            || (made.is_some() && self.loops.is_some())
        {
            return invalid("groups do not work in loops and draft layers");
        }
        Ok(())
    }

    /// Later runs only make sense for blocks that keep nothing or know where to look, and picks have to come
    /// from somewhere.
    fn check_cycles(&self, layers: usize) -> Result<(), RecipeError> {
        let mut picked = false;
        for (layer, block) in self.sequence(layers).chain(self.draft_sequence()) {
            let Op::LatentAttention(a) = &block.op else {
                continue;
            };
            picked |= a.index.is_some_and(|i| i.group == 1);
            if a.follows && !picked {
                return invalid(format!("no index has picked tokens for layer {layer}"));
            }
        }
        let Some(c) = &self.cycles else {
            return Ok(());
        };
        let known = |block: &Block| match &block.op {
            Op::LatentAttention(a) => a.follows || a.index.is_some_and(|i| i.group == 1),
            Op::Mlp(_) | Op::Moe(_) => true,
            _ => false,
        };
        let inside = (c.first..c.first + c.layers).filter(|layer| *layer < layers);
        if c.layers == 0
            || c.first + c.layers > layers
            || c.count < 2
            || c.window == 0
            || self.loops.is_some()
            || self.streams.is_some()
            || !inside.flat_map(|layer| self.layer(layer)).all(known)
        {
            return invalid("invalid cycles of layers");
        }
        Ok(())
    }

    /// How often `layer` runs for a token.
    pub fn passes(&self, layer: usize) -> usize {
        match &self.loops {
            Some(l) if (l.first..l.first + l.layers).contains(&layer) => l.passes,
            _ if self.cycles(layer) => self.cycles.map_or(1, |c| c.count),
            _ => 1,
        }
    }

    /// Whether `layer` is one of the [`Cycles`].
    pub fn cycles(&self, layer: usize) -> bool {
        self.cycles
            .is_some_and(|c| (c.first..c.first + c.layers).contains(&layer))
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

    /// The tensors that give `weights` weights of some kinds for `count` streams.
    fn hyper(
        kinds: usize,
        weights: usize,
        count: usize,
        h: usize,
    ) -> Vec<(&'static str, Vec<usize>)> {
        vec![
            ("hyper_connection.weight", vec![weights, count * h]),
            ("hyper_connection.bias", vec![weights]),
            ("hyper_connection.scale", vec![kinds]),
        ]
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
            let count = self.streams.map_or(1, |s| s.count);
            for (name, shape, category, expert) in block.op.weights(h, count) {
                add(format!("{prefix}.{name}"), shape, category, l, expert);
            }
            // The draft layers have a single stream.
            let mixing = self.streams.filter(|_| l.is_some()).map(|s| s.mixing);
            let mixes = match (mixing, block.op.mixes()) {
                (Some(Mixing::Fixed { .. }), names) => {
                    names.iter().map(|name| (*name, vec![count])).collect()
                }
                (Some(Mixing::Hyper { .. }), [_, ..]) => Self::hyper(2, 2 * count, count, h),
                (Some(Mixing::Balanced { .. }), [_, ..]) => {
                    Self::hyper(3, (2 + count) * count, count, h)
                }
                _ => Vec::new(),
            };
            for (name, shape) in mixes {
                let name = format!("{prefix}.{name}");
                add(name, shape, TensorCategory::Residual, l, None);
            }
        }
        // At the end of the model, the streams are only read.
        let end = match self.streams {
            Some(Streams {
                count,
                mixing: Mixing::Fixed { .. },
            }) => vec![("read_mix", vec![count])],
            Some(Streams {
                count,
                mixing: Mixing::Hyper { .. },
            }) => Self::hyper(1, count, count, h),
            // The last block has already made these weights.
            Some(_) | None => Vec::new(),
        };
        for (name, shape) in end {
            let name = format!("model.{name}");
            add(name, shape, TensorCategory::Residual, None, None);
        }
        if self.draft.is_some() {
            for name in ["embed_norm", "state_norm", "norm"] {
                let name = format!("{}.{name}.weight", Self::DRAFT);
                add(name, vec![h], TensorCategory::Norm, None, None);
            }
            let name = format!("{}.in_proj.weight", Self::DRAFT);
            add(name, vec![h, 2 * h], TensorCategory::Residual, None, None);
        }
        for run in 0..self.cycles.map_or(0, |c| c.count) {
            let name = |kind: &str| format!("model.cycles.{run}.{kind}");
            let residual = TensorCategory::Residual;
            add(name("weight"), vec![1, h], residual, None, None);
            add(name("bias"), vec![1], residual, None, None);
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
