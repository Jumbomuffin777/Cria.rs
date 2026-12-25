//! Canonical OCP Microscaling (`.cria`) intake, codec, streaming packer, and zero-copy `mmap` reader.

pub mod codec;
pub mod format;
pub mod intake;
pub mod packer;
pub mod reader;

pub use codec::*;
pub use format::*;
pub use intake::*;
pub use packer::*;
pub use reader::*;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum OcpError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("recipe error: {0}")]
    Recipe(#[from] cria_recipes::RecipeError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("GGUF error: {0}")]
    Gguf(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("invalid OCP shard header: {0}")]
    InvalidHeader(String),

    #[error("SHA-256 verification failed for shard {shard}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        shard: String,
        expected: String,
        actual: String,
    },

    #[error("tensor not found: {0}")]
    TensorNotFound(String),

    #[error("shape/buffer mismatch: {0}")]
    InvalidShape(String),
}
