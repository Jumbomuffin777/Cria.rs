//! `cria-runtime`: Qwen4 execution engine (`ReferenceEngine`, `GpuEngine`, and `MultiGpuEngine`).

pub mod gpu_engine;
pub mod math;
pub mod reference;
pub mod state;

pub use gpu_engine::*;
pub use math::*;
pub use reference::*;
pub use state::*;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("OCP bundle error: {0}")]
    Ocp(#[from] cria_ocp::OcpError),

    #[error("kernel error: {0}")]
    Kernel(#[from] cria_kernels::KernelError),

    #[error("model error: {0}")]
    Model(String),

    #[error("device readback error: {0}")]
    Readback(String),
}
