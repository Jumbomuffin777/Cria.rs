//! Serve the scripted model, for the SDK tests in `tests/sdk`.
//!
//! `cargo run -p cria-server --example scripted -- 127.0.0.1:8080`

mod model;

use cria_server::{Engine, Server};
use std::time::Duration;
use tokio::net::TcpListener;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let address = std::env::args().nth(1);
    let address = address.unwrap_or_else(|| "127.0.0.1:8080".into());
    let key = std::env::var("CRIA_API_KEY").ok();
    let profile = match std::env::var("CRIA_PROFILE").ok().as_deref() {
        Some(name) => model::Profile::from_name(name)
            .ok_or_else(|| format!("unknown CRIA_PROFILE '{name}'"))?,
        None => model::Profile::Qwen4,
    };
    tokio::runtime::Runtime::new()?.block_on(async {
        let (engine, _) =
            Engine::start(move || Ok(model::slots_for(profile, Duration::from_millis(1)))).await?;
        let listener = TcpListener::bind(address).await?;
        println!("listening on http://{}", listener.local_addr()?);
        let server = Server::new(engine, model::settings_for(profile, key));
        Ok(server.serve(listener, std::future::pending()).await?)
    })
}
