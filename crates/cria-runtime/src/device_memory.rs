//! Device memory that stays where it is.

use cubecl::MemoryScope;
use cubecl::prelude::Client;
use cubecl_environment::stream::StreamId;

/// Run `load` with an allocation of its own for every buffer. Weights and the buffers of an engine live as long
/// as the engine, so they need no room to grow. Pools would add some, and CubeCL moves the pages of a pool
/// before it records a step. For large models that needs room for two copies.
///
/// All `clients` work on `stream`. CubeCL opens such a window on the stream of the thread, and not on that of
/// the client, so the thread has to join it.
pub(crate) fn fixed<R: Send>(
    clients: &[Client],
    stream: StreamId,
    load: impl FnOnce() -> R + Send,
) -> R {
    fn within<'a, R: Send>(clients: &'a [Client], load: Box<dyn FnOnce() -> R + Send + 'a>) -> R {
        match clients.split_first() {
            Some((client, rest)) => {
                client.memory_persistent_allocation((), move |()| within(rest, load))
            }
            None => load(),
        }
    }
    stream.executes(|| within(clients, Box::new(load)))
}

/// Bytes on the device in allocations of their own, and in pools, for the stream of `client`.
pub(crate) fn held(client: &Client) -> (u64, u64) {
    let (mut fixed, mut pooled) = (0, 0);
    for stream in client.memory_report(MemoryScope::CurrentStream).streams {
        fixed += stream.pools.persistent.usage.bytes_reserved;
        let pools = stream.pools.dynamic.iter();
        pooled += pools.map(|pool| pool.usage.bytes_reserved).sum::<u64>();
    }
    (fixed, pooled)
}
