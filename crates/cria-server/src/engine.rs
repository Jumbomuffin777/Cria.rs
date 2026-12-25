//! The thread that owns the model.
//!
//! An engine belongs to one thread, which runs step after step. Requests reach it through a channel,
//! and every request gets its tokens back through a channel of its own.

use cria_runtime::{
    DeviceMemory, EventKind, FinishReason, Limits, Request, RuntimeError, SlotInfo, SlotManager,
    SlotMetrics, StepTimes,
};
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc as updates, oneshot};

/// Updates that can wait in the channel of a request.
const UPDATES: usize = 64;
/// Tokens that can wait beside a full channel until the request pauses.
const UNREAD: usize = 4096;
/// How long a paused request keeps its slot.
const PATIENCE: Duration = Duration::from_secs(300);
/// Time between two looks at readers that are behind while no step can run.
const POLL: Duration = Duration::from_millis(10);

/// News about a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Update {
    Tokens(Vec<u32>),
    /// The answer is complete. `reused` prompt tokens came from the prefix cache.
    Finished {
        reason: FinishReason,
        reused: usize,
    },
    /// The engine gave the request up.
    Failed(String),
}

enum Command {
    Submit(
        Box<Request>,
        updates::Sender<Update>,
        oneshot::Sender<Result<usize, RuntimeError>>,
    ),
    Cancel(usize),
    Inspect(oneshot::Sender<Snapshot>),
    Stop,
}

/// What the engine is doing right now.
#[derive(Debug, Clone)]
pub struct Snapshot {
    /// Running and waiting requests.
    pub requests: Vec<SlotInfo>,
    pub metrics: SlotMetrics,
    pub times: StepTimes,
    pub memory: Option<DeviceMemory>,
    pub drafter: Option<&'static str>,
    /// Whether the last step worked.
    pub healthy: bool,
}

/// Sends requests to the engine. The engine ends when all copies and all tickets are gone.
#[derive(Clone)]
pub struct Engine {
    commands: mpsc::Sender<Command>,
    limits: Limits,
}

/// Completes when the engine has ended and its memory is free again.
pub type Ended = oneshot::Receiver<()>;

impl Engine {
    /// Load a model with `open` on a new thread, and serve it there.
    pub async fn start<F>(open: F) -> Result<(Self, Ended), RuntimeError>
    where
        F: FnOnce() -> Result<SlotManager, RuntimeError> + Send + 'static,
    {
        let gone = || RuntimeError::Model("the engine stopped while it was loading".into());
        let (commands, receiver) = mpsc::channel();
        let (ready, loaded) = oneshot::channel();
        // Nothing is sent here. Even a panic of the thread drops the sender.
        let (alive, ended) = oneshot::channel();
        let run = move || {
            let _alive: oneshot::Sender<()> = alive;
            match open() {
                Ok(slots) => {
                    if ready.send(Ok(slots.limits())).is_ok() {
                        Worker::new(slots, receiver).run();
                    }
                }
                Err(e) => drop(ready.send(Err(e))),
            }
        };
        std::thread::Builder::new()
            .name("cria-engine".into())
            .spawn(run)
            .map_err(|e| RuntimeError::Model(format!("no thread for the engine: {e}")))?;
        let limits = loaded.await.map_err(|_| gone())??;
        Ok((Self { commands, limits }, ended))
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Queue a request. `None` means that the engine has ended.
    pub async fn submit(&self, request: Request) -> Option<Result<Ticket, RuntimeError>> {
        let (sender, updates) = updates::channel(UPDATES);
        let (reply, id) = oneshot::channel();
        let command = Command::Submit(Box::new(request), sender, reply);
        self.commands.send(command).ok()?;
        let ticket = |id| Ticket {
            id,
            commands: self.commands.clone(),
            updates,
        };
        Some(id.await.ok()?.map(ticket))
    }

    pub async fn inspect(&self) -> Option<Snapshot> {
        let (reply, snapshot) = oneshot::channel();
        self.commands.send(Command::Inspect(reply)).ok()?;
        snapshot.await.ok()
    }

    /// Give up all requests and end the engine.
    pub fn stop(&self) {
        // It may have ended already.
        let _ = self.commands.send(Command::Stop);
    }
}

/// A request that runs or waits. Dropping it stops the request and frees its slot.
pub struct Ticket {
    id: usize,
    commands: mpsc::Sender<Command>,
    updates: updates::Receiver<Update>,
}

impl Ticket {
    /// The next news, or `None` after the last one.
    pub async fn next(&mut self) -> Option<Update> {
        self.updates.recv().await
    }

    /// Stop the request. Its last update still comes.
    pub fn cancel(&self) {
        // It may have ended already.
        let _ = self.commands.send(Command::Cancel(self.id));
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// The reading side of a request.
struct Reader {
    updates: updates::Sender<Update>,
    /// Updates that do not fit in the channel. New tokens join the ones that wait already.
    waiting: VecDeque<Update>,
    /// Since when the request is paused.
    paused: Option<Instant>,
}

impl Reader {
    fn add(&mut self, token: u32) {
        match self.waiting.back_mut() {
            Some(Update::Tokens(tokens)) => tokens.push(token),
            _ => self.waiting.push_back(Update::Tokens(vec![token])),
        }
    }

    /// Pass on as much as possible. Returns false if there is nobody or nothing left to pass it to.
    fn flush(&mut self) -> bool {
        while let Some(update) = self.waiting.pop_front() {
            let last = !matches!(update, Update::Tokens(_));
            match self.updates.try_send(update) {
                Ok(()) if last => return false,
                Ok(()) => {}
                Err(TrySendError::Full(update)) => {
                    self.waiting.push_front(update);
                    return true;
                }
                Err(TrySendError::Closed(_)) => return false,
            }
        }
        true
    }

    fn unread(&self) -> usize {
        match self.waiting.front() {
            Some(Update::Tokens(tokens)) => tokens.len(),
            _ => 0,
        }
    }
}

struct Worker {
    slots: SlotManager,
    commands: mpsc::Receiver<Command>,
    readers: HashMap<usize, Reader>,
    healthy: bool,
}

impl Worker {
    fn new(slots: SlotManager, commands: mpsc::Receiver<Command>) -> Self {
        Self {
            slots,
            commands,
            readers: HashMap::new(),
            healthy: true,
        }
    }

    fn run(mut self) {
        let mut idle = true;
        while self.listen(idle) {
            idle = match self.slots.step_all() {
                Ok(rows) => {
                    self.healthy |= rows > 0;
                    rows == 0
                }
                Err(e) => {
                    tracing::error!("a step failed: {e}");
                    self.healthy = false;
                    self.give_up(&format!("the engine failed: {e}"));
                    true
                }
            };
            self.deliver();
        }
        self.give_up("the server is shutting down");
        self.deliver();
    }

    /// Follow all commands that arrived. Without work, wait for one. Returns false at the end.
    fn listen(&mut self, idle: bool) -> bool {
        let mut first = None;
        if idle {
            let command = match self.readers.is_empty() {
                true => self
                    .commands
                    .recv()
                    .map_err(|_| RecvTimeoutError::Disconnected),
                // Someone is behind with reading.
                false => self.commands.recv_timeout(POLL),
            };
            first = match command {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return false,
            };
        }
        loop {
            let command = match first.take().map_or_else(|| self.commands.try_recv(), Ok) {
                Ok(command) => command,
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => return false,
            };
            if !self.follow(command) {
                return false;
            }
        }
    }

    fn follow(&mut self, command: Command) -> bool {
        match command {
            Command::Submit(request, updates, reply) => {
                let id = self.slots.submit(*request);
                if let Ok(id) = id {
                    let reader = Reader {
                        updates,
                        waiting: VecDeque::new(),
                        paused: None,
                    };
                    self.readers.insert(id, reader);
                }
                // If the client is gone by now, the next update finds out.
                let _ = reply.send(id);
            }
            Command::Cancel(id) => {
                self.slots.cancel_slot(id);
            }
            Command::Inspect(reply) => {
                let _ = reply.send(Snapshot {
                    requests: self.slots.slots(),
                    metrics: self.slots.metrics(),
                    times: self.slots.executor().times(),
                    memory: self.slots.executor().memory(),
                    drafter: self.slots.drafter(),
                    healthy: self.healthy,
                });
            }
            Command::Stop => return false,
        }
        true
    }

    /// End all requests with an error.
    fn give_up(&mut self, why: &str) {
        self.slots.drain_and_clear();
        for reader in self.readers.values_mut() {
            reader.waiting.push_back(Update::Failed(why.into()));
        }
    }

    /// Pass on what happened, and look after readers that are behind.
    fn deliver(&mut self) {
        for event in self.slots.take_events() {
            if let EventKind::Token(token) = event.kind
                && let Some(reader) = self.readers.get_mut(&event.id)
            {
                reader.add(token);
            }
        }
        for output in self.slots.take_outputs() {
            if let Some(reader) = self.readers.get_mut(&output.slot_id) {
                reader.waiting.push_back(Update::Finished {
                    reason: output.reason,
                    reused: output.prefix_tokens_reused.min(output.prompt_tokens.len()),
                });
            }
        }
        let slots = &mut self.slots;
        self.readers.retain(|&id, reader| {
            let open = reader.flush();
            let stuck = reader
                .paused
                .is_some_and(|since| since.elapsed() > PATIENCE);
            if !open || stuck {
                // This does nothing if the request has finished.
                slots.cancel_slot(id);
                return false;
            }
            match reader.paused {
                None if reader.unread() > UNREAD => {
                    reader.paused = Some(Instant::now());
                    slots.set_paused(id, true);
                }
                Some(_) if reader.unread() == 0 => {
                    reader.paused = None;
                    slots.set_paused(id, false);
                }
                _ => {}
            }
            true
        });
    }
}
