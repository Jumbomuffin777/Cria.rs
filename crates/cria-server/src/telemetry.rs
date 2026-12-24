//! What the engine is doing: `/slots` as JSON and `/metrics` for Prometheus.

use crate::engine::Snapshot;
use cria_runtime::{SlotInfo, SlotStatus};
use serde_json::{Value, json};
use std::fmt::Write;

fn status(status: SlotStatus, paused: bool) -> &'static str {
    match status {
        _ if paused => "paused",
        SlotStatus::Queued => "queued",
        SlotStatus::Prefilling => "prefilling",
        SlotStatus::Decoding => "decoding",
        SlotStatus::Finished => "finished",
        SlotStatus::Cancelled => "cancelled",
    }
}

/// Every slot with its request, and the requests that wait for one. Texts are not shown.
pub fn slots(s: &Snapshot) -> Value {
    let request = |r: &SlotInfo| {
        json!({
            "slot": r.slot,
            "request": r.id,
            "status": status(r.status, r.paused),
            "prompt_tokens": r.prompt_tokens,
            "generated_tokens": r.generated_tokens,
            "processed_tokens": r.processed_tokens,
            "pages": r.pages,
        })
    };
    let slot = |index: usize| match s.requests.iter().find(|r| r.slot == Some(index)) {
        Some(running) => request(running),
        None => json!({ "slot": index, "request": null, "status": "idle" }),
    };
    let queued = s.requests.iter().filter(|r| r.slot.is_none());
    json!({
        "slots": (0..s.metrics.max_slots).map(slot).collect::<Vec<_>>(),
        "queued": queued.map(request).collect::<Vec<_>>(),
    })
}

/// All counters in the text format of Prometheus.
pub fn metrics(s: &Snapshot) -> String {
    let (m, t) = (&s.metrics, &s.times);
    let mut out = String::new();
    let mut add = |name: &str, kind: &str, help: &str, values: &[(&str, f64)]| {
        // Writing to a string cannot fail.
        let _ = writeln!(out, "# HELP cria_{name} {help}\n# TYPE cria_{name} {kind}");
        for (label, value) in values {
            let label = match label.split_once('=') {
                Some((key, label)) => format!("{{{key}=\"{label}\"}}"),
                None => String::new(),
            };
            let _ = writeln!(out, "cria_{name}{label} {value}");
        }
    };
    let n = |value: usize| value as f64;
    let healthy = [("", f64::from(u8::from(s.healthy)))];
    add("healthy", "gauge", "Whether the last step worked", &healthy);
    add(
        "slots",
        "gauge",
        "Requests that can run at once",
        &[("", n(m.max_slots))],
    );
    let requests = [
        ("state=running", n(m.active_slots)),
        ("state=queued", n(m.queued)),
    ];
    add("requests", "gauge", "Requests right now", &requests);
    let ended = [
        ("end=completed", n(m.completed_slots)),
        ("end=cancelled", n(m.cancelled_slots)),
    ];
    add("requests_total", "counter", "Requests that ended", &ended);
    let help = "Requests that had to give up their pages and start over";
    add(
        "preemptions_total",
        "counter",
        help,
        &[("", n(m.preempted))],
    );
    let prompt = [
        ("source=computed", n(m.prefix_tokens_computed)),
        ("source=cache", n(m.prefix_tokens_reused)),
    ];
    add("prompt_tokens_total", "counter", "Prompt tokens", &prompt);
    let help = "Tokens in answers";
    add(
        "generated_tokens_total",
        "counter",
        help,
        &[("", n(m.generated_tokens))],
    );
    let drafts = [
        ("result=accepted", n(m.accepted_tokens)),
        ("result=rejected", n(m.drafted_tokens - m.accepted_tokens)),
    ];
    add(
        "draft_tokens_total",
        "counter",
        "Guesses that were checked",
        &drafts,
    );
    add(
        "steps_total",
        "counter",
        "Steps of the engine",
        &[("", n(m.steps))],
    );
    let pages = [
        ("state=used", n(m.pages_allocated)),
        ("state=free", n(m.pages_total - m.pages_allocated)),
    ];
    add("pages", "gauge", "Pages of keys and values", &pages);
    let help = "Pages that hold cached prefixes";
    add("cached_pages", "gauge", help, &[("", n(m.pages_cached))]);
    let help = "Prompt states that can be resumed";
    add("snapshots", "gauge", help, &[("", n(m.snapshots))]);
    let host = [
        ("part=inputs", t.inputs),
        ("part=launch", t.launch),
        ("part=picks", t.picks),
        ("part=experts", t.experts),
        ("part=swaps", t.swaps),
        ("part=logits", t.logits),
        ("part=drafts", t.drafts),
    ];
    add(
        "host_seconds_total",
        "counter",
        "Where the host spent its time",
        &host,
    );
    if let Some(memory) = s.memory {
        let memory = [
            ("state=used", memory.used as f64),
            ("state=reserved", memory.reserved as f64),
        ];
        let help = "Device memory of the engine";
        add("device_memory_bytes", "gauge", help, &memory);
    }
    out
}
