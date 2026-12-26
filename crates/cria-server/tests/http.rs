//! The server over real connections, with a scripted model behind it.

#[path = "../examples/scripted/model.rs"]
mod model;

use cria_server::{Engine, Server};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};
use tokio::runtime::Runtime;
use tokio::sync::oneshot;

/// A running server. It stops when this is dropped.
struct Running {
    address: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    ended: Option<cria_server::Ended>,
    runtime: Runtime,
}

struct Reply {
    status: u16,
    headers: HashMap<String, String>,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// Name and data of every event. Comments are left out.
    fn events(&self) -> Vec<(String, String)> {
        assert_eq!(self.headers["content-type"], "text/event-stream");
        let field = |event: &str, name: &str| {
            let mut lines = event.lines();
            lines.find_map(|l| Some(l.strip_prefix(name)?.strip_prefix(": ")?.to_owned()))
        };
        let events = self.body.split("\n\n").filter(|e| !e.is_empty());
        events
            .filter_map(|e| Some((field(e, "event").unwrap_or_default(), field(e, "data")?)))
            .collect()
    }

    /// Data of the events of a chat completion, which ends with `[DONE]`.
    fn chunks(&self) -> Vec<Value> {
        let mut events = self.events();
        assert_eq!(events.pop().unwrap().1, "[DONE]");
        let chunks = events
            .iter()
            .map(|(_, data)| serde_json::from_str(data).unwrap());
        chunks.collect()
    }
}

fn start(key: Option<&str>, step: Duration) -> Running {
    start_profile(model::Profile::Qwen4, key, step)
}

fn start_profile(profile: model::Profile, key: Option<&str>, step: Duration) -> Running {
    let runtime = Runtime::new().unwrap();
    let key = key.map(String::from);
    let (address, stop, ended) = runtime.block_on(async {
        let (engine, ended) = Engine::start(move || Ok(model::slots_for(profile, step)))
            .await
            .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        let server = Server::new(engine, model::settings_for(profile, key));
        tokio::spawn(server.serve(listener, async { drop(stopped.await) }));
        (address, stop, ended)
    });
    Running {
        address,
        stop: Some(stop),
        ended: Some(ended),
        runtime,
    }
}

impl Running {
    /// Send a request and leave the answer to the caller.
    fn open(&self, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> TcpStream {
        let mut stream = TcpStream::connect(self.address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        let mut head = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
        let usual = [("Host", "localhost"), ("Content-Type", "application/json")];
        for (name, value) in usual {
            if !headers.iter().any(|h| h.0 == name) {
                head += &format!("{name}: {value}\r\n");
            }
        }
        for (name, value) in headers {
            head += &format!("{name}: {value}\r\n");
        }
        let request = format!("{head}Content-Length: {}\r\n\r\n{body}", body.len());
        stream.write_all(request.as_bytes()).unwrap();
        stream
    }

    fn send(&self, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> Reply {
        read(self.open(method, path, headers, body))
    }

    fn get(&self, path: &str) -> Reply {
        self.send("GET", path, &[], "")
    }

    fn post(&self, path: &str, body: &Value) -> Reply {
        self.send("POST", path, &[], &body.to_string())
    }

    /// Ask with one message, and further settings from `more`.
    fn ask(&self, path: &str, script: &str, more: Value) -> Reply {
        self.post(path, &request(script, more))
    }

    fn slots(&self) -> Vec<Value> {
        let slots = self.get("/slots").json()["slots"].clone();
        serde_json::from_value(slots).unwrap()
    }

    /// Wait until `test` holds for the slots.
    fn wait_for(&self, what: &str, test: impl Fn(&[Value]) -> bool) {
        let start = Instant::now();
        while !test(&self.slots()) {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "never {what}: {:?}",
                self.slots()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn wait_until_idle(&self) {
        self.wait_for("idle", |slots| slots.iter().all(|s| s["status"] == "idle"));
    }
}

fn read(mut stream: TcpStream) -> Reply {
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).unwrap();
    let split = bytes
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("a complete head");
    let head = String::from_utf8(bytes[..split].to_vec()).unwrap();
    let mut lines = head.lines();
    let status = lines
        .next()
        .unwrap()
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers: HashMap<_, _> = lines
        .map(|l| l.split_once(": ").unwrap())
        .map(|(name, value)| (name.to_lowercase(), value.to_owned()))
        .collect();
    let mut rest = &bytes[split + 4..];
    let mut body = Vec::new();
    if headers
        .get("transfer-encoding")
        .is_some_and(|e| e == "chunked")
    {
        loop {
            let end = rest
                .windows(2)
                .position(|w| w == b"\r\n")
                .expect("a chunk size");
            let size = std::str::from_utf8(&rest[..end]).unwrap();
            let size = usize::from_str_radix(size, 16).unwrap();
            if size == 0 {
                break;
            }
            body.extend(&rest[end + 2..][..size]);
            rest = &rest[end + 2 + size + 2..];
        }
    } else {
        body.extend(rest);
    }
    Reply {
        status,
        headers,
        body: String::from_utf8(body).unwrap(),
    }
}

/// A body for either API. Both know `max_tokens`.
fn request(script: &str, more: Value) -> Value {
    let mut body = json!({
        "model": "any",
        "max_tokens": 10_000,
        "messages": [{ "role": "user", "content": format!("[[{script}]]") }],
    });
    let more = more.as_object().unwrap().clone();
    body.as_object_mut().unwrap().extend(more);
    body
}

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const FAST: Duration = Duration::ZERO;
const SLOW: Duration = Duration::from_millis(2);

const CALLS: &str = "Two sums.</think>I will add.\n<tool_call>\n<function=add>\n<parameter=a>\n1\n\
    </parameter>\n<parameter=note>\nsay \"hé\"\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n\
    <function=add>\n<parameter=a>\n2\n</parameter>\n</function>\n</tool_call>";

fn schema() -> Value {
    json!({
        "type": "object",
        "properties": { "a": { "type": "integer" }, "note": { "type": "string" } },
    })
}

fn openai_tools() -> Value {
    json!([{ "type": "function", "function": { "name": "add", "parameters": schema() } }])
}

fn anthropic_tools() -> Value {
    json!([{ "name": "add", "description": "Adds", "input_schema": schema() }])
}

#[test]
fn chat_completions_answer() {
    let server = start(None, FAST);
    let reply = server.ask(CHAT, "Hm.</think>\n\nGrüße!", json!({}));
    assert_eq!(reply.status, 200);
    assert!(reply.headers["x-request-id"].starts_with("req_"));
    let body = reply.json();
    let choice = &body["choices"][0];
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "scripted");
    assert_eq!(choice["message"]["content"], "Grüße!");
    assert_eq!(choice["message"]["reasoning_content"], "Hm.");
    assert_eq!(choice["finish_reason"], "stop");
    let usage = &body["usage"];
    // "Hm.", its end mark, two line breaks, eight bytes and the end of the turn.
    assert_eq!(usage["completion_tokens"], 15);
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 4);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
    // The same prompt again comes from the cache, except for its last page.
    let usage = server.ask(CHAT, "Hm.</think>\n\nGrüße!", json!({})).json()["usage"].clone();
    let cached = usage["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    let prompt = usage["prompt_tokens"].as_u64().unwrap();
    assert!(cached + 16 >= prompt && cached < prompt, "{usage}");

    let length = server.ask(
        CHAT,
        "abc",
        json!({ "max_tokens": 2, "reasoning_effort": "none" }),
    );
    let choice = length.json()["choices"][0].clone();
    assert_eq!(choice["message"]["content"], "ab");
    assert_eq!(choice["finish_reason"], "length");
    // The newer name of the limit wins, and sampled requests work as well.
    let more = json!({ "max_completion_tokens": 1, "temperature": 0.7, "top_p": 0.9, "seed": -3 });
    let one = server.ask(CHAT, "</think>abc", more).json();
    assert_eq!(one["usage"]["completion_tokens"], 1);
    let stop = server
        .ask(
            CHAT,
            "x</think>one, two, three",
            json!({ "stop": [", t", "two"] }),
        )
        .json();
    assert_eq!(stop["choices"][0]["message"]["content"], "one");
    assert_eq!(stop["choices"][0]["finish_reason"], "stop");
    server.wait_until_idle();
}

#[test]
fn chat_completions_stream() {
    let server = start(None, FAST);
    let script = "Hm.</think>Grüße, 東京 🙂!";
    let more = json!({ "stream": true, "stream_options": { "include_usage": true } });
    let chunks = server.ask(CHAT, script, more).chunks();
    let join = |name: &str| {
        let parts = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"][name].as_str());
        parts.collect::<String>()
    };
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({ "role": "assistant" })
    );
    assert_eq!(join("reasoning_content"), "Hm.");
    assert_eq!(join("content"), "Grüße, 東京 🙂!");
    let [.., last, usage] = &chunks[..] else {
        panic!("{chunks:?}");
    };
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["usage"], Value::Null);
    assert_eq!(usage["choices"], json!([]));
    let whole = server.ask(CHAT, script, json!({})).json();
    assert_eq!(
        usage["usage"]["completion_tokens"],
        whole["usage"]["completion_tokens"]
    );
    // Usage only comes on request.
    let chunks = server.ask(CHAT, script, json!({ "stream": true })).chunks();
    assert!(
        chunks
            .iter()
            .all(|c| c.get("usage").is_none() && c["choices"][0].is_object())
    );
}

#[test]
fn chat_completions_call_tools() {
    let server = start(None, FAST);
    let more = json!({ "tools": openai_tools() });
    let choice = server.ask(CHAT, CALLS, more).json()["choices"][0].clone();
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["content"], "I will add.\n");
    let calls = message["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    let arguments = r#"{"a": 1, "note": "say \"hé\""}"#;
    assert_eq!(
        calls[0]["function"],
        json!({ "name": "add", "arguments": arguments })
    );
    assert_eq!(calls[1]["function"]["arguments"], r#"{"a": 2}"#);

    let more = json!({ "tools": openai_tools(), "stream": true });
    let chunks = server.ask(CHAT, CALLS, more).chunks();
    let mut streamed = vec![String::new(); 2];
    let mut ids = 0;
    for call in chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0))
    {
        let index = call["index"].as_u64().unwrap() as usize;
        streamed[index] += call["function"]["arguments"].as_str().unwrap();
        ids += usize::from(call["id"].is_string());
    }
    assert_eq!(streamed, [arguments, r#"{"a": 2}"#]);
    assert_eq!(ids, 2);

    let one = json!({ "tools": openai_tools(), "parallel_tool_calls": false });
    let one = server.ask(CHAT, CALLS, one).json()["choices"][0].clone();
    assert_eq!(one["message"]["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(one["finish_reason"], "tool_calls");
    // Without tools, or when they are not allowed, the markup is only text.
    for more in [
        json!({}),
        json!({ "tools": openai_tools(), "tool_choice": "none" }),
    ] {
        let message = server.ask(CHAT, CALLS, more).json()["choices"][0]["message"].clone();
        assert!(message.get("tool_calls").is_none());
        assert!(
            message["content"]
                .as_str()
                .unwrap()
                .contains("<function=add>")
        );
    }
    // An answer that ends inside of a call must not look complete.
    let cut = json!({ "tools": openai_tools(), "max_tokens": 90 });
    let cut = server.ask(CHAT, CALLS, cut).json()["choices"][0].clone();
    assert_eq!(cut["finish_reason"], "length");
    let arguments = cut["message"]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    assert!(
        serde_json::from_str::<Value>(arguments).is_err(),
        "{arguments}"
    );
}

#[test]
fn a_required_tool_is_called() {
    let server = start(None, FAST);
    // The model wants to say something else, but the first tokens after its reasoning are given.
    let rest = "\n<parameter=a>\n5\n</parameter>\n</function>\n</tool_call>";
    let named = format!(
        "No tools!</think>{}{rest}",
        "x".repeat("T\n<function=add>".len())
    );
    let any = format!(
        "No tools!</think>{}=add>{rest}",
        "x".repeat("T\n<function".len())
    );
    let choice = json!({ "type": "function", "function": { "name": "add" } });
    for (script, choice) in [(&named, choice), (&any, json!("required"))] {
        let more = json!({ "tools": openai_tools(), "tool_choice": choice });
        let message = server.ask(CHAT, script, more).json()["choices"][0]["message"].clone();
        assert_eq!(message["reasoning_content"], "No tools!");
        let call = &message["tool_calls"][0]["function"];
        assert_eq!(call, &json!({ "name": "add", "arguments": "{\"a\": 5}" }));
    }
    for (script, choice) in [
        (&named, json!({ "type": "tool", "name": "add" })),
        (&any, json!({ "type": "any" })),
    ] {
        let more = json!({ "tools": anthropic_tools(), "tool_choice": choice });
        let reply = server.ask(MESSAGES, script, more).json();
        assert_eq!(reply["content"][1]["input"], json!({ "a": 5 }));
        assert_eq!(reply["stop_reason"], "tool_use");
    }
    let unknown = json!({ "tools": openai_tools(), "tool_choice": { "type": "function", "function": { "name": "sub" } } });
    assert_eq!(server.ask(CHAT, "x", unknown).status, 400);
    assert_eq!(
        server
            .ask(CHAT, "x", json!({ "tool_choice": "required" }))
            .status,
        400
    );
}

#[test]
fn messages_answer() {
    let server = start(None, FAST);
    let reply = server.ask(MESSAGES, "Hm.</think>Hi!", json!({}));
    assert!(reply.headers["request-id"].starts_with("req_"));
    let body = reply.json();
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    let thinking = json!({ "type": "thinking", "thinking": "Hm.", "signature": "local" });
    assert_eq!(
        body["content"],
        json!([thinking, { "type": "text", "text": "Hi!" }])
    );
    assert_eq!(
        (&body["stop_reason"], &body["stop_sequence"]),
        (&json!("end_turn"), &Value::Null)
    );
    assert_eq!(body["usage"]["output_tokens"], 8);
    let again = server.ask(MESSAGES, "Hm.</think>Hi!", json!({})).json()["usage"].clone();
    let sum = |usage: &Value| {
        let part = |name: &str| usage[name].as_u64().unwrap();
        part("input_tokens") + part("cache_read_input_tokens")
    };
    assert_eq!(sum(&again), sum(&body["usage"]));
    assert!(again["cache_read_input_tokens"].as_u64() > Some(0));

    let ask = |script: &str, more: Value| server.ask(MESSAGES, script, more).json();
    let off = ask("Hi!", json!({ "thinking": { "type": "disabled" } }));
    assert_eq!(off["content"], json!([{ "type": "text", "text": "Hi!" }]));
    let hidden = json!({ "thinking": { "type": "adaptive", "display": "omitted" } });
    assert_eq!(ask("Hm.</think>Hi!", hidden)["content"][0]["thinking"], "");
    let stop = ask(
        "</think>one two",
        json!({ "stop_sequences": ["zzz", " t"] }),
    );
    assert_eq!(
        (&stop["stop_reason"], &stop["stop_sequence"]),
        (&json!("stop_sequence"), &json!(" t"))
    );
    assert_eq!(stop["content"][0]["text"], "one");
    assert_eq!(
        ask("</think>one", json!({ "max_tokens": 2 }))["stop_reason"],
        "max_tokens"
    );
    // Preparing the cache needs no answer.
    let none = ask("x", json!({ "max_tokens": 0 }));
    assert_eq!(
        (&none["content"], &none["stop_reason"]),
        (&json!([]), &json!("max_tokens"))
    );

    let more = json!({ "tools": anthropic_tools() });
    let calls = ask(CALLS, more.clone());
    assert_eq!(calls["stop_reason"], "tool_use");
    assert_eq!(calls["content"][1]["text"], "I will add.\n");
    assert_eq!(
        calls["content"][2]["input"],
        json!({ "a": 1, "note": "say \"hé\"" })
    );
    assert_eq!(calls["content"][3]["input"], json!({ "a": 2 }));
    let one = json!({ "tools": anthropic_tools(), "tool_choice": { "type": "auto", "disable_parallel_tool_use": true } });
    assert_eq!(ask(CALLS, one)["content"].as_array().unwrap().len(), 3);
    let cut = json!({ "tools": anthropic_tools(), "max_tokens": 90 });
    let cut = ask(CALLS, cut);
    assert_eq!(cut["stop_reason"], "max_tokens");
    assert!(cut["content"][2]["input"].is_object());

    let count = server
        .post("/v1/messages/count_tokens", &request("x", more))
        .json();
    let usage = ask("x", json!({ "tools": anthropic_tools(), "max_tokens": 0 }))["usage"].clone();
    assert_eq!(count["input_tokens"].as_u64(), Some(sum(&usage)));
}

#[test]
fn messages_stream() {
    let server = start(None, FAST);
    let more = json!({ "stream": true, "tools": anthropic_tools() });
    let events = server.ask(MESSAGES, CALLS, more).events();
    let mut names = Vec::new();
    let mut parts = HashMap::<(u64, String), String>::new();
    for (name, data) in &events {
        let data: Value = serde_json::from_str(data).unwrap();
        assert_eq!(&data["type"], name);
        let index = data["index"].as_u64();
        let label = match name.as_str() {
            "content_block_start" => {
                format!("start {}", data["content_block"]["type"].as_str().unwrap())
            }
            "content_block_delta" => {
                let delta = data["delta"].as_object().unwrap();
                let (field, text) = delta.iter().find(|(name, _)| *name != "type").unwrap();
                let part = parts.entry((index.unwrap(), field.clone())).or_default();
                *part += text.as_str().unwrap();
                field.clone()
            }
            other => other.into(),
        };
        if names.last() != Some(&label) {
            names.push(label);
        }
    }
    let expected = [
        "message_start",
        "start thinking",
        "thinking",
        "signature",
        "content_block_stop",
        "start text",
        "text",
        "content_block_stop",
        "start tool_use",
        "partial_json",
        "content_block_stop",
        "start tool_use",
        "partial_json",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ];
    assert_eq!(names, expected);
    let part = |index: u64, name: &str| parts[&(index, name.to_owned())].as_str();
    assert_eq!(part(0, "thinking"), "Two sums.");
    assert_eq!(part(1, "text"), "I will add.\n");
    assert_eq!(part(2, "partial_json"), r#"{"a": 1, "note": "say \"hé\""}"#);
    assert_eq!(part(3, "partial_json"), r#"{"a": 2}"#);
    let end: Value = serde_json::from_str(&events[events.len() - 2].1).unwrap();
    assert_eq!(
        end["delta"],
        json!({ "stop_reason": "tool_use", "stop_sequence": null })
    );
    assert!(end["usage"]["output_tokens"].as_u64() > Some(100));
}

/// What the model sees of a conversation with earlier calls. The script sits in the last message, so an
/// answer proves that everything before it was accepted.
#[test]
fn conversations_go_on_after_tools() {
    let server = start(None, FAST);
    let call = json!({ "id": "a", "type": "function", "function": { "name": "add", "arguments": "{\"a\": 1}" } });
    let chat = json!({ "tools": openai_tools(), "messages": [
        { "role": "developer", "content": "Be exact." },
        { "role": "user", "content": [{ "type": "text", "text": "1+1?" }] },
        { "role": "assistant", "content": null, "refusal": null, "reasoning_content": "Hm.", "tool_calls": [call] },
        { "role": "tool", "tool_call_id": "a", "content": "[[It is 2.</think>2]]" },
    ] });
    let reply = server.post(CHAT, &chat).json();
    assert_eq!(reply["choices"][0]["message"]["content"], "2");
    let messages = json!({ "max_tokens": 50, "tools": anthropic_tools(), "system": [
        { "type": "text", "text": "x-anthropic-billing-header: 123;" },
        { "type": "text", "text": "Be exact.", "cache_control": { "type": "ephemeral" } },
    ], "messages": [
        { "role": "user", "content": "1+1?" },
        { "role": "assistant", "content": [
            { "type": "thinking", "thinking": "Hm.", "signature": "local" },
            { "type": "redacted_thinking", "data": "x" },
            { "type": "tool_use", "id": "a", "name": "add", "input": { "a": 1 } },
        ] },
        { "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "a", "content": [{ "type": "text", "text": "2" }] },
            { "type": "text", "text": "[[It is 2.</think>2]]" },
        ] },
        { "role": "system", "content": "The user is in a hurry." },
    ] });
    let reply = server.post(MESSAGES, &messages).json();
    assert_eq!(reply["content"][1]["text"], "2");
    // The line for Anthropic's servers does not reach the model.
    let mut other = messages.clone();
    other["system"][0]["text"] = "x-anthropic-billing-header: 456;".into();
    let count = |body: &Value| server.post("/v1/messages/count_tokens", body).json();
    assert_eq!(count(&messages), count(&other));
    other["system"][0]["text"] = "456".into();
    assert_ne!(count(&messages), count(&other));
}

#[test]
fn wrong_requests_say_what_is_wrong() {
    let server = start(None, FAST);
    let wrong = |path: &str, more: Value, status: u16, text: &str| {
        let reply = server.ask(path, "x", more);
        assert_eq!(reply.status, status, "{}", reply.body);
        let body = reply.json();
        assert_eq!(body["type"], "error");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains(text), "{message}");
        body["error"].clone()
    };
    for (name, value) in [
        ("n", json!(2)),
        ("logprobs", json!(true)),
        ("logit_bias", json!({ "5": 1 })),
        ("presence_penalty", json!(0.5)),
        ("response_format", json!({ "type": "json_object" })),
        ("functions", json!([])),
        ("modalities", json!(["text", "audio"])),
        ("web_search_options", json!({})),
    ] {
        let error = wrong(CHAT, json!({ name: value }), 400, "not supported");
        assert_eq!(error["param"], name);
        assert_eq!(error["code"], "unsupported_parameter");
    }
    // Values that ask for nothing special are fine.
    let usual = json!({ "n": 1, "logprobs": false, "logit_bias": {}, "frequency_penalty": 0, "response_format": { "type": "text" }, "stop": null, "unknown": 1 });
    assert_eq!(server.ask(CHAT, "x", usual).status, 200);
    wrong(
        CHAT,
        json!({ "temperature": 3 }),
        400,
        "temperature must be between 0 and 2",
    );
    wrong(CHAT, json!({ "reasoning_effort": "huge" }), 400, "'huge'");
    wrong(CHAT, json!({ "messages": [] }), 400, "empty");
    wrong(
        CHAT,
        json!({ "messages": [{ "role": "wizard", "content": "x" }] }),
        400,
        "wizard",
    );
    wrong(CHAT, json!({ "messages": "x" }), 400, "messages");
    let image = json!([{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "x" } }] }]);
    wrong(
        CHAT,
        json!({ "messages": image }),
        400,
        "'image_url' is not supported",
    );
    let image = json!([{ "role": "user", "content": [{ "type": "image", "source": {} }] }]);
    wrong(
        MESSAGES,
        json!({ "messages": image }),
        400,
        "messages.0: content of type 'image'",
    );
    wrong(MESSAGES, json!({ "max_tokens": null }), 400, "max_tokens");
    let prefill =
        json!([{ "role": "user", "content": "x" }, { "role": "assistant", "content": "y" }]);
    wrong(MESSAGES, json!({ "messages": prefill }), 400, "prefill");
    wrong(
        MESSAGES,
        json!({ "tools": [{ "type": "web_search_20260318", "name": "web_search" }] }),
        400,
        "web_search",
    );
    wrong(
        MESSAGES,
        json!({ "output_config": { "format": { "type": "json_schema" } } }),
        400,
        "format",
    );
    // The SDK's tool runner counts on this code when a server does not store conversations.
    let thread = json!({ "thread": { "type": "continue", "previous_message_id": "msg_1" } });
    let error = wrong(MESSAGES, thread, 400, "does not store conversations");
    assert_eq!(error["details"]["error_code"], "thread_unsupported_request");
    let servers = json!({ "mcp_servers": [{ "type": "url", "url": "x", "name": "x" }] });
    wrong(MESSAGES, servers, 400, "mcp_servers");
    let nothing = json!({ "mcp_servers": [], "container": null, "metadata": {}, "new_field": 1 });
    assert_eq!(server.ask(MESSAGES, "x", nothing).status, 200);
    let long = "a".repeat(70_000);
    let error = wrong(
        CHAT,
        json!({ "messages": [{ "role": "user", "content": long }] }),
        400,
        "prompt is too long",
    );
    assert_eq!(error["code"], "context_length_exceeded");

    let send = |method: &str, path: &str, headers: &[(&str, &str)], body: &str| {
        let reply = server.send(method, path, headers, body);
        assert_eq!(reply.json()["type"], "error");
        reply.status
    };
    assert_eq!(send("POST", CHAT, &[], "{"), 400);
    assert_eq!(
        send("POST", CHAT, &[("Content-Type", "text/plain")], "{}"),
        415
    );
    assert_eq!(send("GET", CHAT, &[], ""), 405);
    assert_eq!(send("GET", "/v2/nothing", &[], ""), 404);
    assert_eq!(send("GET", "/v1/models/gpt", &[], ""), 404);
}

#[test]
fn models_fit_both_sdks() {
    let server = start(None, FAST);
    let list = server.get("/v1/models").json();
    let model = &list["data"][0];
    assert_eq!(
        (&list["object"], &list["has_more"]),
        (&json!("list"), &json!(false))
    );
    assert_eq!(
        (&model["id"], &model["object"]),
        (&json!("scripted"), &json!("model"))
    );
    assert_eq!(model["max_input_tokens"], model::LIMITS.context);
    assert_eq!(&server.get("/v1/models/scripted").json(), model);
}

#[test]
fn strangers_are_kept_out() {
    let open = start(None, FAST);
    let status = |server: &Running, headers: &[(&str, &str)], path| {
        server.send("GET", path, headers, "").status
    };
    assert_eq!(status(&open, &[("Host", "127.0.0.1:9")], "/slots"), 200);
    // A web page whose name points to this computer
    for path in ["/slots", "/v1/models", "/health"] {
        assert_eq!(status(&open, &[("Host", "evil.example")], path), 403);
    }
    let locked = start(Some("secret"), FAST);
    for wrong in [
        &[][..],
        &[("x-api-key", "secre")],
        &[("Authorization", "Bearer secreT")],
        &[("Authorization", "secret")],
    ] {
        let reply = locked.send("GET", "/v1/models", wrong, "");
        assert_eq!(
            (reply.status, &reply.json()["error"]["type"]),
            (401, &json!("authentication_error"))
        );
    }
    let any = ("Host", "my-pc.lan");
    assert_eq!(
        status(&locked, &[any, ("x-api-key", "secret")], "/v1/models"),
        200
    );
    assert_eq!(
        status(
            &locked,
            &[any, ("Authorization", "Bearer secret")],
            "/slots"
        ),
        200
    );
    assert_eq!(status(&locked, &[any], "/health"), 200);
    assert_eq!(status(&locked, &[any], "/metrics"), 401);
}

#[test]
fn requests_end_when_the_client_leaves() {
    let server = start(None, SLOW);
    let endless = |stream| request("</think>on and ...", json!({ "stream": stream })).to_string();
    let mut clients: Vec<_> = [
        (CHAT, true),
        (MESSAGES, true),
        (CHAT, false),
        (MESSAGES, false),
    ]
    .map(|(path, stream)| server.open("POST", path, &[], &endless(stream)))
    .into();
    server.wait_for("busy", |slots| {
        slots
            .iter()
            .all(|s| s["generated_tokens"].as_u64() > Some(5))
    });
    // Two more may wait, and the next one is refused in the way of each API.
    let queued = [(); 2].map(|()| server.open("POST", CHAT, &[], &endless(true)));
    let start = Instant::now();
    while server.get("/slots").json()["queued"]
        .as_array()
        .unwrap()
        .len()
        < 2
    {
        assert!(start.elapsed() < Duration::from_secs(5));
    }
    for (path, status) in [(CHAT, 503), (MESSAGES, 529)] {
        let reply = server.ask(path, "x", json!({}));
        assert_eq!(
            (reply.status, &reply.headers["retry-after"][..]),
            (status, "1")
        );
        assert_eq!(reply.json()["error"]["type"], "overloaded_error");
    }
    drop(queued);
    let mut some = [0; 64];
    assert!(clients[0].read(&mut some).unwrap() > 0);
    clients.clear();
    server.wait_until_idle();
    let metrics = server.get("/metrics").body;
    assert!(
        metrics.contains("cria_requests_total{end=\"cancelled\"} 6\n"),
        "{metrics}"
    );
    // Answers do not hold pages, except for the prompts in the cache.
    let value = |name: &str| {
        let line = metrics.lines().find(|l| l.starts_with(name)).unwrap();
        line.split(' ').next_back().unwrap().parse::<f64>().unwrap()
    };
    assert_eq!(
        value("cria_pages{state=\"used\"}"),
        value("cria_cached_pages")
    );
    assert!(value("cria_generated_tokens_total") > 20.0);
}

#[test]
fn slow_readers_pause_only_themselves() {
    let server = start(None, FAST);
    let limit = 20_000;
    let more = json!({ "stream": true, "max_tokens": limit, "reasoning_effort": "none" });
    let body = request("word ...", more).to_string();
    let slow = server.open("POST", CHAT, &[], &body);
    server.wait_for("paused", |slots| {
        slots.iter().any(|s| s["status"] == "paused")
    });
    assert_eq!(server.ask(CHAT, "</think>quick", json!({})).status, 200);
    // Nothing is lost when it reads on.
    let chunks = read(slow).chunks();
    let text = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str());
    let text: String = text.collect();
    assert!(text == "word ".repeat(limit / 5), "{} bytes", text.len());
    server.wait_until_idle();
}

#[test]
fn a_failed_step_ends_all_requests_and_nothing_else() {
    let server = start(None, SLOW);
    let endless = request("</think>on and ...", json!({ "stream": true })).to_string();
    let chat = server.open("POST", CHAT, &[], &endless);
    let messages = server.open("POST", MESSAGES, &[], &endless);
    server.wait_for("busy", |slots| {
        slots[1]["generated_tokens"].as_u64() > Some(3)
    });
    let failed = server.ask(CHAT, "!fail", json!({}));
    assert_eq!(failed.status, 500);
    assert!(failed.body.contains("the script says so"));
    assert_eq!(server.get("/health").status, 503);
    // Streams have started already, so the error is an event.
    let (_, last) = read(chat).events().pop().unwrap();
    assert!(serde_json::from_str::<Value>(&last).unwrap()["error"]["message"].is_string());
    let (name, last) = read(messages).events().pop().unwrap();
    assert_eq!(name, "error");
    assert_eq!(
        serde_json::from_str::<Value>(&last).unwrap()["error"]["type"],
        "api_error"
    );
    server.wait_until_idle();
    assert_eq!(server.ask(CHAT, "</think>fine", json!({})).status, 200);
    assert_eq!(server.get("/health").json(), json!({ "status": "ok" }));
}

#[test]
fn a_dead_engine_is_reported() {
    let mut server = start(None, SLOW);
    let endless = request("</think>on and ...", json!({ "stream": true })).to_string();
    let client = server.open("POST", CHAT, &[], &endless);
    server.wait_for("busy", |slots| {
        slots[0]["generated_tokens"].as_u64() > Some(3)
    });
    assert_eq!(server.ask(CHAT, "!panic", json!({})).status, 503);
    let (_, last) = read(client).events().pop().unwrap();
    assert!(last.contains("the engine has stopped"), "{last}");
    for path in ["/health", "/slots", "/metrics"] {
        assert_eq!(server.get(path).status, 503);
    }
    assert_eq!(server.ask(MESSAGES, "x", json!({})).status, 503);
    // `cria serve` waits for this and ends as well.
    let ended = server.ended.take().unwrap();
    let ended = async { tokio::time::timeout(Duration::from_secs(5), ended).await };
    assert!(server.runtime.block_on(ended).is_ok());
}

#[test]
fn stopping_ends_running_requests() {
    let mut server = start(None, SLOW);
    let endless = request("</think>on and ...", json!({ "stream": true })).to_string();
    let client = server.open("POST", MESSAGES, &[], &endless);
    server.wait_for("busy", |slots| {
        slots[0]["generated_tokens"].as_u64() > Some(3)
    });
    server.stop.take().unwrap().send(()).unwrap();
    let (name, data) = read(client).events().pop().unwrap();
    assert_eq!(name, "error");
    assert!(data.contains("shutting down"));
    let ended = server.ended.take().unwrap();
    let ended = async { tokio::time::timeout(Duration::from_secs(5), ended).await };
    assert!(
        server.runtime.block_on(ended).is_ok(),
        "the engine is still there"
    );
}

#[test]
fn v05_families_call_tools_streaming_and_forced() {
    use model::Profile;

    let expected_arg0 = r#"{"a": 1, "note": "say \"hé\""}"#;
    let expected_arg1 = r#"{"a": 2}"#;

    let cases: &[(Profile, &str, &str, &str)] = &[
        (
            Profile::Glm54,
            "Two sums.</think>I will add.\
             <tool_call>add<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>note</arg_key><arg_value>say \"hé\"</arg_value></tool_call>\
             <tool_call>add<arg_key>a</arg_key><arg_value>2</arg_value></tool_call>",
            "Plan.</think>xxxx<arg_key>a</arg_key><arg_value>5</arg_value></tool_call>",
            "Plan.</think>xadd<arg_key>a</arg_key><arg_value>5</arg_value></tool_call>",
        ),
        (
            Profile::Hy41,
            "Two sums.</think:opensource>I will add.\
             <tool_calls:opensource>\
             <tool_call:opensource>add<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>1</arg_value:opensource><arg_key:opensource>note</arg_key:opensource><arg_value:opensource>say \"hé\"</arg_value:opensource></tool_call:opensource>\
             <tool_call:opensource>add<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>2</arg_value:opensource></tool_call:opensource>\
             </tool_calls:opensource>",
            "Plan.</think:opensource>xxxxx<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>5</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
            "Plan.</think:opensource>xxadd<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>5</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        ),
        (
            Profile::DeepSeekV41,
            "Two sums.</think>I will add.\n\n<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"add\">\n\
             <｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"note\" string=\"true\">say \"hé\"</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             <｜DSML｜ invoke name=\"add\">\n\
             <｜DSML｜ parameter name=\"a\" string=\"false\">2</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>",
            // Forced tokens for named DeepSeek: "\n\n<"(3) + DSML(1) + " calls>\n<"(9) + DSML(1) + " invoke name=\""(14) + "add"(3) + "\">\n"(3) = 34 tokens
            "Plan.</think>xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx<｜DSML｜ parameter name=\"a\" string=\"false\">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            // Forced tokens for required DeepSeek: 28 tokens
            "Plan.</think>xxxxxxxxxxxxxxxxxxxxxxxxxxxxadd\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ),
        (
            Profile::MuseGlimmer,
            " to=self<|message|>Two sums.<|eom|>\
             <|start|>assistant to=commentary<|message|>I will add.<|eom|>\
             <|start|>assistant to=add<|message|><atem:function_calls>\n\
             <atem:invoke name=\"add\">\n\
             <atem:parameter name=\"a\">1</atem:parameter>\n\
             <atem:parameter name=\"note\">say \"hé\"</atem:parameter>\n\
             </atem:invoke>\n\
             </atem:function_calls><|eom|>\
             <|start|>assistant to=add<|message|><atem:function_calls>\n\
             <atem:invoke name=\"add\">\n\
             <atem:parameter name=\"a\">2</atem:parameter>\n\
             </atem:invoke>\n\
             </atem:function_calls>",
            // Forced tokens for named Muse: " to=add"(7) + <|message|>(1) + "<atem:function_calls>\n<atem:invoke name=\"add\">\n"(47) = 55 tokens
            "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx<atem:parameter name=\"a\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            // Forced tokens for required Muse: " to=tool"(8) + <|message|>(1) + "<atem:function_calls>\n<atem:invoke name=\""(41) = 50 tokens
            "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxadd\">\n<atem:parameter name=\"a\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        ),
        (
            Profile::NemoChonk,
            "[THINK]Two sums.[/THINK]I will add.\
             [TOOL_CALLS]add[ARGS]{\"a\": 1, \"note\": \"say \\\"hé\\\"\"}\
             [TOOL_CALLS]add[ARGS]{\"a\": 2}",
            // Forced tokens for named NemoChonk: [TOOL_CALLS](1) + "add"(3) + [ARGS](1) = 5 tokens
            "xxxxx{\"a\": 5}",
            // Forced tokens for required NemoChonk: [TOOL_CALLS](1)
            "xadd[ARGS]{\"a\": 5}",
        ),
    ];

    for &(profile, script, named_script, any_script) in cases {
        let server = start_profile(profile, None, FAST);

        // 1. Non-streaming parallel calls + reasoning + content.
        let choice = server
            .ask(CHAT, script, json!({ "tools": openai_tools() }))
            .json()["choices"][0]
            .clone();
        assert_eq!(choice["finish_reason"], "tool_calls", "{profile:?}");
        let msg = &choice["message"];
        assert_eq!(msg["reasoning_content"], "Two sums.", "{profile:?}");
        assert_eq!(msg["content"], "I will add.", "{profile:?}");
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2, "{profile:?}");
        assert_eq!(
            calls[0]["function"],
            json!({ "name": "add", "arguments": expected_arg0 }),
            "{profile:?}"
        );
        assert_eq!(
            calls[1]["function"],
            json!({ "name": "add", "arguments": expected_arg1 }),
            "{profile:?}"
        );

        // 2. Streaming SSE deltas assemble the exact same reasoning, text, and tool arguments.
        let chunks = server
            .ask(
                CHAT,
                script,
                json!({ "tools": openai_tools(), "stream": true }),
            )
            .chunks();
        let reasoning: String = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        let content: String = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(reasoning, "Two sums.", "{profile:?}");
        assert_eq!(content, "I will add.", "{profile:?}");
        let mut streamed = vec![String::new(); 2];
        for call in chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0))
        {
            let index = call["index"].as_u64().unwrap() as usize;
            streamed[index] += call["function"]["arguments"].as_str().unwrap();
        }
        assert_eq!(streamed, [expected_arg0, expected_arg1], "{profile:?}");

        // 3. parallel_tool_calls: false stops after the first call.
        let one = server
            .ask(
                CHAT,
                script,
                json!({ "tools": openai_tools(), "parallel_tool_calls": false }),
            )
            .json()["choices"][0]
            .clone();
        assert_eq!(
            one["message"]["tool_calls"].as_array().unwrap().len(),
            1,
            "{profile:?}"
        );
        assert_eq!(one["finish_reason"], "tool_calls", "{profile:?}");

        // 4. Forced tool_choice (named and required).
        for (forced_script, tool_choice) in [
            (
                named_script,
                json!({ "type": "function", "function": { "name": "add" } }),
            ),
            (any_script, json!("required")),
        ] {
            let reply = server
                .ask(
                    CHAT,
                    forced_script,
                    json!({ "tools": openai_tools(), "tool_choice": tool_choice }),
                )
                .json();
            let choice = &reply["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls", "{profile:?} {reply}");
            assert_eq!(
                choice["message"]["tool_calls"][0]["function"],
                json!({ "name": "add", "arguments": "{\"a\": 5}" }),
                "{profile:?}"
            );
        }
    }
}
