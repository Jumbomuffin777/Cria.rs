//! Prompts, Tekken tokenization, and tool-call response parsing against published vendor references.

use cria_recipes::ModelRecipe;
use cria_runtime::{AnswerReader, ChatMessage, CriaTokenizer, Piece, ReasoningEffort};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Chat {
    messages: Vec<ChatMessage>,
    tools: Vec<Value>,
    effort: String,
    prompt: String,
}

#[derive(Deserialize)]
struct TekkenSuite {
    raw: Vec<TekkenRaw>,
    chats: Vec<TekkenChat>,
}

#[derive(Deserialize)]
struct TekkenRaw {
    text: String,
    ids: Vec<u32>,
    decoded: String,
}

#[derive(Deserialize)]
struct TekkenChat {
    name: String,
    messages: Vec<ChatMessage>,
    tools: Vec<Value>,
    effort: String,
    ids: Vec<u32>,
    text: String,
}

#[derive(Deserialize)]
struct ParseCase {
    name: String,
    prompt_text: Option<String>,
    completion_text: Option<String>,
    prompt_ids: Option<Vec<u32>>,
    completion_ids: Option<Vec<u32>>,
    tools: Vec<Value>,
    complete: bool,
    expect_closed: bool,
    expected_reasoning: String,
    expected_text: String,
    expected_calls: Vec<ExpectedCall>,
}

#[derive(Deserialize)]
struct ExpectedCall {
    name: String,
    arguments: Value,
}

/// What comes in both texts around the place where they start to differ.
fn difference(own: &str, expected: &str) -> String {
    let pairs = own.chars().zip(expected.chars());
    let same = pairs.take_while(|(a, b)| a == b).count();
    let part = |text: &str| -> String {
        let from = same.saturating_sub(60);
        text.chars().skip(from).take(160).collect()
    };
    format!(
        "at {same}\n   own      {:?}\n   expected {:?}",
        part(own),
        part(expected)
    )
}

fn non_qwen4_recipe() -> ModelRecipe {
    let mut recipe =
        ModelRecipe::from_toml_str(include_str!("../../../recipes/models/qwen4-35b-a3b.toml"))
            .unwrap();
    recipe.qwen4 = None;
    recipe
}

fn run_reader(
    tokenizer: &CriaTokenizer,
    tools: &[Value],
    prompt: &[u32],
    completion: &[u32],
    complete: bool,
    streaming: bool,
) -> (String, String, Vec<(String, String)>, usize) {
    let mut reader = AnswerReader::new(tokenizer, tools, prompt);
    let mut pieces = Vec::new();
    if streaming {
        for &tok in completion {
            let mut step = Vec::new();
            reader.push(tok, &mut step).unwrap();
            pieces.extend(step);
        }
    } else {
        for &tok in completion {
            reader.push(tok, &mut pieces).unwrap();
        }
    }
    reader.finish(complete, &mut pieces).unwrap();

    let mut reasoning = String::new();
    let mut text = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut closed = 0usize;
    for piece in pieces {
        match piece {
            Piece::Reasoning(s) => reasoning.push_str(&s),
            Piece::Text(s) => text.push_str(&s),
            Piece::Call(name) => calls.push((name, String::new())),
            Piece::Arguments(arg) => calls
                .last_mut()
                .expect("arguments without call")
                .1
                .push_str(&arg),
            Piece::CallEnd => closed += 1,
        }
    }
    (reasoning, text, calls, closed)
}

#[test]
#[ignore = "needs the folder that tools/chat_reference.py writes, in CRIA_CHATS"]
fn prompts_match_transformers() {
    let root = std::env::var("CRIA_CHATS").unwrap();
    let recipe = non_qwen4_recipe();
    let mut wrong = 0;
    let mut jinja_models = 0;
    let mut tekken_models = 0;
    let mut parsed_families = 0;

    for folder in std::fs::read_dir(&root).unwrap() {
        let folder = folder.unwrap().path();
        if !folder.is_dir() {
            continue;
        }
        let model = folder.file_name().unwrap().to_string_lossy().into_owned();
        let tokenizer = CriaTokenizer::from_dir(&folder).unwrap();

        let chats_path = folder.join("chats.json");
        if chats_path.exists() {
            let chats: Vec<Chat> = serde_json::from_slice(&std::fs::read(&chats_path).unwrap()).unwrap();
            let mut same = 0;
            for (i, chat) in chats.iter().enumerate() {
                let effort: ReasoningEffort = chat.effort.parse().unwrap();
                let prompt =
                    tokenizer.apply_chat_template(&chat.messages, &chat.tools, true, effort);
                match prompt {
                    Ok(prompt) if prompt == chat.prompt => same += 1,
                    Ok(prompt) => println!(
                        "{model}, chat {i}, {effort}: {}",
                        difference(&prompt, &chat.prompt)
                    ),
                    Err(e) => println!("{model}, chat {i}, {effort}: {e}"),
                }
            }
            println!("{model}: {same} of {} prompts agree", chats.len());
            wrong += chats.len() - same;
            jinja_models += 1;
        }

        let tekken_path = folder.join("tekken_chats.json");
        if tekken_path.exists() {
            let suite: TekkenSuite =
                serde_json::from_slice(&std::fs::read(&tekken_path).unwrap()).unwrap();
            for raw in &suite.raw {
                let ids = tokenizer.encode_text(&raw.text).unwrap();
                assert_eq!(ids, raw.ids, "{model} raw encode mismatch for {:?}", raw.text);
                assert_eq!(
                    tokenizer.decode(&ids, true).unwrap(),
                    raw.decoded,
                    "{model} raw decode mismatch for {:?}",
                    raw.text
                );
            }
            for chat in &suite.chats {
                let effort: ReasoningEffort = chat.effort.parse().unwrap();
                let ids = tokenizer
                    .encode_chat(&recipe, &chat.messages, &chat.tools, effort)
                    .unwrap();
                assert_eq!(
                    tokenizer.decode(&ids, false).unwrap(),
                    chat.text,
                    "{model} tekken chat text mismatch for {}",
                    chat.name
                );
                assert_eq!(
                    ids, chat.ids,
                    "{model} tekken chat token IDs mismatch for {}",
                    chat.name
                );
            }
            println!(
                "{model}: {} raw texts and {} chats match mistral_common token-for-token",
                suite.raw.len(),
                suite.chats.len()
            );
            tekken_models += 1;
        }

        let parse_path = folder.join("parse_cases.json");
        if parse_path.exists() {
            let cases: Vec<ParseCase> =
                serde_json::from_slice(&std::fs::read(&parse_path).unwrap()).unwrap();
            // Verify refusal guards are removed and call_start works for every supported family.
            let sample_msgs = vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }];
            tokenizer
                .encode_chat(&recipe, &sample_msgs, &cases[0].tools, ReasoningEffort::High)
                .unwrap_or_else(|e| panic!("{model}: encode_chat with tools failed: {e}"));
            tokenizer
                .call_start(&recipe, None)
                .unwrap_or_else(|e| panic!("{model}: call_start(None) failed: {e}"));
            tokenizer
                .call_start(&recipe, Some("get_weather"))
                .unwrap_or_else(|e| panic!("{model}: call_start(get_weather) failed: {e}"));

            for case in &cases {
                let prompt = match (&case.prompt_ids, &case.prompt_text) {
                    (Some(ids), _) => ids.clone(),
                    (None, Some(text)) => tokenizer.encode(text).unwrap(),
                    (None, None) => panic!("{model}/{}: missing prompt", case.name),
                };
                let completion = match (&case.completion_ids, &case.completion_text) {
                    (Some(ids), _) => ids.clone(),
                    (None, Some(text)) => tokenizer.encode(text).unwrap(),
                    (None, None) => panic!("{model}/{}: missing completion", case.name),
                };

                let streamed = run_reader(
                    &tokenizer,
                    &case.tools,
                    &prompt,
                    &completion,
                    case.complete,
                    true,
                );
                let batched = run_reader(
                    &tokenizer,
                    &case.tools,
                    &prompt,
                    &completion,
                    case.complete,
                    false,
                );
                assert_eq!(streamed, batched, "{model}/{}: stream vs batch diverged", case.name);

                let (reasoning, text, calls, closed) = streamed;
                assert_eq!(
                    reasoning, case.expected_reasoning,
                    "{model}/{}: reasoning mismatch",
                    case.name
                );
                assert_eq!(
                    text, case.expected_text,
                    "{model}/{}: text mismatch",
                    case.name
                );
                if case.expect_closed {
                    assert_eq!(
                        closed,
                        case.expected_calls.len(),
                        "{model}/{}: closed call count mismatch",
                        case.name
                    );
                    assert_eq!(
                        calls.len(),
                        case.expected_calls.len(),
                        "{model}/{}: call count mismatch",
                        case.name
                    );
                    for ((name, raw_args), expected) in
                        calls.iter().zip(case.expected_calls.iter())
                    {
                        assert_eq!(name, &expected.name, "{model}/{}: call name", case.name);
                        let parsed: Value = serde_json::from_str(raw_args).unwrap_or_else(|e| {
                            panic!("{model}/{}: invalid call JSON {raw_args:?}: {e}", case.name)
                        });
                        assert_eq!(
                            parsed, expected.arguments,
                            "{model}/{}: call args mismatch",
                            case.name
                        );
                    }
                } else {
                    assert_eq!(
                        closed, 0,
                        "{model}/{}: truncated call must not emit CallEnd",
                        case.name
                    );
                }
            }
            println!(
                "{model}: {} vendor parse cases pass (streaming + batched)",
                cases.len()
            );
            parsed_families += 1;
        }
    }

    assert_eq!(jinja_models, 7, "expected all 7 published Jinja models");
    assert_eq!(tekken_models, 1, "expected NemoChonk Tekken suite");
    assert_eq!(
        parsed_families, 5,
        "expected all 5 v0.5 tool-call families to pass vendor parse checks"
    );
    assert_eq!(wrong, 0);
}
