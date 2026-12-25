//! Prompts from published chat templates, against those that Transformers makes.

use cria_runtime::{ChatMessage, CriaTokenizer, ReasoningEffort};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Chat {
    messages: Vec<ChatMessage>,
    tools: Vec<Value>,
    effort: String,
    prompt: String,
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

#[test]
#[ignore = "needs the folder that tools/chat_reference.py writes, in CRIA_CHATS"]
fn prompts_match_transformers() {
    let root = std::env::var("CRIA_CHATS").unwrap();
    let mut wrong = 0;
    let mut models = 0;
    for folder in std::fs::read_dir(root).unwrap() {
        let folder = folder.unwrap().path();
        let model = folder.file_name().unwrap().to_string_lossy().into_owned();
        let tokenizer = CriaTokenizer::from_dir(&folder).unwrap();
        let chats = std::fs::read(folder.join("chats.json")).unwrap();
        let chats: Vec<Chat> = serde_json::from_slice(&chats).unwrap();
        let mut same = 0;
        for (i, chat) in chats.iter().enumerate() {
            let effort: ReasoningEffort = chat.effort.parse().unwrap();
            let prompt = tokenizer.apply_chat_template(&chat.messages, &chat.tools, true, effort);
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
        models += 1;
    }
    assert!(models > 0);
    assert_eq!(wrong, 0);
}
