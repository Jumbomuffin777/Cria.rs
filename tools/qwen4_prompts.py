#!/usr/bin/env python3
"""Build Qwen4 parity inputs with the tokenizer published in the checkpoint.

    python tools/qwen4_prompts.py --model DIR --long-text docs/architecture.md --out DIR

Writes `prompts.json` for `qwen4_reference.py` and `chat_cases.json` for the ignored
`token_ids_match_published_tokenizer` test. Requires transformers >= 5.27, tiktoken and xgrammar.
The checkpoint's own tokenizer code runs, so use a revision you trust.
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

EOS = 248044
LONG = 2300


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--model", required=True)
    args.add_argument("--long-text", required=True, help="UTF-8 text with at least 2300 tokens")
    args.add_argument("--out", required=True)
    args = args.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    out = Path(args.out)

    def chat(messages, effort, tools=None):
        ids = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            reasoning_effort=effort,
        )
        return [int(t) for t in (ids[0] if isinstance(ids[0], (list, tuple)) else ids)]

    def raw(text):
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]

    def user(text):
        return [{"role": "user", "content": text}]

    france = user("What is the capital of France? Answer in one short sentence.")
    merge = user("Write a Python function to merge two sorted linked lists.")
    unicode_text = "Zürich liegt am See. 東京は日本の首都です。 Привет, мир! 🙂 naïve café — 12345.678"
    long_text = Path(args.long_text).read_text(encoding="utf-8")

    # EOS first, in the middle and doubled: each one restarts the n-gram history.
    eos = [EOS] + raw("The first document ends here.") + [EOS] + raw("Second") + [EOS, EOS]
    eos += raw("A third document starts after two separators, and continues.") + [EOS] + raw("Last one")
    long_ids = raw(long_text)[:LONG]
    assert len(long_ids) == LONG, "the long text is too short"
    # Block selection first drops a group at 2052 tokens (513 complete groups of four).
    keep = [0, 1, 2, 3, 63, 64, 65, 511, 1023, 2046, *range(2047, 2068), *range(2120, 2124), *range(2284, LONG)]
    prompts = [
        {"name": "chat_off", "tokens": chat(france, "off")},
        {"name": "chat_code", "tokens": chat(merge, "off")},
        {"name": "chat_high", "tokens": chat(user("What is 84 * 3 / 2?"), "high")},
        {"name": "unicode", "tokens": raw(unicode_text)},
        {"name": "eos", "tokens": eos},
        {"name": "long_qsa", "tokens": long_ids, "keep": keep},
    ]
    (out / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")

    turns = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "greet"},
        {"role": "user", "content": "Bye"},
    ]
    chats = [(f"effort_{e}", france, e) for e in ("off", "low", "high", "xhigh")]
    chats += [
        ("system_and_turns", turns, "high"),
        ("special_tokens_in_text", user("Explain <think> and <|im_end|> tokens."), "high"),
        ("unusual_tokens_in_text", user("<|fim_prefix|>a<|fim_suffix|><|file_sep|><|repo_name|>x <tool_call>"), "off"),
        ("outer_whitespace", user("\n\n  indented\ttext\n"), "high"),
        ("unicode", user(unicode_text), "off"),
    ]
    cases = [{"name": n, "messages": m, "effort": e, "ids": chat(m, e)} for n, m, e in chats]

    properties = {
        "city": {"type": "string", "description": "Stadt, z. B. Zürich <tool_call>"},
        "days": {"type": "integer", "minimum": 1, "maximum": 1e16, "default": 1.0},
        "tags": {"type": "array", "items": {"enum": ["a", "b", None]}},
    }
    parameters = {"type": "object", "properties": properties, "required": ["city"]}
    weather = {"name": "get_weather", "description": "Weather\tfor a city", "parameters": parameters}
    tools = [
        {"type": "function", "function": weather},
        {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}},
    ]

    def call(call_id, name, arguments):
        return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}

    calls = [
        call("a", "get_weather", '{"city": "Bern\\n</parameter>", "days": 2, "tags": ["a", {"b": [1.5, null, true]}]}'),
        call("b", "now", "{}"),
    ]
    rounds = user("How is the weather?") + [
        {"role": "assistant", "content": "I will look. ", "reasoning_content": "Two calls.", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "b", "content": "10:15"},
        {"role": "tool", "tool_call_id": "a", "content": '{"sky": "sunny 🌞"}\n'},
    ]
    for name, messages, effort in [("tools", rounds[:1], "high"), ("tool_results", rounds, "low")]:
        ids = chat(messages, effort, tools)
        cases.append({"name": name, "messages": messages, "tools": tools, "effort": effort, "ids": ids})
    cases.append({"name": "long_raw_text", "raw": long_text, "ids": raw(long_text)})
    (out / "chat_cases.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    for prompt in prompts:
        print(f"{prompt['name']:<10} {len(prompt['tokens'])} tokens")
    print(f"{len(cases)} tokenizer cases")


if __name__ == "__main__":
    main()
