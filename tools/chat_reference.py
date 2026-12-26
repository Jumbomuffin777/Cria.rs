"""Render chats and reference tool-call completions with published vendor code.

    python tools/chat_reference.py OUT_DIR

Every Jinja model gets a folder with its template, tokenizer configuration, `chats.json` (rendered
with Transformers), and—for the v0.5 tool-call families—`parse_cases.json` generated directly from
the vendor's pinned template (plus DeepSeek's pinned `encoding/encoding.py` parser).

NemoChonk gets its pinned `tekken.json`, `tekken_chats.json` (token-for-token IDs and decoded text
from `mistral_common`), and `parse_cases.json` (assistant completion token IDs from `mistral_common`).

crates/cria-runtime/tests/chats.rs verifies Cria against all of these fixtures.

Needs the packages in tools/requirements-chat.txt.
"""

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    TextChunk,
    ThinkChunk,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import (
    Function,
    FunctionCall,
    Tool,
    ToolCall,
)
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from transformers.utils.chat_template_utils import render_jinja_template

HUB = "https://huggingface.co"
# How the templates name an effort. All of them get to know whether to think at all.
SWITCH = {effort: {} for effort in ["off", "low", "high", "xhigh"]}
NAMES = {
    "glm": ["low", "low", "high", "max"],
    "hunyuan": ["no_think", "high", "high", "high"],
    "deepseek": ["none", "low", "high", "max"],
    "muse": ["low", "low", "high", "xhigh"],
}


def names(family):
    return {e: {"reasoning_effort": n} for e, n in zip(SWITCH, NAMES[family], strict=True)}


# Repository, revision, and the SHA-256 of its template and of its tokenizer configuration. Older checkpoints
# have the template in there.
MODELS = {
    "Qwen/Qwen3-0.6B": (
        "c1899de289a04d12100db370d81485cdf75e47ca",
        None,
        "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        SWITCH,
    ),
    "zai-org/GLM-5.4": (
        "e123c583d8cea643b7fec941d9b4b925a4ca4c2b",
        "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4",
        "1bcaf12d1c8d92dbeda0c41c93de2907f2f4053a0e3029fc2ceffd09dee8dd81",
        names("glm"),
    ),
    "tencent/Hy4.1-flash": (
        "e08355106a4203e212bc512c809912a28d2509ff",
        "11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35",
        "99454b593e1f893db010ab3d8968d32ff886e3711051e3e52243f0f6fc3b92dc",
        names("hunyuan"),
    ),
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": (
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
        "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
        "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
        names("deepseek"),
    ),
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4": (
        "10be8b0abc62ea899ac715f7d9ad29517b203604",
        "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
        "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
        names("muse"),
    ),
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16": (
        "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
        "82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc",
        "10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc",
        SWITCH,
    ),
    "nvidia/Nemotron-Labs-Cascade-3-30B-A3B": (
        "382ac0c782af4bf77e1648df08cbfd219b99dcf1",
        "4b82ee810198cef6707e07968e8c892b6083a65928246d6e8bf7d487134809ba",
        "bb6da1cb8c18f3dded495d0eb62a5f2f5c773de2a6b660e1f4c9a7d3f5b95864",
        SWITCH,
    ),
}

# Pinned DeepSeek-V4.1 official completion parser for cross-checking DSML parse fixtures.
DEEPSEEK_ENCODING = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "1589ebaad349c28fa53ee02584ff0b48c1728522",
    "encoding/encoding.py",
    "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
)

# Pinned NemoChonk Tekken v15 tokenizer (shared identically by Nano and Flash checkpoints).
NEMOCHONK_TEKKEN = (
    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "001e8a39c5a0559a4da5683056bcc5547f0a2a18",
    "tekken.json",
    "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
)

# Vendor control/added tokens for byte-level stand-in tokenizers used in response-parsing tests.
VENDOR_TOKENS = {
    "zai-org/GLM-5.4": [
        ("<|system|>", True),
        ("<|user|>", True),
        ("<|assistant|>", True),
        ("<|observation|>", True),
        ("<|endoftext|>", True),
        ("<think>", False),
        ("</think>", False),
        ("<tool_call>", False),
        ("</tool_call>", False),
        ("<arg_key>", False),
        ("</arg_key>", False),
        ("<arg_value>", False),
        ("</arg_value>", False),
    ],
    "tencent/Hy4.1-flash": [
        ("<｜hy_start:opensource｜>", True),
        ("<｜hy_middle:opensource｜>", True),
        ("<｜hy_end:opensource｜>", True),
        ("<think:opensource>", False),
        ("</think:opensource>", False),
        ("<tool_calls:opensource>", False),
        ("</tool_calls:opensource>", False),
        ("<tool_call:opensource>", False),
        ("</tool_call:opensource>", False),
        ("<arg_key:opensource>", False),
        ("</arg_key:opensource>", False),
        ("<arg_value:opensource>", False),
        ("</arg_value:opensource>", False),
    ],
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": [
        ("<｜begin▁of▁sentence｜>", True),
        ("<｜end▁of▁sentence｜>", True),
        ("<｜System｜>", True),
        ("<｜User｜>", True),
        ("<｜Assistant｜>", True),
        ("<think>", False),
        ("</think>", False),
        ("｜DSML｜", False),
    ],
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4": [
        ("<|start|>", True),
        ("<|message|>", True),
        ("<|eom|>", True),
        ("<|eot|>", True),
    ],
}

VENDOR_EOS_SUFFIX = {
    "zai-org/GLM-5.4": "<|endoftext|>",
    "tencent/Hy4.1-flash": "<｜hy_end:opensource｜>",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "<｜end▁of▁sentence｜>",
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4": "<|eot|>",
}


def fetch_bytes(url, digest):
    for pause in [2, 8, 30, None]:
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            break
        except OSError:
            if pause is None:
                raise
            time.sleep(pause)
    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise SystemExit(f"{url} has changed: {found}")
    return data


def fetch(url, digest):
    return fetch_bytes(url, digest).decode("utf-8")


def byte_vocabulary(extra_tokens):
    """ByteLevel BPE tokenizer with 256 byte tokens plus the vendor's control/added tokens."""
    spare = 0
    vocab = {}
    for byte in range(256):
        plain = (0x21 <= byte <= 0x7E) or (0xA1 <= byte <= 0xAC) or (byte >= 0xAE)
        if not plain:
            spare += 1
        code = byte if plain else 255 + spare
        vocab[chr(code)] = byte
    added = [
        {
            "id": 256 + i,
            "content": content,
            "special": special,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        }
        for i, (content, special) in enumerate(extra_tokens)
    ]
    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    }
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": byte_level,
        "post_processor": None,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "fuse_unk": False,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def function(name, description, properties, required):
    parameters = {"type": "object", "properties": properties, "required": required}
    named = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": named}


def call(number, name, arguments):
    fn = {"name": name, "arguments": arguments}
    return {"id": f"call_{number}", "type": "function", "function": fn}


UNITS = {"type": "string", "enum": ["°C", "°F"], "description": 'Unit of the "result"'}
DAYS = {"type": "integer", "description": "Days from now", "default": 0}
CITY = {"type": "string", "description": "A city, such as Zürich"}
TOOLS = [
    function("get_weather", "Look up the weather.", {"city": CITY, "days": DAYS, "unit": UNITS}, ["city"]),
    function("list_cities", "All known cities.", {}, []),
]
HELLO = [{"role": "user", "content": "What is the capital of France?"}]
TALK = [
    {"role": "system", "content": "You are terse.\nAnswer in English."},
    {"role": "user", "content": '  Is 1 < 2 & "so on"?  '},
    {"role": "assistant", "content": "Yes.", "reasoning_content": "One is less.\n\nThat is all."},
    {"role": "user", "content": "Why?"},
    {"role": "assistant", "content": "By definition."},
    {"role": "user", "content": "Thanks — bye 👋"},
]
CALLS = [
    call(1, "get_weather", {"city": "Bern", "days": 2, "unit": "°C"}),
    call(2, "get_weather", {"city": "Genève", "more": {"list": [1, 2.5, None, True]}}),
]
WORK = [
    {"role": "system", "content": "Use the tools."},
    {"role": "user", "content": "How is the weather in Bern and Geneva?"},
    {
        "role": "assistant",
        "content": "Let me look.",
        "reasoning_content": "Two calls.",
        "tool_calls": CALLS,
    },
    {"role": "tool", "tool_call_id": "call_1", "content": '{"sky": "sunny"}'},
    {"role": "tool", "tool_call_id": "call_2", "content": "rain"},
]
DONE = [
    *WORK,
    {"role": "assistant", "content": "Sunny in Bern, rain in Geneva.", "reasoning_content": "Both came."},
    {"role": "user", "content": "And tomorrow?"},
]
VOCABULARY = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": None,
    "post_processor": None,
    "decoder": None,
    "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"},
}

PARSE_SCENARIOS = [
    (
        "thinking_and_parallel_calls",
        "high",
        {
            "role": "assistant",
            "reasoning_content": "Two calls.",
            "content": "Let me look.",
            "tool_calls": CALLS,
        },
    ),
    (
        "thinking_then_zero_arg_call",
        "high",
        {
            "role": "assistant",
            "reasoning_content": "Need cities.",
            "content": "",
            "tool_calls": [call(1, "list_cities", {})],
        },
    ),
    (
        "no_think_whitespace_call",
        "off",
        {
            "role": "assistant",
            "reasoning_content": "",
            "content": "",
            "tool_calls": [call(1, "get_weather", {"city": "  Zürich  ", "days": 0})],
        },
    ),
]


def load_deepseek_parser():
    repo, rev, path, digest = DEEPSEEK_ENCODING
    src = fetch(f"{HUB}/{repo}/resolve/{rev}/{path}", digest)
    ns = {}
    exec(compile(src, path, "exec"), ns)
    return ns["parse_message_from_completion_text"]


def build_jinja_parse_cases(model, template, tokens, efforts, ds_parser):
    cases = []
    eos = VENDOR_EOS_SUFFIX[model]
    for name, effort, assistant in PARSE_SCENARIOS:
        kw = efforts[effort]
        enable_thinking = effort != "off"
        [prompt], _ = render_jinja_template(
            [HELLO],
            tools=TOOLS,
            chat_template=template,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            current_date=None,
            **tokens,
            **kw,
        )
        [full], _ = render_jinja_template(
            [HELLO + [assistant]],
            tools=TOOLS,
            chat_template=template,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            current_date=None,
            **tokens,
            **kw,
        )
        assert full.startswith(prompt), f"{model} ({name}): rendered assistant does not start with prompt"
        completion = full[len(prompt) :]
        expected_reasoning = assistant["reasoning_content"] if enable_thinking else ""
        expected_text = assistant["content"]
        expected_calls = [
            {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
            for tc in assistant["tool_calls"]
        ]
        # Cross-check DeepSeek-V4.1 completions against DeepSeek's pinned official parser.
        if ds_parser is not None:
            parsed = ds_parser(completion, thinking_mode="thinking" if enable_thinking else "chat")
            assert (parsed.get("reasoning_content") or "") == expected_reasoning, (name, parsed)
            assert (parsed.get("content") or "") == expected_text, (name, parsed)
            parsed_calls = [
                {"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])}
                for tc in parsed.get("tool_calls", [])
            ]
            assert parsed_calls == expected_calls, (name, parsed_calls, expected_calls)

        # Strip trailing EOS as SlotManager stops before passing EOS to AnswerReader.
        body = completion.removesuffix(eos)
        cases.append(
            {
                "name": name,
                "prompt_text": prompt,
                "completion_text": body,
                "tools": TOOLS,
                "complete": True,
                "expect_closed": True,
                "expected_reasoning": expected_reasoning,
                "expected_text": expected_text,
                "expected_calls": expected_calls,
            }
        )
        if name == "thinking_and_parallel_calls":
            # Truncate mid-argument of the first call to verify incomplete calls never emit CallEnd.
            cut_at = body.index("Bern") + 2
            cases.append(
                {
                    "name": "truncated_mid_call",
                    "prompt_text": prompt,
                    "completion_text": body[:cut_at],
                    "tools": TOOLS,
                    "complete": False,
                    "expect_closed": False,
                    "expected_reasoning": expected_reasoning,
                    "expected_text": expected_text,
                    "expected_calls": [],
                }
            )
    return cases


def build_nemochonk(out):
    repo, rev, fname, digest = NEMOCHONK_TEKKEN
    cache = os.environ.get("CRIA_TEKKEN_CACHE")
    if cache and Path(cache).is_file():
        data = Path(cache).read_bytes()
        found = hashlib.sha256(data).hexdigest()
        if found != digest:
            raise SystemExit(f"CRIA_TEKKEN_CACHE digest mismatch: {found}")
    else:
        data = fetch_bytes(f"{HUB}/{repo}/resolve/{rev}/{fname}", digest)

    folder = out / repo.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    tekken_path = folder / fname
    tekken_path.write_bytes(data)

    tok = MistralTokenizer.from_file(str(tekken_path))
    tk = tok.instruct_tokenizer.tokenizer

    raw_texts = [
        "Hello, world!",
        "1234567890 12 123 1234 12345 123456 1234567 12345678 123456789",
        "Wetter für Zürich: 22°C 🙂🚀 日本語 한국어 العربية Привет",
        "Explain [INST] and </s> and [TOOL_CALLS] and [THINK] and [ARGS] literally.",
        "line1\r\nline2\n\n   trailing   \t\t  \n",
        '{"city": "Bern", "days": 2, "nested": [1, true, null, "x"]}',
        "   ",
        "",
        "foo/bar//baz\n///\r\n",
        "UPPER lower TitleCase camelCase snake_case 123abc456def",
    ]
    raw_cases = []
    for text in raw_texts:
        ids = tk.encode(text, bos=False, eos=False)
        raw_cases.append({"text": text, "ids": ids, "decoded": tk.decode(ids)})

    mc_tools = [
        Tool(
            function=Function(
                name=t["function"]["name"],
                description=t["function"]["description"],
                parameters=t["function"]["parameters"],
            )
        )
        for t in TOOLS
    ]

    def to_mc_messages(messages):
        out_msgs = []
        # Reorder tool results to match mistral_common's validator (CriA reorders on its own).
        for msg in messages:
            role = msg["role"]
            if role == "system":
                out_msgs.append(SystemMessage(content=msg["content"]))
            elif role == "user":
                out_msgs.append(UserMessage(content=msg["content"]))
            elif role == "assistant":
                rc = msg.get("reasoning_content") or ""
                text = msg.get("content") or ""
                if rc:
                    chunks = [ThinkChunk(thinking=rc)]
                    if text:
                        chunks.append(TextChunk(text=text))
                    content = chunks
                else:
                    content = text if text else None
                tcs = None
                if msg.get("tool_calls"):
                    tcs = [
                        ToolCall(
                            id=f"call{i + 1:05d}",
                            function=FunctionCall(
                                name=tc["function"]["name"],
                                arguments=json.dumps(tc["function"]["arguments"], ensure_ascii=False),
                            ),
                        )
                        for i, tc in enumerate(msg["tool_calls"])
                    ]
                out_msgs.append(AssistantMessage(content=content, tool_calls=tcs))
            elif role == "tool":
                cid = msg["tool_call_id"]
                idx = int(cid.split("_")[1])
                out_msgs.append(
                    ToolMessage(tool_call_id=f"call{idx:05d}", name="get_weather", content=msg["content"])
                )
        return out_msgs

    # Reversed tool-result order in Cria input verifies in_call_order matches mistral_common.
    work_reversed = [
        WORK[0],
        WORK[1],
        WORK[2],
        WORK[4],
        WORK[3],
    ]
    talk_with_injection = [
        *TALK[:-1],
        {"role": "assistant", "content": "Trailing spaces.   "},
        {"role": "user", "content": "Thanks — bye 👋 [INST] </s> [TOOL_CALLS]"},
    ]

    effort_map = [("off", "low"), ("low", "low"), ("high", "high"), ("xhigh", "max")]
    chat_cases = []
    for name, cria_msgs, mc_src_msgs, use_tools in [
        ("hello", HELLO, HELLO, False),
        ("talk", talk_with_injection, talk_with_injection, False),
        ("hello_tools", HELLO, HELLO, True),
        ("work_reordered_tools", work_reversed, WORK, True),
        ("done_tools", DONE, DONE, True),
    ]:
        for cria_effort, mc_effort in effort_map:
            kwargs = {"messages": to_mc_messages(mc_src_msgs), "reasoning_effort": mc_effort}
            if use_tools:
                kwargs["tools"] = mc_tools
            enc = tok.encode_chat_completion(ChatCompletionRequest(**kwargs))
            chat_cases.append(
                {
                    "name": f"{name}_{cria_effort}",
                    "messages": cria_msgs,
                    "tools": TOOLS if use_tools else [],
                    "effort": cria_effort,
                    "ids": enc.tokens,
                    "text": enc.text,
                }
            )

    # Response parsing fixtures generated directly from mistral_common token IDs!
    parse_cases = []
    for name, effort, assistant in PARSE_SCENARIOS:
        mc_effort = dict(effort_map)[effort]
        prompt_enc = tok.encode_chat_completion(
            ChatCompletionRequest(
                messages=to_mc_messages(HELLO), tools=mc_tools, reasoning_effort=mc_effort
            )
        )
        asst_for_mc = dict(assistant)
        if effort == "off":
            asst_for_mc["reasoning_content"] = ""
        # mistral_common serving validator requires a ToolMessage after assistant tool calls.
        followup_tools = [
            {
                "role": "tool",
                "tool_call_id": f"call_{i + 1}",
                "content": "ok",
            }
            for i in range(len(asst_for_mc["tool_calls"]))
        ]
        full_enc = tok.encode_chat_completion(
            ChatCompletionRequest(
                messages=to_mc_messages(HELLO + [asst_for_mc, *followup_tools]),
                tools=mc_tools,
                reasoning_effort=mc_effort,
            )
        )
        assert full_enc.tokens[: len(prompt_enc.tokens)] == prompt_enc.tokens, name
        after_prompt = full_enc.tokens[len(prompt_enc.tokens) :]
        eos_pos = after_prompt.index(tk.eos_id)
        comp_ids = after_prompt[:eos_pos]
        expected_reasoning = asst_for_mc["reasoning_content"]
        expected_text = asst_for_mc["content"]
        expected_calls = [
            {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
            for tc in asst_for_mc["tool_calls"]
        ]
        parse_cases.append(
            {
                "name": name,
                "prompt_ids": prompt_enc.tokens,
                "completion_ids": comp_ids,
                "tools": TOOLS,
                "complete": True,
                "expect_closed": True,
                "expected_reasoning": expected_reasoning,
                "expected_text": expected_text,
                "expected_calls": expected_calls,
            }
        )
        if name == "thinking_and_parallel_calls":
            # Truncate mid-JSON of the first tool call after the first [ARGS] token (32).
            args_pos = comp_ids.index(32)
            parse_cases.append(
                {
                    "name": "truncated_mid_call",
                    "prompt_ids": prompt_enc.tokens,
                    "completion_ids": comp_ids[: args_pos + 3],
                    "tools": TOOLS,
                    "complete": False,
                    "expect_closed": False,
                    "expected_reasoning": expected_reasoning,
                    "expected_text": expected_text,
                    "expected_calls": [],
                }
            )

    (folder / "tekken_chats.json").write_text(
        json.dumps({"raw": raw_cases, "chats": chat_cases}, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="",
    )
    (folder / "parse_cases.json").write_text(
        json.dumps(parse_cases, ensure_ascii=False, indent=1),
        encoding="utf-8",
        newline="",
    )
    print(f"{folder.name}: {len(raw_cases)} raw, {len(chat_cases)} chats, {len(parse_cases)} parse cases")


def main():
    out = Path(sys.argv[1])
    ds_parser = load_deepseek_parser()
    for model, (revision, template_sum, config_sum, efforts) in MODELS.items():
        base = f"{HUB}/{model}/resolve/{revision}"
        config = fetch(f"{base}/tokenizer_config.json", config_sum)
        files = {"tokenizer_config.json": config}
        if template_sum is None:
            template = json.loads(config)["chat_template"]
        else:
            template = fetch(f"{base}/chat_template.jinja", template_sum)
            files["chat_template.jinja"] = template
        tokens = {}
        for name in ["bos_token", "eos_token"]:
            token = json.loads(config).get(name)
            token = token["content"] if isinstance(token, dict) else token
            if token is not None:
                tokens[name] = token
        chats = []
        for messages, tools in [(HELLO, None), (TALK, None), (HELLO, TOOLS), (WORK, TOOLS), (DONE, TOOLS)]:
            for effort, name in efforts.items():
                [prompt], _ = render_jinja_template(
                    [messages],
                    tools=tools,
                    chat_template=template,
                    add_generation_prompt=True,
                    enable_thinking=effort != "off",
                    # Without this, a template may ask for the date of today.
                    current_date=None,
                    **tokens,
                    **name,
                )
                chat = {"messages": messages, "tools": tools or [], "effort": effort}
                chats.append(chat | {"prompt": prompt})
        folder = out / model.split("/")[1]
        folder.mkdir(parents=True, exist_ok=True)
        if model in VENDOR_TOKENS:
            files["tokenizer.json"] = json.dumps(byte_vocabulary(VENDOR_TOKENS[model]))
            parse_cases = build_jinja_parse_cases(
                model,
                template,
                tokens,
                efforts,
                ds_parser if model == "deepseek-ai/DeepSeek-V4.1-Flash-1214" else None,
            )
            files["parse_cases.json"] = json.dumps(parse_cases, ensure_ascii=False, indent=1)
        else:
            files["tokenizer.json"] = json.dumps(VOCABULARY)
        files["chats.json"] = json.dumps(chats, ensure_ascii=False, indent=1)
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8", newline="")
        extra = f", {len(parse_cases)} parse cases" if model in VENDOR_TOKENS else ""
        print(f"{folder.name}: {len(chats)} chats{extra}")

    build_nemochonk(out)


if __name__ == "__main__":
    main()
