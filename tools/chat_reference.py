"""Render chats with the published templates as Transformers does.

    python tools/chat_reference.py OUT_DIR

Every model gets a folder with its template, its tokenizer configuration and `chats.json`: messages, tools
and an effort, and the prompt that Transformers makes of them. crates/cria-runtime/tests/chats.rs compares
these prompts with those of cria.rs. The vocabulary is a stand-in, because only text is compared.

Needs the packages in tools/requirements-reference.txt.
"""

import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import render_jinja_template

import vllm_on_cpu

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


def function(name, description, properties, required):
    parameters = {"type": "object", "properties": properties, "required": required}
    named = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": named}


def call(number, name, arguments):
    function = {"name": name, "arguments": arguments}
    return {"id": f"call_{number}", "type": "function", "function": function}


UNITS = {"type": "string", "enum": ["°C", "°F"], "description": "Unit of the \"result\""}
DAYS = {"type": "integer", "description": "Days from now", "default": 0}
CITY = {"type": "string", "description": "A city, such as Zürich"}
TOOLS = [
    function("get_weather", "Look up the weather.", {"city": CITY, "days": DAYS, "unit": UNITS}, ["city"]),
    function("list_cities", "All known cities.", {}, []),
]
HELLO = [{"role": "user", "content": "What is the capital of France?"}]
TALK = [
    {"role": "system", "content": "You are terse.\nAnswer in English."},
    {"role": "user", "content": "  Is 1 < 2 & \"so on\"?  "},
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
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"sky\": \"sunny\"}"},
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


def main():
    out = Path(sys.argv[1])
    for model, (revision, template_sum, config_sum, efforts) in MODELS.items():
        base = f"{HUB}/{model}/resolve/{revision}"
        config = vllm_on_cpu.fetch(f"{base}/tokenizer_config.json", config_sum)
        files = {"tokenizer_config.json": config}
        if template_sum is None:
            template = json.loads(config)["chat_template"]
        else:
            template = vllm_on_cpu.fetch(f"{base}/chat_template.jinja", template_sum)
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
        files["tokenizer.json"] = json.dumps(VOCABULARY)
        files["chats.json"] = json.dumps(chats, ensure_ascii=False, indent=1)
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8", newline="")
        print(f"{folder.name}: {len(chats)} chats")


if __name__ == "__main__":
    main()
