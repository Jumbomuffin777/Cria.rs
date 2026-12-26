# Chat Templates, Tool Calling, and Tekken Tokenization

This document covers the v0.5 chat encoding, streaming tool-call parsing, and native Mistral `tekken.json` tokenizer support in `cria-runtime` and `cria-server`.

## Supported Tool-Call Families

`CriaTokenizer` classifies each checkpoint's tool-call format automatically from its `chat_template.jinja`, `tokenizer_config.json`, or `tekken.json`, and `AnswerReader` streams reasoning, text, and tool-call JSON deltas incrementally over both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs.

| Family | Reasoning markers | Tool-call wire format | Parallel calls | `tool_choice` forcing |
| --- | --- | --- | --- | --- |
| **Qwen4** / **Nemotron Dory2.0** / **Cascade 3** | `<think>...</think>` | `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>` | Multiple `<tool_call>` blocks | After `</think>` |
| **Qwen3** | `<think>...</think>` | `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` | Multiple `<tool_call>` blocks | After `</think>` |
| **GLM-5.4** | `<think>...</think>` (or closed by `<tool_call>`) | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` | Multiple `<tool_call>` blocks | After `</think>` |
| **Hy4.1 Flash** | `<think:opensource>...</think:opensource>` | `<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource>...</tool_call:opensource></tool_calls:opensource>` | Multiple `<tool_call:opensource>` blocks inside wrapper | After `</think:opensource>` |
| **DeepSeek-V4.1 Flash** | `<think>...</think>` | `\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="K" string="true\|false">V</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>` | Multiple `<｜DSML｜ invoke>` blocks inside `<｜DSML｜ calls>` | After `</think>` (when thinking) or immediate |
| **Muse Glimmer 1.5** | `<\|start\|>assistant to=self<\|message\|>...<\|eom\|>` | `<\|start\|>assistant to=NAME<\|message\|><atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="K">V</atem:parameter>\n</atem:invoke>\n</atem:function_calls><\|eom\|>` (or `<\|eot\|>`) | Consecutive tool-recipient frames (or multiple `<atem:invoke>` elements) | Immediate (`to=NAME` or `to=tool`) |
| **NemoChonk (Nano / Flash)** | `[THINK]...[/THINK]` | `[TOOL_CALLS]NAME[ARGS]{...}` (with legacy `[TOOL_CALLS][{...}]` fallback) | Consecutive `[TOOL_CALLS]` segments | Immediate (`[TOOL_CALLS]` / `[TOOL_CALLS]NAME[ARGS]`) |

Unknown tool-call formats continue to be rejected explicitly rather than silently dropping tool definitions.

### Streaming & Safety Guarantees

- **Incremental argument deltas**: String parameters (in Qwen XML, GLM/Hy4 `<arg_value>`, DeepSeek `string="true"`, and Muse `<atem:parameter>`) and JSON objects (in NemoChonk `[ARGS]{...}`) stream incrementally as tokens arrive while holding back only the shortest possible suffix that could begin a closing tag.
- **Exact whitespace & entity fidelity**: Whitespace inside GLM/Hy4 `<arg_value>`, DeepSeek `string="true"`, and Muse `<atem:parameter>` string values is preserved verbatim; XML entities in Muse `name="..."` attributes (`&amp;`, `&quot;`, `&#39;`, `&lt;`, `&gt;`) are unescaped cleanly.
- **Strict cutoff behavior**: Truncated answers (`finish(false)`, e.g. hitting `max_tokens` mid-call) never emit `Piece::CallEnd`, so servers report `length` / `max_tokens` rather than bogus completed calls.
- **`parallel_tool_calls: false`**: `AnswerReader` emits `Piece::CallEnd` as soon as the first call completes, allowing `cria-server` to stop generation immediately after the first call.
- **No prompt-text marker injection**: Tool/control tokens inside message text are encoded via `encode_text` (or byte-level BPE for Tekken), and DSML/ATEM/control markers are ignored when no tools are offered or inside `<think>` reasoning blocks.

## Native Mistral `tekken.json` (NemoChonk) Support

`crates/cria-runtime/src/tekken.rs` implements a native Rust reader for Mistral's `tekken.json` v15 format without adding any new transitive crates to `Cargo.lock` (reusing `base64` and `fancy-regex` already present in the workspace):

- **Token ID layout**: Special tokens occupy `0..default_num_special_tokens` (with `<SPECIAL_i>` fillers); ordinary BPE vocabulary entries are shifted by `+ default_num_special_tokens`.
- **Byte-level BPE**: Uses the checkpoint's regex pre-tokenization pattern (`fancy-regex`, matching `tiktoken`'s Rust engine) and rank-ordered byte-pair merging. Untrusted message content is encoded strictly through BPE, so literal strings such as `[INST]`, `</s>`, or `[TOOL_CALLS]` never become control token IDs.
- **v15 chat encoding**:
  - Inserts control tokens (`<s>`, `</s>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`) by ID.
  - Maps `ReasoningEffort` (`Off`/`Low` -> `"low"`, `High` -> `"high"`, `Xhigh` -> `"max"`) into `[MODEL_SETTINGS]`.
  - Coalesces consecutive `user` or `assistant` messages with `\n\n`, trims trailing ASCII spaces on plain non-thinking assistant text, and reorders tool results to match the preceding assistant turn's `tool_calls` order (`in_call_order`), matching `mistral_common`'s `InstructTokenizerV15` and `InstructRequestNormalizerV15`.
- **Bundle & CLI support**: `CriaTokenizer::from_dir` and `CriaTokenizer::from_files` load `tekken.json` automatically alongside `tokenizer.json`; `cria pack`, `cria run`, and `cria serve` copy and detect `tekken.json` bundles seamlessly.

## Reference-Locked Verification (CPU-Only)

All chat templates, Tekken tokenization, and tool-call parsers are locked against official vendor code in CPU-only CI:

1. **Vendor reference generation (`tools/chat_reference.py`)**:
   - Renders 140 prompts across all 7 published Jinja checkpoints with pinned `transformers==5.27.1` and SHA-256-verified templates/configs.
   - Loads NemoChonk's pinned `tekken.json` (`001e8a39c5a0559a4da5683056bcc5547f0a2a18`) through official `mistral-common==1.13.1` to produce token-for-token raw text, multi-turn chat, and assistant tool-call completion ID fixtures.
   - Renders official vendor assistant tool-call completions for GLM-5.4, Hy4.1 Flash, DeepSeek-V4.1 Flash (cross-checked against DeepSeek's pinned `encoding/encoding.py`), and Muse Glimmer 1.5.
2. **Rust parity test (`crates/cria-runtime/tests/chats.rs`)**:
   - Verifies all 140 Jinja prompts, 10 raw Tekken texts + 20 Tekken chats token-for-token against `mistral_common`, `encode_chat` + `call_start` acceptance across all 5 v0.5 families, and streaming (1 token at a time) + batched `AnswerReader` parsing against every vendor fixture (including truncated mid-call cutoffs).
3. **Scripted server & SDK round-trips**:
   - `crates/cria-server/tests/http.rs` exercises non-streaming, streaming SSE deltas, `parallel_tool_calls: false`, and forced `tool_choice` (`required` and named function) across all 5 newly supported families.
   - `crates/cria-server/tests/sdk/test_openai.py` runs end-to-end OpenAI Python SDK streaming and multi-turn tool-result round-trips against `CRIA_PROFILE=glm54|hy41|deepseek|muse|nemochonk`.
