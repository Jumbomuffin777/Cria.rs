import asyncio

import anthropic
import pytest
from anthropic import beta_tool
from conftest import KEY
from test_openai import CALLS, user

ADD = {
    "name": "add",
    "description": "Add two numbers.",
    "input_schema": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
}


def test_create(claude):
    message = claude.messages.create(model="m", max_tokens=100, messages=[user("[[Hm.</think>Hello, 世界!]]")])
    assert [b.type for b in message.content] == ["thinking", "text"]
    assert (message.content[0].thinking, message.content[1].text) == ("Hm.", "Hello, 世界!")
    assert (message.role, message.stop_reason, message.stop_sequence) == ("assistant", "end_turn", None)
    assert message.id.startswith("msg_") and message._request_id.startswith("req_")
    assert message.usage.output_tokens_details.thinking_tokens == 4
    assert message.usage.input_tokens + message.usage.cache_read_input_tokens > 40


def test_settings(claude):
    def ask(script, max_tokens=50, **more):
        return claude.messages.create(model="m", max_tokens=max_tokens, messages=[user(f"[[{script}]]")], **more)

    off = {"type": "disabled"}
    assert ask("abcdef", 3, thinking=off).stop_reason == "max_tokens"
    stopped = ask("one two three", stop_sequences=[" three", " two"], thinking=off, system="Count.")
    assert (stopped.stop_reason, stopped.stop_sequence) == ("stop_sequence", " two")
    assert stopped.content[0].text == "one"
    for effort in ["low", "medium", "high", "xhigh", "max"]:
        more = {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
        assert ask("</think>x", **more).content[0].text == "x"
    hidden = ask("Hm.</think>x", thinking={"type": "adaptive", "display": "omitted"})
    assert hidden.content[0].thinking == ""
    assert ask("abc", thinking=off, extra_body={"temperature": 0.5, "top_k": 5}).content[0].text == "abc"


def test_stream(claude):
    messages = [user(f"[[{CALLS}]]")]
    with claude.messages.stream(model="m", max_tokens=1000, messages=messages, tools=[ADD]) as stream:
        kinds = {event.type for event in stream}
        message = stream.get_final_message()
    assert {"thinking", "signature", "text", "input_json", "content_block_stop", "message_stop"} <= kinds
    assert [b.type for b in message.content] == ["thinking", "text", "tool_use", "tool_use"]
    assert message.content[0].signature
    assert [b.input for b in message.content[2:]] == [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    assert message.stop_reason == "tool_use" and message.usage.output_tokens > 100
    whole = claude.messages.create(model="m", max_tokens=1000, messages=messages, tools=[ADD])
    texts = [[b.model_dump(exclude={"id"}) for b in m.content] for m in (message, whole)]
    for blocks in texts:
        for block in blocks:
            block.pop("parsed_output", None)
    assert texts[0] == texts[1]
    with claude.messages.stream(model="m", max_tokens=50, messages=[user("[[</think>a b c]]")]) as stream:
        assert "".join(stream.text_stream) == "a b c"
    raw = claude.messages.create(model="m", max_tokens=50, messages=[user("x")], stream=True)
    kinds = [event.type for event in raw]
    assert (kinds[0], kinds[-1]) == ("message_start", "message_stop")


def test_tools_and_their_results(claude):
    messages = [user(f"[[{CALLS}]]")]
    message = claude.messages.create(model="m", max_tokens=1000, messages=messages, tools=[ADD])
    calls = [b for b in message.content if b.type == "tool_use"]
    results = [
        {
            "type": "tool_result",
            "tool_use_id": call.id,
            "content": [{"type": "text", "text": f"[[Fine.</think>The last sum is {sum(call.input.values())}.]]"}],
        }
        for call in reversed(calls)
    ]
    messages += [{"role": "assistant", "content": message.content}, user(results)]
    message = claude.messages.create(model="m", max_tokens=1000, messages=messages, tools=[ADD])
    assert message.content[-1].text == "The last sum is 7."
    assert message.stop_reason == "end_turn"


@pytest.mark.parametrize("stream", [False, True])
def test_tool_runner(claude, stream):
    called = []

    @beta_tool
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        called.append((a, b))
        return f"[[Fine.</think>The last sum is {a + b}.]]"

    runner = claude.beta.messages.tool_runner(
        model="m", max_tokens=1000, messages=[user(f"[[{CALLS}]]")], tools=[add], stream=stream
    )
    if stream:
        messages = [turn.get_final_message() for turn in runner]
    else:
        messages = list(runner)
    assert called == [(1, 2), (3, 4)]
    assert messages[-1].content[-1].text == "The last sum is 7."
    # The model has to see the whole conversation again, not only the results.
    first, last = (m.usage.input_tokens + m.usage.cache_read_input_tokens for m in messages)
    assert last > first


def test_count_tokens(claude):
    ask = {"model": "m", "messages": [user("[[</think>x]]")], "tools": [ADD], "system": "Be brief."}
    count = claude.messages.count_tokens(**ask).input_tokens
    usage = claude.messages.create(max_tokens=10, **ask).usage
    assert count == usage.input_tokens + usage.cache_read_input_tokens


def test_models(claude):
    [model] = claude.models.list()
    assert claude.models.retrieve(model.id).max_input_tokens == model.max_input_tokens > 0
    with pytest.raises(anthropic.NotFoundError):
        claude.models.retrieve("other")


def test_errors(claude, locked):
    with pytest.raises(anthropic.BadRequestError) as error:
        prefill = [user("x"), {"role": "assistant", "content": "y"}]
        claude.messages.create(model="m", max_tokens=10, messages=prefill)
    assert error.value.type == "invalid_request_error" and error.value.request_id.startswith("req_")
    with pytest.raises(anthropic.AuthenticationError):
        anthropic.Anthropic(base_url=locked, api_key="wrong").models.list()
    assert anthropic.Anthropic(base_url=locked, api_key=KEY).models.list().data
    assert anthropic.Anthropic(base_url=locked, auth_token=KEY, api_key=None).models.list().data


def test_errors_of_the_engine(claude, idle):
    ask = {"model": "m", "max_tokens": 10, "messages": [user("[[!fail]]")]}
    with pytest.raises(anthropic.InternalServerError):
        claude.messages.create(**ask)
    with pytest.raises(anthropic.APIStatusError, match="the script says so"):
        with claude.messages.stream(**ask) as stream:
            stream.until_done()


def test_a_full_server_is_tried_again(claude, busy, url):
    leave = busy()
    ask = {"model": "m", "max_tokens": 50, "messages": [user("x")]}
    with pytest.raises(anthropic.OverloadedError):
        claude.messages.create(**ask)

    async def run():
        async with anthropic.AsyncAnthropic(base_url=url, api_key="none", max_retries=5) as client:
            answer = asyncio.create_task(client.messages.create(**ask))
            await asyncio.sleep(0.5)
            leave()
            return await answer

    assert asyncio.run(run()).content[-1].text == "Hello!"


def test_leaving_a_stream_frees_the_slot(claude, idle):
    ask = {"model": "m", "max_tokens": 50_000, "messages": [user("[[</think>on and ...]]")]}
    with claude.messages.stream(**ask) as stream:
        for _, _ in zip(range(20), stream.text_stream):
            pass
    idle()
