import asyncio
import json

import openai
import pytest
from conftest import KEY
from pydantic import BaseModel

CALLS = """Two sums.</think>I will add.
<tool_call>
<function=add>
<parameter=a>
1
</parameter>
<parameter=b>
2
</parameter>
</function>
</tool_call>
<tool_call>
<function=add>
<parameter=a>
3
</parameter>
<parameter=b>
4
</parameter>
</function>
</tool_call>"""


class Add(BaseModel):
    """Add two numbers."""

    a: int
    b: int


ADD = openai.pydantic_function_tool(Add, name="add")


def user(text):
    return {"role": "user", "content": text}


def test_create(gpt):
    answer = gpt.chat.completions.create(model="m", messages=[user("[[Hm.</think>Hello, 世界!]]")])
    message = answer.choices[0].message
    assert (message.role, message.content) == ("assistant", "Hello, 世界!")
    assert message.reasoning_content == "Hm."
    assert message.tool_calls is None
    assert answer.choices[0].finish_reason == "stop"
    assert answer.id.startswith("chatcmpl-") and answer._request_id.startswith("req_")
    usage = answer.usage
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert usage.completion_tokens_details.reasoning_tokens == 4


def test_settings(gpt):
    def ask(script, **more):
        return gpt.chat.completions.create(model="m", messages=[user(f"[[{script}]]")], **more).choices[0]

    cut = ask("abcdef", reasoning_effort="none", max_completion_tokens=3)
    assert (cut.message.content, cut.finish_reason) == ("abc", "length")
    stopped = ask("</think>one two three", stop=[" three", " two"], temperature=0.5, top_p=0.9, seed=7)
    assert (stopped.message.content, stopped.finish_reason) == ("one", "stop")
    for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"]:
        assert ask("</think>x", reasoning_effort=effort).message.content == "x"


def test_stream(gpt):
    stream = gpt.chat.completions.create(
        model="m",
        messages=[user("[[Hm.</think>Hello 🙂!]]")],
        stream=True,
        stream_options={"include_usage": True},
    )
    chunks = list(stream)
    deltas = [c.choices[0].delta for c in chunks if c.choices]
    assert deltas[0].role == "assistant"
    assert "".join(d.content or "" for d in deltas) == "Hello 🙂!"
    assert "".join(getattr(d, "reasoning_content", None) or "" for d in deltas) == "Hm."
    assert [c.choices[0].finish_reason for c in chunks if c.choices][-1] == "stop"
    assert chunks[-1].usage.completion_tokens > 0 and not chunks[-1].choices


def test_stream_helper(gpt):
    with gpt.chat.completions.stream(model="m", messages=[user(f"[[{CALLS}]]")], tools=[ADD]) as stream:
        events = [event.type for event in stream]
        answer = stream.get_final_completion()
    assert {"content.delta", "content.done", "tool_calls.function.arguments.done"} <= set(events)
    message = answer.choices[0].message
    assert message.content == "I will add.\n"
    assert [c.function.parsed_arguments for c in message.tool_calls] == [Add(a=1, b=2), Add(a=3, b=4)]
    assert answer.choices[0].finish_reason == "tool_calls"


def test_tools_and_their_results(gpt):
    messages = [user(f"[[{CALLS}]]")]
    answer = gpt.chat.completions.create(model="m", messages=messages, tools=[ADD])
    message = answer.choices[0].message
    assert answer.choices[0].finish_reason == "tool_calls"
    # The SDK's own object goes back as it is, and the results in any order.
    messages.append(message)
    for call in reversed(message.tool_calls):
        total = sum(json.loads(call.function.arguments).values())
        content = f"[[Fine.</think>The sums are 3 and {total}.]]"
        messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    answer = gpt.chat.completions.create(model="m", messages=messages, tools=[ADD])
    # The model sees the results in the order of the calls, so the one of the second call is last.
    assert answer.choices[0].message.content == "The sums are 3 and 7."


def test_parse(gpt):
    answer = gpt.chat.completions.parse(
        model="m", messages=[user(f"[[{CALLS}]]")], tools=[ADD], parallel_tool_calls=False
    )
    [call] = answer.choices[0].message.tool_calls
    assert call.function.parsed_arguments == Add(a=1, b=2)


def test_models(gpt):
    [model] = gpt.models.list()
    assert gpt.models.retrieve(model.id) == model
    with pytest.raises(openai.NotFoundError) as error:
        gpt.models.retrieve("other")
    assert error.value.code == "model_not_found"


def test_errors(gpt, locked):
    with pytest.raises(openai.BadRequestError) as error:
        gpt.chat.completions.create(model="m", messages=[user("x")], n=2)
    assert (error.value.param, error.value.code) == ("n", "unsupported_parameter")
    assert error.value.type == "invalid_request_error" and error.value.request_id.startswith("req_")
    with pytest.raises(openai.BadRequestError) as error:
        gpt.chat.completions.create(model="m", messages=[user("x" * 70_000)])
    assert error.value.code == "context_length_exceeded"
    with pytest.raises(openai.AuthenticationError):
        openai.OpenAI(base_url=f"{locked}/v1", api_key="wrong").models.list()
    assert openai.OpenAI(base_url=f"{locked}/v1", api_key=KEY).models.list().data


def test_errors_of_the_engine(gpt, idle):
    with pytest.raises(openai.InternalServerError):
        gpt.chat.completions.create(model="m", messages=[user("[[!fail]]")])
    with pytest.raises(openai.APIError, match="the script says so"):
        list(gpt.chat.completions.create(model="m", messages=[user("[[!fail]]")], stream=True))


def test_a_full_server_is_tried_again(gpt, busy):
    leave = busy()
    with pytest.raises(openai.InternalServerError) as error:
        gpt.chat.completions.create(model="m", messages=[user("x")])
    assert error.value.status_code == 503

    async def ask():
        async with openai.AsyncOpenAI(base_url=gpt.base_url, api_key="none", max_retries=5) as client:
            answer = asyncio.create_task(client.chat.completions.create(model="m", messages=[user("x")]))
            await asyncio.sleep(0.5)
            leave()
            return await answer

    assert asyncio.run(ask()).choices[0].message.content == "Hello!"


def test_many_at_once(gpt, idle):
    async def ask(client, i):
        stream = await client.chat.completions.create(
            model="m", messages=[user(f"[[</think>{'ab' * i} {i}]]")], stream=True
        )
        return "".join([c.choices[0].delta.content or "" async for c in stream])

    async def run():
        async with openai.AsyncOpenAI(base_url=gpt.base_url, api_key="none", max_retries=20) as client:
            return await asyncio.gather(*(ask(client, i) for i in range(24)))

    assert asyncio.run(run()) == [f"{'ab' * i} {i}" for i in range(24)]


def test_leaving_a_stream_frees_the_slot(gpt, idle):
    with gpt.chat.completions.create(model="m", messages=[user("[[on and ...]]")], stream=True) as stream:
        for _, _ in zip(range(20), stream):
            pass
    idle()


def test_raw_responses(gpt):
    raw = gpt.chat.completions.with_raw_response.create(model="m", messages=[user("x")])
    assert raw.headers["x-request-id"].startswith("req_")
    assert raw.parse().choices[0].message.content == "Hello!"
