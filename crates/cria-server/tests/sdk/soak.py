"""Keep a server with a real model busy for a while, then check that it gave everything back.

    python crates/cria-server/tests/sdk/soak.py --url http://127.0.0.1:8080 --minutes 30 --clients 24

Both SDKs ask short and long questions, call tools, continue conversations and hang up in the middle.
The result is an error if a request fails, if more than 3% of the answers are wrong, if a slot stays
busy, or if the device memory differs from the start by more than 1%.
"""

import argparse
import asyncio
import collections
import json
import random
import re
import statistics
import sys
import time

import anthropic
import httpx2
import openai
from test_live import DEGREES, WEATHER, WEATHER_BLOCK

done = collections.Counter()
wrong = collections.Counter()
failures = []
first_token, gaps = [], []


def number(text):
    found = re.findall(r"-?\d+", text.replace(",", ""))
    return int(found[-1]) if found else None


def record(kind, right):
    done[kind] += 1
    wrong[kind] += not right


async def timed(stream, text_of):
    """Join the text of a stream and note how long its tokens took."""
    start = time.perf_counter()
    parts = []
    async for event in stream:
        if text := text_of(event):
            now = time.perf_counter()
            (gaps if parts else first_token).append(now - (last if parts else start))
            last = now
            parts.append(text)
    return "".join(parts)


def delta(chunk):
    return chunk.choices[0].delta.content if chunk.choices else ""


async def short_sum(gpt, _):
    a, b = random.randrange(1000), random.randrange(1000)
    answer = await gpt.chat.completions.create(
        model="m",
        messages=[{"role": "user", "content": f"What is {a} + {b}? Answer with the number only."}],
        reasoning_effort="none",
        max_tokens=20,
    )
    record("short sum", number(answer.choices[0].message.content) == a + b)


async def thought_product(_, claude):
    a, b = random.randrange(10, 100), random.randrange(3, 10)
    async with claude.messages.stream(
        model="m",
        max_tokens=1500,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": f"What is {a} * {b}? End your answer with the number."}],
    ) as stream:
        message = await stream.get_final_message()
    record("thought product", number(message.content[-1].text if message.content else "") == a * b)


async def long_conversation(gpt, _):
    prices = [random.randrange(10, 1000) for _ in range(random.randrange(50, 250))]
    article = " ".join(f"Item {i} costs {price} dollars." for i, price in enumerate(prices))
    messages = [{"role": "system", "content": article}]
    for _ in range(3):
        item = random.randrange(len(prices))
        ask = f"How much does item {item} cost? Answer with the number only."
        messages.append({"role": "user", "content": ask})
        stream = await gpt.chat.completions.create(
            model="m", messages=messages, reasoning_effort="none", max_tokens=20, stream=True
        )
        text = await timed(stream, delta)
        messages.append({"role": "assistant", "content": text})
        record("long conversation", number(text) == prices[item])


async def story(gpt, _):
    ask = f"Write a story of about 150 words about a {random.choice(['fox', 'ship', 'clock'])}."
    stream = await gpt.chat.completions.create(
        model="m",
        messages=[{"role": "user", "content": ask}],
        reasoning_effort="none",
        max_tokens=400,
        stream=True,
    )
    record("story", len((await timed(stream, delta)).split()) > 60)


async def hang_up(gpt, claude):
    ask = [{"role": "user", "content": "Write a very long story about a lighthouse."}]
    if random.random() < 0.5:
        stream = await gpt.chat.completions.create(model="m", messages=ask, max_tokens=4000, stream=True)
        async with stream:
            await take(stream, random.randrange(40))
    else:
        async with claude.messages.stream(model="m", max_tokens=4000, messages=ask) as stream:
            await take(stream, random.randrange(40))
    record("hang up", True)


async def take(stream, count):
    async for _ in stream:
        count -= 1
        if count < 0:
            return


async def tools(gpt, claude):
    ask = {"role": "user", "content": "What is the weather in Oslo and in Cairo? Look up both cities."}
    if random.random() < 0.5:
        answer = await gpt.chat.completions.create(
            model="m", messages=[ask], tools=[WEATHER], reasoning_effort="none", max_tokens=500
        )
        calls = answer.choices[0].message.tool_calls or []
        cities = [json.loads(c.function.arguments).get("city", "") for c in calls]
    else:
        message = await claude.messages.create(model="m", max_tokens=1500, messages=[ask], tools=[WEATHER_BLOCK])
        cities = [b.input.get("city", "") for b in message.content if b.type == "tool_use"]
    record("tools", {c.split(",")[0].lower() for c in cities} == set(DEGREES))


async def refused(gpt, claude):
    try:
        await gpt.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], n=3)
        record("refused", False)
    except openai.BadRequestError:
        pass
    count = await claude.messages.count_tokens(model="m", messages=[{"role": "user", "content": "x " * 50}])
    record("refused", count.input_tokens > 50)


SCENES = {short_sum: 4, thought_product: 3, long_conversation: 4, story: 3, hang_up: 3, tools: 2, refused: 1}


async def client(url, key, end, seed):
    random.seed(seed)
    async with (
        openai.AsyncOpenAI(base_url=f"{url}/v1", api_key=key, max_retries=100, timeout=600) as gpt,
        anthropic.AsyncAnthropic(base_url=url, api_key=key, max_retries=100, timeout=600) as claude,
    ):
        while time.monotonic() < end:
            [scene] = random.choices(list(SCENES), SCENES.values())
            try:
                await scene(gpt, claude)
            except Exception as error:  # noqa: BLE001 - every kind of failure counts
                failures.append(f"{scene.__name__}: {type(error).__name__}: {error}"[:300])
                await asyncio.sleep(1)


def metrics(http):
    values = {}
    for line in http.get("/metrics").text.splitlines():
        if not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            values[name] = float(value)
    return values


def memory(values):
    return [values[f'cria_device_memory_bytes{{state="{s}"}}'] / 2**20 for s in ("used", "reserved")]


async def watch(http, end):
    while time.monotonic() < end:
        await asyncio.sleep(min(60, max(1, end - time.monotonic())))
        now = await asyncio.to_thread(metrics, http)
        used, reserved = memory(now)
        running, queued = (now[f'cria_requests{{state="{s}"}}'] for s in ("running", "queued"))
        print(
            f"{sum(done.values())} answers, {len(failures)} failures | running {running:.0f}, waiting {queued:.0f} | "
            f"{now['cria_generated_tokens_total']:.0f} tokens | memory {used:.0f} / {reserved:.0f} MiB",
            flush=True,
        )


async def main():
    args = argparse.ArgumentParser()
    args.add_argument("--url", default="http://127.0.0.1:8080")
    args.add_argument("--key", default="none")
    args.add_argument("--minutes", type=float, default=30)
    args.add_argument("--clients", type=int, default=24)
    args = args.parse_args()
    http = httpx2.Client(base_url=args.url, headers={"x-api-key": args.key}, timeout=60)
    # Buffers grow a little with the first requests, so those come before the comparison.
    await client(args.url, args.key, time.monotonic() + 5, 0)
    before = metrics(http)
    start = time.monotonic()
    end = start + 60 * args.minutes
    await asyncio.gather(watch(http, end), *(client(args.url, args.key, end, i) for i in range(args.clients)))
    seconds = time.monotonic() - start
    deadline = time.monotonic() + 30
    while any(r["request"] is not None for r in http.get("/slots").json()["slots"]):
        if time.monotonic() > deadline:
            failures.append("a slot is still busy")
            break
        await asyncio.sleep(0.2)
    after = metrics(http)
    tokens = after["cria_generated_tokens_total"] - before["cria_generated_tokens_total"]
    for kind, count in sorted(done.items()):
        print(f"  {kind:<18} {count:>6} answers, {wrong[kind]} wrong")
    print(f"{tokens:.0f} tokens in {seconds:.0f} s: {tokens / seconds:.1f} tokens/s")
    for name, times in (("first token", first_token), ("between tokens", gaps)):
        cuts = statistics.quantiles(times, n=100)
        print(f"  {name:<15} p50 {1000 * cuts[49]:.0f} ms, p95 {1000 * cuts[94]:.0f} ms, p99 {1000 * cuts[98]:.0f} ms")
    change = [100 * (b / a - 1) for a, b in zip(memory(before), memory(after))]
    print(f"memory before {memory(before)}, after {memory(after)} MiB: used {change[0]:+.2f}%, reserved {change[1]:+.2f}%")
    for failure, count in collections.Counter(failures).most_common(10):
        print(f"  {count} x {failure}")
    share = sum(wrong.values()) / max(1, sum(done.values()))
    ok = not failures and share < 0.03 and all(abs(c) <= 1 for c in change)
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
