"""The official SDKs of OpenAI and Anthropic against the server.

    cargo build -p cria-server --example scripted
    python -m pytest crates/cria-server/tests/sdk

The tests start the scripted model on a free port. Its answers are the last `[[...]]` of a conversation.
Set CRIA_URL to run `test_live.py` against a server with a real model instead.
"""

import os
import subprocess
import time
from pathlib import Path

import anthropic
import httpx2
import openai
import pytest

ROOT = Path(__file__).parents[4]
LIVE = os.environ.get("CRIA_URL")
KEY = "test-key"

# These need scripted answers, and the live tests need a real model.
collect_ignore = ["test_openai.py", "test_anthropic.py"] if LIVE else ["test_live.py"]


def start(**env):
    program = ROOT / "target/debug/examples" / ("scripted.exe" if os.name == "nt" else "scripted")
    program = os.environ.get("CRIA_SCRIPTED", program)
    process = subprocess.Popen(
        [program, "127.0.0.1:0"], stdout=subprocess.PIPE, text=True, env={**os.environ, **env}
    )
    return process, process.stdout.readline().split()[-1]


@pytest.fixture(scope="session")
def url():
    if LIVE:
        yield LIVE
        return
    process, address = start()
    yield address
    process.kill()


@pytest.fixture(scope="session")
def locked():
    """A server that asks for a key."""
    process, address = start(CRIA_API_KEY=KEY)
    yield address
    process.kill()


@pytest.fixture
def gpt(url):
    with openai.OpenAI(base_url=f"{url}/v1", api_key="none", max_retries=0) as client:
        yield client


@pytest.fixture
def claude(url):
    with anthropic.Anthropic(base_url=url, api_key="none", max_retries=0) as client:
        yield client


def slots(url):
    return httpx2.get(f"{url}/slots").json()


def wait_until(url, test, what):
    deadline = time.monotonic() + 20
    while not test(state := slots(url)):
        assert time.monotonic() < deadline, f"never {what}: {state}"
        time.sleep(0.01)


@pytest.fixture
def idle(url):
    """Wait until no request runs. A test that uses this leaves no slot behind."""

    def wait():
        wait_until(url, lambda s: all(x["request"] is None for x in s["slots"]) and not s["queued"], "idle")

    wait()
    yield wait
    wait()


@pytest.fixture
def busy(url, idle):
    """Fill all slots and the queue with endless answers. Returns a function that ends them."""
    clients = []

    def fill():
        body = {"messages": [{"role": "user", "content": "[[on and ...]]"}], "stream": True}
        for _ in range(6):
            client = httpx2.Client(timeout=30)
            request = client.build_request("POST", f"{url}/v1/chat/completions", json=body)
            clients.append((client, client.send(request, stream=True)))
        wait_until(url, lambda s: len(s["queued"]) == 2, "full")
        return leave

    def leave():
        while clients:
            client, response = clients.pop()
            response.close()
            client.close()

    yield fill
    leave()
