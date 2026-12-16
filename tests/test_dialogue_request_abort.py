import asyncio
import json
import logging
import socket
import threading

import pytest

from race_engineer.config import ConversationConfig
from race_engineer.intelligence.native_dialogue import LocalDialogueModel
from race_engineer.radio_diagnostics import RadioTrace


def test_an_abandoned_request_closes_its_connection_so_the_server_slot_frees():
    """llama-server stops generating when the client goes away."""
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    accepted, closed = threading.Event(), threading.Event()

    def server():
        connection, _ = listener.accept()
        accepted.set()
        connection.settimeout(5)
        try:
            while connection.recv(65_536):  # Read the request, then wait like a busy model.
                pass
            closed.set()  # The client shut down its side.
        except TimeoutError:
            pass  # Still connected: the slot would stay busy.
        except OSError:
            closed.set()  # The client reset the connection.
        finally:
            connection.close()

    thread = threading.Thread(target=server, daemon=True)
    thread.start()
    model = LocalDialogueModel(ConversationConfig(port=port, timeout_s=30))

    async def run():
        request = asyncio.create_task(model.request([], tool_choice="none"))
        await asyncio.to_thread(accepted.wait, 5)
        await asyncio.sleep(0.1)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    try:
        asyncio.run(run())
        assert closed.wait(2), "the abandoned request kept its connection open"
    finally:
        listener.close()


def test_each_model_request_logs_the_servers_own_timing(monkeypatch, caplog):
    """Shows whether a slow answer was llama-server itself or time spent around it."""
    body = {
        "choices": [{"finish_reason": "stop", "message": {"content": "P5."}}],
        "usage": {"prompt_tokens": 636, "completion_tokens": 4,
                  "prompt_tokens_details": {"cached_tokens": 600}},
        "timings": {"prompt_ms": 31.5, "predicted_ms": 17.0, "private": "secret"},
    }

    class Connection:
        sock = None

        def __init__(self, *_, **__):
            pass

        def request(self, *_):
            pass

        def getresponse(self):
            return self

        status = 200

        def read(self, limit):
            return json.dumps(body).encode()[:limit]

        def close(self):
            pass

    monkeypatch.setattr(
        "race_engineer.intelligence.native_dialogue.http.client.HTTPConnection", Connection
    )
    model = LocalDialogueModel(ConversationConfig())
    with caplog.at_level(logging.INFO), RadioTrace("run", "trace").bind():
        asyncio.run(model.request([], tool_choice="none"))
    timing = next(r for r in caplog.records if getattr(r, "event", "") == "radio_model_timing")
    assert (timing.prompt_ms, timing.generation_ms, timing.prompt_tokens) == (31.5, 17.0, 636)
    assert (timing.cached_prompt_tokens, timing.completion_tokens) == (600, 4)
    assert not hasattr(timing, "private")
