import asyncio
import socket
import threading

import pytest

from race_engineer.config import ConversationConfig
from race_engineer.intelligence.native_dialogue import LocalDialogueModel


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
