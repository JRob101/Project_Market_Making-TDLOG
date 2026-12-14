"""Tests du serveur WebSocket du site (serveur réel sur un port libre)."""

import asyncio
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from mm_engine.web import app

FAKE_RESULTS = {
    "model": {"coef": 10.0, "intercept": 0.0, "ofi_bounds": [-0.5, 0.5]},
    "metrics": {"r2_test": 0.02},
    "replay": [
        {"t": "14:00:00.000", "mid": 100.0, "ofi": 0.1, "pred": 1.0, "real": 2.0},
        {"t": "14:00:00.100", "mid": 102.0, "ofi": -0.1, "pred": -1.0, "real": 3.0},
    ],
}


def test_predict_clips_ofi_like_training():
    model = FAKE_RESULTS["model"]
    assert app.predict(model, 0.1) == 1.0
    assert app.predict(model, 100.0) == 5.0  # plafonné à 0.5


def test_websocket_session(monkeypatch=None):
    app.load_results = lambda: json.loads(json.dumps(FAKE_RESULTS))

    async def scenario():
        async with serve(app.handler, "localhost", 0, process_request=app.serve_page) as server:
            port = server.sockets[0].getsockname()[1]

            # La page HTML est servie en HTTP classique
            html = await asyncio.to_thread(lambda: urllib.request.urlopen(f"http://localhost:{port}/").read())
            assert b"[ market maker ]" in html

            async with connect(f"ws://localhost:{port}/ws") as ws:
                first = json.loads(await ws.recv())
                assert first["type"] == "results" and "replay" not in first["data"]

                tick1 = json.loads(await ws.recv())
                tick2 = json.loads(await ws.recv())
                assert tick1["type"] == "tick" and (tick1["correct"], tick1["total"]) == (1, 1)
                assert (tick2["correct"], tick2["total"]) == (1, 2)  # prédit baisse, prix monte

                await ws.send(json.dumps({"action": "predict", "ofi": 0.2}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg["type"] == "prediction":
                        break
                assert msg["dp"] == 2.0

    asyncio.run(scenario())
