"""
Site du projet : un serveur WebSocket qui envoie au navigateur les résultats du
machine learning sur les données Binance, puis rejoue des ticks "en direct".

Lancer depuis la racine du projet :
    python src/mm_engine/web/app.py
puis ouvrir http://localhost:8765

Messages envoyés au navigateur (JSON) :
    {"type": "results", "data": {...}}       une fois, à la connexion
    {"type": "tick", ...}                     10 fois par seconde
    {"type": "prediction", "ofi": .., "dp": ..}  réponse à une question

Messages reçus du navigateur :
    {"action": "pause"} / {"action": "play"}
    {"action": "predict", "ofi": 0.5}
"""

import asyncio
import json
from http import HTTPStatus
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

HOST, PORT = "localhost", 8765
STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_FILE = Path(__file__).resolve().parents[3] / "data" / "results" / "ml_results.json"
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


def load_results():
    with open(RESULTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def predict(model, ofi):
    """ΔP prédit = a + b * OFI, avec l'OFI plafonné comme à l'entraînement."""
    low, high = model["ofi_bounds"]
    ofi = min(max(ofi, low), high)
    return model["intercept"] + model["coef"] * ofi


def serve_page(connection, request):
    """Requête HTTP classique (le navigateur demande la page) : on renvoie le fichier."""
    if request.path == "/ws":
        return None  # None = on laisse passer : c'est la connexion WebSocket
    if request.path not in STATIC_FILES:
        return connection.respond(HTTPStatus.NOT_FOUND, "Page introuvable\n")
    filename, content_type = STATIC_FILES[request.path]
    body = (STATIC_DIR / filename).read_bytes()
    headers = Headers(
        [("Content-Type", content_type + "; charset=utf-8"), ("Content-Length", str(len(body)))]
    )
    return Response(HTTPStatus.OK, "OK", headers, body)


async def send_ticks(websocket, ticks, state):
    """Rejoue les fenêtres de 100 ms du jeu de test et compte les bonnes prédictions."""
    correct, total = 0, 0
    i = 0
    while True:
        if state["paused"]:
            await asyncio.sleep(0.1)
            continue
        tick = ticks[i]
        # On ne compte que les fenêtres où le prix a vraiment bougé
        if tick["real"] != 0:
            total += 1
            if (tick["pred"] > 0) == (tick["real"] > 0):
                correct += 1
        await websocket.send(json.dumps({"type": "tick", **tick, "correct": correct, "total": total}))
        i = (i + 1) % len(ticks)  # on reboucle à la fin
        await asyncio.sleep(0.1)


async def handler(websocket):
    results = load_results()
    ticks = results.pop("replay")
    await websocket.send(json.dumps({"type": "results", "data": results}))

    state = {"paused": False}
    sender = asyncio.create_task(send_ticks(websocket, ticks, state))
    try:
        async for message in websocket:
            command = json.loads(message)
            if command["action"] == "pause":
                state["paused"] = True
            elif command["action"] == "play":
                state["paused"] = False
            elif command["action"] == "predict":
                ofi = float(command["ofi"])
                answer = {"type": "prediction", "ofi": ofi, "dp": predict(results["model"], ofi)}
                await websocket.send(json.dumps(answer))
    finally:
        sender.cancel()


async def main():
    async with serve(handler, HOST, PORT, process_request=serve_page) as server:
        print(f"Site disponible sur http://{HOST}:{PORT}  (Ctrl+C pour arrêter)")
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
