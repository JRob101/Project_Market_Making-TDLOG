Projet TDLOG 2026
Market Making Bot

## Installation

```bash
pip install -r requirements.txt
```

## Pipeline données → modèle → site

Toutes les commandes se lancent depuis la racine du projet.

1. **Récupérer les données Binance** (BTC/USDT spot, 14 jours, ~400 Mo d'archives) :

   ```bash
   python scripts/fetch_data.py
   ```

   Les archives brutes sont gardées dans `data/raw/trades/` et chaque journée agrégée
   (fenêtres de 100 ms) dans `data/raw/` : relancer le script ne retélécharge rien.
   Le dataset final est `data/raw/btcusdt_ml_dataset_14d.parquet` (non versionné).

2. **Entraîner le modèle et exporter les résultats** :

   ```bash
   python scripts/train_model.py
   ```

   Produit `data/results/ml_results.json` (versionné, pour que le site marche sans
   retélécharger les données).

3. **Lancer le site de présentation** :

   ```bash
   python src/mm_engine/web/app.py
   ```

   puis ouvrir http://localhost:8765. Le serveur envoie les résultats et rejoue
   des ticks du jeu de test par WebSocket.

## Tests

```bash
python -m pytest tests/unit
```
