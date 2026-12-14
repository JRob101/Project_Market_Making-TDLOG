// Connexion au serveur WebSocket (src/mm_engine/web/app.py)
const socket = new WebSocket("ws://" + location.host + "/ws");
let paused = false;

// ---------- petits outils d'affichage
function num(x, decimals) {
  return x.toLocaleString("fr-FR", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}
function pct(x) {
  return num(100 * x, 1) + " %";
}
function signed(x, decimals) {
  const cls = x > 0 ? "up" : x < 0 ? "down" : "";
  return `<span class="${cls}">${x > 0 ? "+" : ""}${num(x, decimals)}</span>`;
}
function rows(table, lines) {
  document.getElementById(table).innerHTML = lines.map((l) => `<tr><td>${l[0]}</td><td>${l[1]}</td></tr>`).join("");
}

// ---------- messages reçus du serveur
socket.onopen = () => {
  document.getElementById("status").textContent = "connecté";
  document.getElementById("status").className = "on";
};
socket.onclose = () => {
  document.getElementById("status").textContent = "déconnecté";
  document.getElementById("status").className = "off";
};
socket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.type === "results") showResults(message.data);
  if (message.type === "tick") showTick(message);
  if (message.type === "prediction") showPrediction(message);
};

function showResults(r) {
  const d = r.data, m = r.metrics;

  rows("data-table", [
    ["Marché", d.symbol + " (Binance spot)"],
    ["Période", `${d.start} → ${d.end} UTC (${d.n_days} jours)`],
    ["Trades", num(d.n_trades, 0)],
    ["Volume échangé", num(d.volume_btc, 0) + " BTC"],
    ["Prix", `${num(d.price_min, 0)} $ → ${num(d.price_max, 0)} $`],
    ["Fenêtres de 100 ms", num(d.n_windows, 0)],
  ]);

  document.getElementById("formula").innerHTML =
    `ΔP = ${num(r.model.intercept, 4)} + <b>${num(r.model.coef, 2)}</b> × OFI`;
  document.getElementById("test-start").textContent = "à partir du " + d.test_start + " UTC";
  rows("metrics-table", [
    ["Fenêtres d'entraînement / de test", `${num(m.n_train, 0)} / ${num(m.n_test, 0)}`],
    ["R² entraînement / test", `${pct(m.r2_train)} / ${pct(m.r2_test)}`],
    ["Bonnes directions (test)", `<b>${pct(m.accuracy_test)}</b> (hasard : 50 %)`],
  ]);

  const o = r.options;
  document.getElementById("options-intro").textContent =
    `Volatilité mesurée sur les données : ${pct(o.sigma)} par an. Prix Black-Scholes d'options européennes ` +
    `à ${o.T_days} jours, spot ${num(o.spot, 0)} $.`;
  document.getElementById("options-table").innerHTML =
    "<tr><th>Strike</th><th>Call</th><th>Delta call</th><th>Put</th><th>Delta put</th></tr>" +
    o.table.map((x) => `<tr><td>${num(x.strike, 0)} $</td><td>${num(x.call, 0)} $</td><td>${num(x.call_delta, 2)}</td><td>${num(x.put, 0)} $</td><td>${num(x.put_delta, 2)}</td></tr>`).join("");

  document.getElementById("generated").textContent = "résultats du " + new Date(r.generated_at).toLocaleString("fr-FR");
}

function showTick(t) {
  const good = t.real === 0 ? "" : (t.pred > 0) === (t.real > 0) ? '<span class="up">✓</span>' : '<span class="down">✗</span>';
  const body = document.querySelector("#ticks-table tbody");
  body.insertAdjacentHTML("afterbegin",
    `<tr><td>${t.t}</td><td>${num(t.mid, 2)} $</td><td>${signed(t.ofi, 3)}</td><td>${signed(t.pred, 2)}</td><td>${signed(t.real, 2)}</td><td>${good}</td></tr>`);
  while (body.rows.length > 12) body.deleteRow(-1);
  if (t.total > 0) {
    document.getElementById("score").textContent = `${t.correct} / ${t.total} (${pct(t.correct / t.total)})`;
  }
}

function showPrediction(p) {
  const direction = p.dp > 0 ? "monter" : p.dp < 0 ? "baisser" : "ne pas bouger";
  document.getElementById("prediction").innerHTML =
    `Le modèle prévoit que le prix va <b>${direction}</b> de ${signed(p.dp, 2)} $ dans les 500 ms.`;
}

// ---------- messages envoyés au serveur
document.getElementById("pause").onclick = () => {
  paused = !paused;
  socket.send(JSON.stringify({ action: paused ? "pause" : "play" }));
  document.getElementById("pause").textContent = paused ? "Reprendre" : "Pause";
};
document.getElementById("predict").onclick = () => {
  const ofi = parseFloat(document.getElementById("ofi-input").value);
  socket.send(JSON.stringify({ action: "predict", ofi: ofi }));
};
