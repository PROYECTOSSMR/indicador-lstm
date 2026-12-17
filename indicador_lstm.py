"""
Indicador de direccion del mercado: order flow + machine learning + LSTM.

Estima la probabilidad de que el precio este mas arriba dentro de H velas,
y mide el acierto en datos que los modelos nunca vieron.

Instalar:  pip install numpy pandas scikit-learn torch

Uso:
  python indicador_lstm.py --binance BTCUSDT --intervalo 15m --velas 20000
  python indicador_lstm.py --csv mis_datos.csv
  python indicador_lstm.py --binance BTCUSDT --panel panel.html   (panel visual)
  python indicador_lstm.py --demo senal      (simulado, con patron escondido)
  python indicador_lstm.py --demo azar       (simulado, sin patron)

Columnas del CSV: time, open, high, low, close, volume
Opcional: buy_volume (volumen comprador agresivo). Sin ella el delta se
aproxima con la forma de la vela, que es bastante menos preciso.

Uso educativo. No es asesoria financiera ni ejecuta operaciones.
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch import nn


# ---------------------------------------------------------------- datos
def cargar_csv(ruta):
    df = pd.read_csv(ruta)
    df.columns = [c.strip().lower() for c in df.columns]
    faltan = {"time", "open", "high", "low", "close", "volume"} - set(df.columns)
    if faltan:
        raise SystemExit(f"Al CSV le faltan columnas: {sorted(faltan)}")
    if pd.api.types.is_numeric_dtype(df["time"]):
        unidad = "ms" if df["time"].iloc[0] > 1e11 else "s"
        df["time"] = pd.to_datetime(df["time"], unit=unidad, utc=True)
    else:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time").drop_duplicates("time").reset_index(drop=True)


def descargar_binance(simbolo, intervalo, velas):
    """Velas publicas de Binance (sin clave). Incluyen el volumen comprador agresivo."""
    filas, fin = [], None
    while len(filas) < velas:
        q = {"symbol": simbolo, "interval": intervalo, "limit": 1000}
        if fin is not None:
            q["endTime"] = fin
        url = "https://data-api.binance.vision/api/v3/klines?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=30) as r:
            lote = json.load(r)
        if not lote:
            break
        filas = lote + filas
        fin = lote[0][0] - 1
        if len(lote) < 1000:
            break
        time.sleep(0.15)
    ahora = time.time() * 1000
    filas = [f for f in filas if f[6] < ahora][-velas:]  # solo velas cerradas
    d = pd.DataFrame(filas).iloc[:, [0, 1, 2, 3, 4, 5, 9]]
    d.columns = ["time", "open", "high", "low", "close", "volume", "buy_volume"]
    d = d.astype({c: float for c in d.columns[1:]})
    d["time"] = pd.to_datetime(d["time"], unit="ms", utc=True)
    return d


def datos_demo(tipo, n, semilla):
    """'senal': el delta reciente empuja el precio futuro. 'azar': no hay relacion."""
    rng = np.random.default_rng(semilla)
    flujo = np.zeros(n)
    for i in range(1, n):
        flujo[i] = 0.9 * flujo[i - 1] + rng.normal(0, 0.4)
    ret = rng.normal(0, 0.001, n)
    if tipo == "senal":
        ret[1:] += 0.00025 * flujo[:-1]
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[100, close[:-1]]
    mecha = np.abs(rng.normal(0, 0.0005, (2, n)))
    vol = rng.lognormal(5, 0.4, n)
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
        "open": open_, "close": close,
        "high": np.maximum(open_, close) * (1 + mecha[0]),
        "low": np.minimum(open_, close) * (1 - mecha[1]),
        "volume": vol, "buy_volume": vol / (1 + np.exp(-flujo)),
    })


# ---------------------------------------------------------------- variables
def crear_variables(df):
    """Cada fila usa solo informacion disponible al cierre de esa vela."""
    c, v = df["close"], df["volume"]
    rango = (df["high"] - df["low"]).replace(0, np.nan)
    if "buy_volume" in df:
        delta = 2 * df["buy_volume"] - v
    else:
        delta = v * ((2 * c - df["high"] - df["low"]) / rango).fillna(0)
    ret = np.log(c).diff()
    sigma = ret.rolling(50).std().replace(0, np.nan)
    previo = c.shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - previo).abs(),
                    (df["low"] - previo).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().replace(0, np.nan)

    x = pd.DataFrame(index=df.index)
    x["delta"] = delta / v.replace(0, np.nan)
    for k in (5, 20):
        suma_v = v.rolling(k).sum().replace(0, np.nan)
        x[f"cvd_{k}"] = delta.rolling(k).sum() / suma_v
        x[f"ret_{k}"] = np.log(c).diff(k) / (sigma * np.sqrt(k))
        vwap = (c * v).rolling(k).sum() / suma_v
        x[f"dist_vwap_{k}"] = (c - vwap) / atr
    x["ret_1"] = ret / sigma
    # Absorcion: mucho delta en una direccion sin que el precio lo acompane
    x["absorcion"] = x["cvd_5"] - np.tanh(x["ret_5"])
    x["volumen"] = np.log(v.replace(0, np.nan) / v.rolling(50).mean())
    x["cuerpo"] = ((c - df["open"]) / rango).fillna(0)
    x["volatilidad"] = np.log(sigma / sigma.rolling(200).mean())
    hora = df["time"].dt.hour + df["time"].dt.minute / 60
    x["hora_sen"], x["hora_cos"] = np.sin(hora * np.pi / 12), np.cos(hora * np.pi / 12)
    return x.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- LSTM
class RedLSTM(nn.Module):
    def __init__(self, n_var, oculto=32):
        super().__init__()
        self.lstm = nn.LSTM(n_var, oculto, batch_first=True)
        self.salida = nn.Sequential(nn.Dropout(0.3), nn.Linear(oculto, 1))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.salida(h[:, -1]).squeeze(-1)


def lotes(X, idx, ventana, tam=512):
    for i in range(0, len(idx), tam):
        b = idx[i:i + tam]
        yield b, torch.from_numpy(X[b[:, None] + np.arange(-ventana + 1, 1)])


def predecir_lstm(red, X, idx, ventana):
    red.eval()
    with torch.no_grad():
        return np.concatenate([red(x).numpy() for _, x in lotes(X, idx, ventana)])


def entrenar_lstm(X, y, i_ent, i_val, ventana, epocas, semilla):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    red = RedLSTM(X.shape[1])
    opt = torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=1e-3)
    perdida = nn.BCEWithLogitsLoss()
    y_val = torch.from_numpy(y[i_val].astype(np.float32))
    mejor, pesos, espera = np.inf, None, 0
    for ep in range(epocas):
        red.train()
        for b, x in lotes(X, rng.permutation(i_ent), ventana, 256):
            opt.zero_grad()
            perdida(red(x), torch.from_numpy(y[b].astype(np.float32))).backward()
            nn.utils.clip_grad_norm_(red.parameters(), 1.0)
            opt.step()
        val = perdida(torch.from_numpy(predecir_lstm(red, X, i_val, ventana)), y_val).item()
        print(f"  LSTM epoca {ep + 1:2d}  error de validacion {val:.4f}")
        if val < mejor - 1e-5:
            mejor, espera = val, 0
            pesos = {k: t.clone() for k, t in red.state_dict().items()}
        else:
            espera += 1
            if espera >= 4:
                break
    if pesos is None:
        raise SystemExit("La LSTM no pudo entrenar: revisa los datos.")
    red.load_state_dict(pesos)
    return red


# ---------------------------------------------------------------- panel
def escribir_panel(ruta, *escenas, estilo="cuarzo"):
    datos = json.dumps(escenas, ensure_ascii=False).replace("<", "\\u003c")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(PLANTILLA.replace("__ESTILO__", estilo).replace("__DATOS__", datos))
    print(f"Panel visual guardado en {ruta}: abrelo en tu navegador.")


# ---------------------------------------------------------------- principal
def main():
    p = argparse.ArgumentParser(description="Indicador de direccion: order flow + ML + LSTM")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv")
    g.add_argument("--binance", metavar="SIMBOLO")
    g.add_argument("--demo", choices=["senal", "azar"])
    p.add_argument("--intervalo", default="15m")
    p.add_argument("--velas", type=int, default=20000)
    p.add_argument("--horizonte", type=int, default=4, help="velas hacia adelante")
    p.add_argument("--ventana", type=int, default=32, help="velas que mira la LSTM")
    p.add_argument("--epocas", type=int, default=25)
    p.add_argument("--semilla", type=int, default=7)
    p.add_argument("--salida", default="predicciones.csv")
    p.add_argument("--panel", metavar="ARCHIVO.html", help="crea ademas el panel visual")
    p.add_argument("--estilo", choices=["cuarzo", "tarjeta", "diamante"], default="cuarzo")
    a = p.parse_args()
    if a.horizonte < 1 or a.ventana < 2:
        p.error("horizonte debe ser >= 1 y ventana >= 2")

    if a.csv:
        df = cargar_csv(a.csv)
    elif a.binance:
        df = descargar_binance(a.binance.upper(), a.intervalo, a.velas)
    else:
        df = datos_demo(a.demo, a.velas, a.semilla)
    if "buy_volume" not in df:
        print("AVISO: no hay buy_volume; el delta es una aproximacion.")

    H, W = a.horizonte, a.ventana
    var = crear_variables(df)
    futuro = df["close"].shift(-H)
    y = (futuro > df["close"]).to_numpy().astype(int)
    completa = var.notna().all(axis=1)
    ventana_ok = completa.rolling(W).sum().eq(W)
    tiene_resultado = futuro.notna() & (futuro != df["close"])
    idx = np.flatnonzero(ventana_ok & tiene_resultado)
    if len(idx) < 3000:
        raise SystemExit(f"Solo hay {len(idx)} velas utiles; se necesitan al menos 3000.")

    # Orden cronologico: 60% entrena, 10% frena la LSTM, 10% combina, 20% examen.
    # Se descartan H velas en cada corte para que las etiquetas no se filtren.
    cortes = [idx[int(len(idx) * q)] for q in (0.6, 0.7, 0.8)]
    i_ent = idx[idx < cortes[0] - H]
    i_val = idx[(idx >= cortes[0]) & (idx < cortes[1] - H)]
    i_com = idx[(idx >= cortes[1]) & (idx < cortes[2] - H)]
    i_exa = idx[idx >= cortes[2]]

    crudo = var.to_numpy(np.float64)
    media, desv = crudo[i_ent].mean(0), crudo[i_ent].std(0) + 1e-9
    X = np.nan_to_num(np.clip((crudo - media) / desv, -5, 5)).astype(np.float32)

    print(f"Datos: {len(df)} velas, {df['time'].iloc[0]} a {df['time'].iloc[-1]}")
    print("Entrenando machine learning (gradient boosting)...")
    ml = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=100,
        l2_regularization=5.0, early_stopping=False, random_state=a.semilla)
    ml.fit(X[i_ent], y[i_ent])
    print("Entrenando LSTM...")
    red = entrenar_lstm(X, y, i_ent, i_val, W, a.epocas, a.semilla)

    def puntajes(i):
        return np.c_[ml.decision_function(X[i]), predecir_lstm(red, X, i, W)]

    # El combinador tambien calibra la probabilidad final
    comb = LogisticRegression(C=1.0).fit(puntajes(i_com), y[i_com])
    s_exa, y_exa = puntajes(i_exa), y[i_exa]
    prob = comb.predict_proba(s_exa)[:, 1]

    acierto = (prob > 0.5) == y_exa
    tasa = acierto.mean()
    # Los resultados se solapan H velas: la muestra efectiva es menor
    margen = 1.96 * np.sqrt(tasa * (1 - tasa) / (len(y_exa) / H))
    base = max(y_exa.mean(), 1 - y_exa.mean())
    print(f"\n=== EXAMEN: {len(y_exa)} velas nunca vistas ===")
    print(f"Acierto combinado        {tasa:.1%}  (rango 95%: {tasa - margen:.1%} a {tasa + margen:.1%})")
    print(f"  solo machine learning  {((s_exa[:, 0] > 0) == y_exa).mean():.1%}")
    print(f"  solo LSTM              {((s_exa[:, 1] > 0) == y_exa).mean():.1%}")
    print(f"Referencia ingenua       {base:.1%}  (apostar siempre al lado mas frecuente)")
    print(f"AUC {roc_auc_score(y_exa, prob):.3f} (0.5 = azar)   "
          f"Brier {brier_score_loss(y_exa, prob):.4f} (0.25 = azar)")
    print("\nConfianza del modelo -> acierto real")
    conf = np.maximum(prob, 1 - prob)
    bandas = []
    for lo, hi in ((.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, 1.01)):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            bandas.append([lo, min(hi, 1), float(acierto[m].mean()), int(m.sum())])
            print(f"  {lo:.0%}-{min(hi, 1):.0%}:  {acierto[m].mean():.1%} en {m.sum()} velas")
    hay_ventaja = tasa - margen > base
    print("\nVEREDICTO:", "supera a la referencia en este examen (antes de costos)."
          if hay_ventaja else "NO hay ventaja demostrable. No te fies de la senal.")

    pd.DataFrame({"time": df["time"].iloc[i_exa].values, "close": df["close"].iloc[i_exa].values,
                  "prob_sube": prob.round(4), "subio": y_exa}).to_csv(a.salida, index=False)

    ult = len(df) - 1
    if ventana_ok.iloc[ult]:
        p_sube = comb.predict_proba(puntajes(np.array([ult])))[0, 1]
        print(f"\nULTIMA VELA {df['time'].iloc[ult]}  cierre {df['close'].iloc[ult]:.6g}")
        print(f"Proximas {H} velas:  SUBE {p_sube:.1%}  |  BAJA {1 - p_sube:.1%}")
        if a.panel:
            seg = (df["time"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
            q = i_exa[-1000:]
            minutos = int(round(seg.diff().median() / 60))
            escribir_panel(a.panel, {
                "nombre": {"senal": "Con patrón", "azar": "Puro azar"}.get(a.demo, "Mercado"),
                "mercado": a.binance.upper() if a.binance else
                           os.path.splitext(os.path.basename(a.csv))[0] if a.csv else "Mercado simulado",
                "intervalo": f"{minutos} min" if minutos < 60 else f"{minutos / 60:g} h",
                "simulado": bool(a.demo), "H": H, "p": float(p_sube),
                "cierre": float(df["close"].iloc[ult]), "t": float(seg.iloc[ult]),
                "acierto": float(tasa), "margen": float(margen), "base": float(base),
                "ml": float(((s_exa[:, 0] > 0) == y_exa).mean()),
                "lstm": float(((s_exa[:, 1] > 0) == y_exa).mean()),
                "ventaja": bool(hay_ventaja), "n": len(y_exa), "bandas": bandas,
                "flujo": {k: float(var[k].iloc[ult]) for k in ("delta", "cvd_5", "cvd_20", "absorcion")},
                "delta_real": "buy_volume" in df,
                "serie": {"t": seg.iloc[q].astype(int).tolist(),
                          "c": [float(f"{v:.7g}") for v in df["close"].iloc[q]],
                          "p": prob[-1000:].round(4).tolist(), "s": y_exa[-1000:].tolist()},
            }, estilo=a.estilo)
    elif a.panel:
        print("No se creo el panel: a la ultima vela le faltan datos.")
    print(f"Historial del examen guardado en {a.salida}")


# ---------------------------------------------------------------- plantilla del panel
PLANTILLA = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Cristal de dirección</title>
<meta name="claude:search" content="Panel futurista de un indicador de dirección del mercado con order flow, machine learning y red LSTM. Muestra la probabilidad de que el precio suba o baje, un cristal 3D que refracta la línea de precio, el acierto medido en el examen y el flujo de órdenes. Se elige entre tres muestras de diseño (cuarzo oscuro, tarjeta de vidrio clara y diamante azul), dos escenarios y el rango del gráfico.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Saira:wght@300;400;500;600&display=swap">
<style>
:root{color-scheme:dark;--bg:#071a24;--ink:#eefafc;--mut:#a3c3cc;--up:#1aa7b8;--dn:#e0607e;--ice:#c9f4fb;--on:#062029;--seg:#0c2733cc;--p1:#123a49;--p2:#0a222d;--he:radial-gradient(70% 80% at 72% 42%,#16566a,#0c3240 45%,#071a24 100%);
--line:color-mix(in srgb,var(--ink) 13%,transparent);--l0:color-mix(in srgb,var(--ink) 7%,transparent);--l2:color-mix(in srgb,var(--ink) 65%,transparent);--bri:#ffffff17;--bo1:#d9f9ff66;--bo2:#8fe3f04d}
:root[data-m=tarjeta]{color-scheme:light;--bg:#eaf6f9;--ink:#06262f;--mut:#41636d;--up:#008a9c;--dn:#cf3f66;--ice:#06303b;--on:#f2fcff;--seg:#ffffffb3;--p1:#fff;--p2:#f3fbfd;--he:linear-gradient(125deg,#fff 0 24%,#dff3f8 24.1% 58%,#c8eaf2 58.1%);--bri:#d3eef580;--bo1:#fff;--bo2:#7fc3d1}
:root[data-m=diamante]{--bg:#0a1a86;--ink:#f3f7ff;--mut:#b9c8ff;--up:#12a5b8;--dn:#e8607e;--ice:#e2f6ff;--on:#0a1a86;--seg:#0a1a86b3;--p1:#10229c;--p2:#0a1668;--he:radial-gradient(46% 62% at 50% 44%,#4d78ff,#1c3df0 55%,#1230d0 100%);--bo2:#8fb2ff66}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.5 Saira,"Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-x:clip}
h1,h2,p{margin:0}h2{font-weight:500;font-size:clamp(22px,2.6vw,30px);line-height:1.15;text-wrap:balance}
p{max-width:64ch}.mut{color:var(--mut)}small{font-size:14px}
.wrap{max-width:1240px;margin:auto;padding-inline:clamp(16px,4vw,48px)}
button{font:inherit;font-size:15px;color:var(--mut);background:none;border:0;min-height:44px;padding:0 16px;cursor:pointer}
button[aria-pressed=true]{color:var(--on);background:var(--ice)}
button:focus-visible,summary:focus-visible,svg:focus-visible{outline:2px solid var(--ice);outline-offset:2px}
.seg{display:inline-flex;border:1px solid var(--line);background:var(--seg);clip-path:polygon(10px 0,100% 0,100% calc(100% - 10px),calc(100% - 10px) 100%,0 100%,0 10px)}
/* placa de vidrio tallado: luz en el canto superior izquierdo, esquinas biseladas */
.vid{--k:22px;position:relative;padding:clamp(18px,2.6vw,32px);background:linear-gradient(135deg,var(--bo1),var(--l0) 22%,var(--l0) 70%,var(--bo2));clip-path:polygon(var(--k) 0,100% 0,100% calc(100% - var(--k)),calc(100% - var(--k)) 100%,0 100%,0 var(--k))}
.vid::before{content:"";position:absolute;inset:1px;z-index:-1;background:linear-gradient(118deg,var(--bri) 0 17%,transparent 17.2%),linear-gradient(118deg,transparent 62%,var(--bri) 62.2% 74%,transparent 74.2%),linear-gradient(160deg,var(--p1),var(--p2) 60%);clip-path:inherit}
.vid{isolation:isolate}
[data-m=tarjeta] .vid{clip-path:inset(0 round 24px)}[data-m=tarjeta] .vid::before{clip-path:inset(0 round 23px)}[data-m=tarjeta] .seg{clip-path:inset(0 round 22px);border-radius:22px}
[data-m=diamante] .vid{clip-path:polygon(var(--k) 0,calc(100% - var(--k)) 0,100% var(--k),100% 100%,0 100%,0 var(--k))}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head><body>

<style>
.hero{position:relative;background:var(--he);overflow:hidden}
.hero canvas{position:absolute;inset:0;width:100%;height:100%}
.hero .wrap{position:relative;min-height:min(760px,94vh);display:flex;flex-direction:column;justify-content:space-between;gap:28px;padding-block:24px 40px;pointer-events:none}
.hero .wrap>*{pointer-events:auto}
.top{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;justify-content:space-between}
h1{font-size:19px;font-weight:500}
.lect{width:min(42vw,500px)}.cifra.b{display:none}.mandos{display:flex;flex-wrap:wrap;gap:10px}
.dir{font-size:clamp(26px,3vw,34px);font-weight:500;line-height:1.1}
.num{font-size:clamp(84px,11.5vw,148px);font-weight:300;line-height:.98;letter-spacing:-.045em;margin-left:-.04em;white-space:nowrap}
.num span{font-size:.42em;letter-spacing:0;margin-left:.1em}
.duo{display:flex;gap:2px;height:14px;margin:22px 0 8px}
.duo i{display:block;transform:skewX(-24deg)}.duo i:first-child{background:var(--up)}.duo i:last-child{background:var(--dn)}
.duoL{display:flex;justify-content:space-between}
.ver{display:flex;gap:14px;align-items:flex-start;max-width:500px}
.ver svg{flex:none;width:26px;height:26px;margin-top:1px}.ver b{font-weight:600;display:block}
[data-m=tarjeta] :is(.lect,.ver){margin-left:auto;width:min(40vw,500px)}
[data-m=diamante] .lect{width:100%;display:grid;grid-template-columns:1fr 1fr;margin-top:auto}[data-m=diamante] .cifra.b{display:block;text-align:right}
[data-m=diamante] :is(.duo,.duoL){grid-column:1/-1}[data-m=diamante] .duoL{display:none}[data-m=diamante] .num{font-size:clamp(62px,9.5vw,124px)}[data-m=diamante] .duo{margin-top:clamp(20px,9vh,90px)}
@media(max-width:760px){.hero .wrap{min-height:0}.hero .lect,.hero .ver{width:100%!important}.hero .lect{margin-top:min(88vw,400px)!important}[data-m=diamante] .num{font-size:17vw}.hero .dir{font-size:min(6.2vw,26px)}[data-m=diamante] .duo{margin-top:22px}}
</style>
<header class="hero"><canvas id="gl" aria-hidden="true"></canvas><div class="wrap">
 <div class="top"><div><h1 id="mer"></h1><small class="mut" id="cuando"></small></div><div class="mandos"><div class="seg" id="mue" role="group" aria-label="Muestra de diseño"></div><div class="seg" id="esc" role="group" aria-label="Escenario"></div></div></div>
 <div class="lect" aria-live="polite"><div class="cifra"><div class="dir" id="dir"></div><div class="num" id="num"></div></div><div class="cifra b"><div class="dir">▼ Baja</div><div class="num" id="num2"></div></div>
  <div class="duo" id="duo"><i></i><i></i></div><div class="duoL"><span id="pu"></span><span id="pd"></span></div></div>
 <div class="ver" id="ver"></div>
</div></header>

<style>
main{padding-block:clamp(28px,4vw,56px);display:grid;gap:clamp(18px,2.2vw,28px)}
.cab{display:flex;flex-wrap:wrap;gap:14px 24px;justify-content:space-between;align-items:flex-end;margin-bottom:18px}
#gr{display:block;width:100%;height:430px;touch-action:pan-y}
#gr text{fill:var(--mut);font-size:13px}
.lee{display:flex;flex-wrap:wrap;gap:4px 24px;min-height:26px;margin-top:10px}
.lee b{font-weight:600}
</style>
<main class="wrap">
<section class="vid"><div class="cab"><div><h2>Precio y señal, vela por vela</h2><p class="mut">Solo velas del examen, que los modelos no vieron al entrenar.</p></div><div class="seg" id="ran" role="group" aria-label="Rango de velas"></div></div>
<svg id="gr" tabindex="0" role="img" aria-label="Precio de cierre y probabilidad de subida por vela. Usa las flechas para recorrerlo."></svg>
<div class="lee" id="lee" aria-live="polite"></div></section>

<style>
.dos{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:inherit}
.dos h2{margin-bottom:6px}
.gran{font-size:clamp(56px,7vw,84px);font-weight:300;line-height:1.05;letter-spacing:-.035em;margin-top:14px}
.reg{position:relative;height:64px;margin-top:12px}
.reg>*{position:absolute}.reg .r{left:0;right:0;top:20px;height:2px;background:var(--line)}
.reg .ic{top:15px;height:12px;background:var(--ice);opacity:.38}.reg .pt{top:10px;width:4px;height:22px;margin-left:-2px;background:var(--ice)}
.reg .ba{top:4px;width:2px;height:34px;margin-left:-1px;background:var(--ink)}.reg small{top:40px;white-space:nowrap}
.fil{display:grid;grid-template-columns:118px minmax(0,1fr) 112px;gap:14px;align-items:center;min-height:42px}
.fil+.fil{border-top:1px solid var(--line)}
.pis{position:relative;height:14px;background:var(--l0)}.pis i{position:absolute;top:0;bottom:0}.pis u{position:absolute;top:-5px;bottom:-5px;width:2px;margin-left:-1px;background:var(--l2)}
.fil>:last-child{text-align:right}.lis{margin-top:16px}
@media(max-width:480px){.fil{grid-template-columns:92px minmax(0,1fr) 84px;gap:10px}}
</style>
<div class="dos">
<section class="vid"><h2>Cuánto acierta de verdad</h2><p class="mut" id="exn"></p><div class="gran" id="ac"></div><div class="reg" id="reg"></div><div class="lis" id="mod"></div></section>
<section class="vid"><h2>Confianza frente a acierto real</h2><p class="mut">Cuando dice estar más seguro, ¿acierta más? La marca vertical es el 50 %.</p><div class="lis" id="ban"></div></section>
</div>
<section class="vid"><h2>Flujo de órdenes en la última vela</h2><p class="mut" id="fln"></p><div class="lis" id="flu"></div></section>

<style>
details{border-top:1px solid var(--line)}summary{cursor:pointer;min-height:52px;display:flex;align-items:center;font-size:17px}
table{width:100%;border-collapse:collapse;margin-bottom:16px}th,td{text-align:right;padding:8px 6px;border-bottom:1px solid var(--line);font-weight:400}th{color:var(--mut)}th:first-child,td:first-child{text-align:left}
@media(max-width:600px){table{font-size:13px}}
</style>
<div><details><summary>Ver las últimas 20 velas del examen en tabla</summary><table><thead><tr><th>Vela</th><th>Cierre</th><th>Prob. sube</th><th>Resultado</th></tr></thead><tbody id="tab"></tbody></table></details>
<p class="mut" style="border-top:1px solid var(--line);padding-top:16px;max-width:none"><small>Uso educativo. No es asesoría financiera ni ejecuta operaciones. El acierto no descuenta comisiones ni <i>spread</i>, y el rendimiento pasado no garantiza el futuro.</small></p></div>
</main>

<script type="application/json" id="datos">__DATOS__</script>
<script>{
const E=JSON.parse(document.getElementById('datos').textContent),$=i=>document.getElementById(i);
const MU={cuarzo:'Cuarzo',tarjeta:'Tarjeta',diamante:'Diamante'},has=()=>{const k=location.hash.slice(1);return MU[k]?k:'__ESTILO__'};
let D=E[0],N=300,sel=null,M=has();document.documentElement.dataset.m=M;
const es=(x,d=1)=>x.toLocaleString('es-CO',{minimumFractionDigits:d,maximumFractionDigits:d}),pc=(x,d=1)=>es(x*100,d)+' %';
const pr=x=>x.toLocaleString('es-CO',{maximumSignificantDigits:7,minimumFractionDigits:2});
const fe=t=>new Date(t*1000).toLocaleString('es-CO',{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'});
const esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt()+';');
const UP='var(--up)',DN='var(--dn)';

// ------------------------------------------------ textos y barras
function pinta(){
 const p=D.p,sube=p>=.5;
 $('mer').textContent=D.mercado+(D.intervalo?', velas de '+D.intervalo:'');
 $('cuando').textContent=(D.simulado?'Datos simulados. ':'')+'Última vela: '+fe(D.t)+', cierre '+pr(D.cierre)+'. Horizonte: '+D.H+' velas';
 const dia=M=='diamante';$('dir').textContent=dia?'▲ Sube':(sube?'Sube':'Baja')+' en las próximas '+D.H+' velas';$('num2').innerHTML=es((1-p)*100)+'<span>%</span>';
 $('num').innerHTML=es((dia?p:Math.max(p,1-p))*100)+'<span>%</span>';
 $('duo').children[0].style.width=p*100+'%';$('duo').children[1].style.width=(1-p)*100+'%';
 $('pu').textContent='▲ Sube '+pc(p);$('pd').textContent='▼ Baja '+pc(1-p);
 const q=Math.max(p,1-p),bd=D.bandas.find(b=>q>=b[0]&&q<(b[1]==1?1.01:b[1])),ojo=bd?' Con una confianza como la de ahora ('+Math.round(bd[0]*100)+' a '+Math.round(bd[1]*100)+' %) acertó '+pc(bd[2])+'.':'';
 $('ver').innerHTML=D.ventaja
 ?'<svg viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2l10 7-4 14H7L3 9z"/><path d="M8.500 13l3.500 3.500 6-7"/></svg><div><b>Cristal claro: el modelo supera a la referencia</b>Acertó '+pc(D.acierto)+' en el examen, antes de costos.'+ojo+'</div>'
 :'<svg viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2l10 7-4 14H7L3 9z"/><path d="M13 8v7M13 18v1.500"/></svg><div><b>Cristal opaco: sin ventaja demostrable</b>Acertó '+pc(D.acierto)+' en el examen. No te fíes de esta señal.</div>';
 $('exn').textContent=D.n.toLocaleString('es-CO')+' velas de examen. La banda es el rango probable al 95 %.';
 $('ac').textContent=pc(D.acierto);
 const a=D.acierto-D.margen,b=D.acierto+D.margen,lo=Math.min(.4,a-.02,D.base-.02),hi=Math.max(.7,b+.02,D.base+.02),X=v=>(v-lo)/(hi-lo)*100,bx=X(D.base);
 $('reg').innerHTML=`<i class="r"></i><i class="ic" style="left:${X(a)}%;width:${X(b)-X(a)}%"></i><i class="pt" style="left:${X(D.acierto)}%"></i><i class="ba" style="left:${bx}%"></i><small class="mut" style="left:${bx}%;transform:translateX(-${bx}%)">Referencia ingenua ${pc(D.base)}</small>`;
 const fila=(n,pis,v)=>`<div class="fil"><span>${n}</span><div class="pis">${pis}</div><span>${v}</span></div>`;
 $('mod').innerHTML=[['Combinado',D.acierto],['Gradient boosting',D.ml],['Red LSTM',D.lstm]].map(([n,v])=>fila(n,`<i style="left:0;width:${v*100}%;background:${UP}"></i><u style="left:50%"></u>`,pc(v))).join('');
 $('ban').innerHTML=D.bandas.map(([l,h,v,n])=>fila(`${Math.round(l*100)} a ${Math.round(h*100)} %`,`<i style="left:0;width:${v*100}%;background:${v>=.5?UP:DN}"></i><u style="left:50%"></u>`,`${pc(v)}<br><small class="mut">${n.toLocaleString('es-CO')} velas</small>`)).join('')+(D.bandas.length<2?'<p class="mut" style="margin-top:14px">El modelo nunca pasó del 55 % de confianza: no encontró nada en qué apoyarse.</p>':'');
 $('fln').textContent=D.delta_real?'Hacia la derecha dominan los compradores agresivos; hacia la izquierda, los vendedores.':'Delta aproximado con la forma de la vela: el archivo no trae volumen comprador real.';
 $('flu').innerHTML=[['Delta de la vela',D.flujo.delta],['CVD 5 velas',D.flujo.cvd_5],['CVD 20 velas',D.flujo.cvd_20],['Absorción',D.flujo.absorcion]].map(([n,v])=>{const w=Math.min(Math.abs(v),1)*50;return fila(n,`<i style="left:${v<0?50-w:50}%;width:${w}%;background:${v<0?DN:UP}"></i><u style="left:50%"></u>`,(v>0?'+':v<0?'−':'')+es(Math.abs(v),2))}).join('')+'<p class="mut" style="margin-top:14px">Absorción: diferencia entre el empuje de las órdenes y lo que el precio realmente se movió.</p>';
 const s=D.serie,k=s.t.length;
 $('tab').innerHTML=Array.from({length:Math.min(20,k)},(_,j)=>k-1-j).map(i=>`<tr><td>${fe(s.t[i])}</td><td>${pr(s.c[i])}</td><td>${pc(s.p[i])}</td><td>${s.s[i]?'▲ Subió':'▼ Bajó'}, ${(s.p[i]>.5)==!!s.s[i]?'acertó':'falló'}</td></tr>`).join('');
 sel=null;graf();textura();
}

// ------------------------------------------------ grafico
let G=null;
function graf(){
 const v=$('gr'),W=v.clientWidth,H=430;if(!W)return;
 const s=D.serie,n=Math.min(N,s.t.length),o=s.t.length-n,c=s.c.slice(o),p=s.p.slice(o),R=W<520?56:70,pw=W-R,h1=262,y2=302,h2=90,m=y2+h2/2;
 let lo=Math.min(...c),hi=Math.max(...c);const z=(hi-lo||1)*.07;lo-=z;hi+=z;
 const x=i=>(i+.5)*pw/n,y=q=>8+(hi-q)/(hi-lo)*(h1-8),mx=Math.max(.1,...p.map(q=>Math.abs(q-.5)));
 const d=c.map((q,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+y(q).toFixed(1)).join('');
 const bw=Math.max(pw/n-(pw/n>4?2:0),.8),camino=f=>p.map((q,i)=>f(q)?`M${(x(i)-bw/2).toFixed(1)} ${m}h${bw.toFixed(2)}V${(m-(q-.5)/mx*h2/2).toFixed(1)}h${(-bw).toFixed(2)}z`:'').join('');
 const g=[0,1,2,3].map(k=>lo+(hi-lo)*(k+.5)/4),dec=Math.max(0,Math.min(6,2-Math.floor(Math.log10(hi-lo))));
 v.innerHTML=`<defs><linearGradient id="ar" x1="0" y1="0" x2="0" y2="1"><stop stop-color="var(--up)" stop-opacity=".3"/><stop offset="1" stop-color="var(--up)" stop-opacity="0"/></linearGradient></defs>`
 +g.map(q=>`<path d="M0 ${y(q)}H${pw}" stroke="var(--line)"/><text x="${pw+8}" y="${y(q)+4}">${es(q,dec)}</text>`).join('')
 +`<path d="${d}L${x(n-1)} ${h1}L${x(0)} ${h1}z" fill="url(#ar)"/><path d="${d}" fill="none" stroke="var(--ice)" stroke-width="2" stroke-linejoin="round"/>`
 +`<text x="0" y="${y2-12}">Probabilidad de subida</text><path d="${camino(q=>q>=.5)}" fill="${UP}"/><path d="${camino(q=>q<.5)}" fill="${DN}"/><path d="M0 ${m}H${pw}" stroke="var(--l2)"/>`
 +`<text x="${pw+8}" y="${y2+9}">${es((.5+mx)*100,0)} %</text><text x="${pw+8}" y="${m+4}">50 %</text><text x="${pw+8}" y="${y2+h2}">${es((.5-mx)*100,0)} %</text>`
 +`<text x="0" y="422">${fe(s.t[o])}</text><text x="${pw}" y="422" text-anchor="end">${fe(s.t[o+n-1])}</text><g id="cur"></g>`;
 G={o,n,pw,x,y,c,p,h1,y2,h2};lee(sel);
}
function lee(i){
 if(!G)return;sel=i;const k=i==null?G.n-1:Math.max(0,Math.min(G.n-1,i)),j=G.o+k,s=D.serie;if(i!=null)sel=k;
 $('cur').innerHTML=i==null?'':`<path d="M${G.x(k)} 0V${G.y2+G.h2}" stroke="var(--l2)"/><circle cx="${G.x(k)}" cy="${G.y(G.c[k])}" r="5" fill="var(--ink)" stroke="var(--p2)" stroke-width="2"/>`;
 $('lee').innerHTML=`<span class="mut">${fe(s.t[j])}</span><span>Cierre <b>${pr(s.c[j])}</b></span><span>Prob. sube <b>${pc(s.p[j])}</b></span><span>${D.H} velas después <b>${s.s[j]?'▲ subió':'▼ bajó'}</b>, ${(s.p[j]>.5)==!!s.s[j]?'acertó':'falló'}</span>`;
}
$('gr').addEventListener('pointermove',e=>{if(G)lee(Math.floor((e.clientX-$('gr').getBoundingClientRect().left)/G.pw*G.n))});
$('gr').addEventListener('pointerleave',()=>lee(null));
$('gr').addEventListener('keydown',e=>{const d={ArrowLeft:-1,ArrowRight:1}[e.key];if(d&&G){e.preventDefault();lee((sel??G.n-1)+d)}});

// ------------------------------------------------ cristal (trazado de rayos en WebGL)
const F3={};
const cv=$('gl'),gl=cv.getContext('webgl',{antialias:false,alpha:true,premultipliedAlpha:true});
let U=null,giro=.5,incl=0,vp=.5,vc=1,visto=true,ult=0;
const quieto=matchMedia('(prefers-reduced-motion:reduce)');
const lin=document.createElement('canvas');lin.width=1024;lin.height=512;
{const r=[.02,-.05,.06,-.02,.04,-.06,.03],K=7,g=Math.PI/180;let pl;
 const pon=(a,e,d)=>pl.push(Math.cos(a)*Math.cos(e),Math.sin(e),Math.sin(a)*Math.cos(e),d),v=(x,y,z,d)=>{const l=Math.hypot(x,y,z);pl.push(x/l,y/l,z/l,d/l)};
 pl=F3.cuarzo=[];for(let i=0;i<K;i++){const a=i/K*6.2832+r[i]*2.5;pon(a,r[i]*.6,.60+r[i]);pon(a+.12,.60+r[i],.86+r[(i+2)%7]*.8);pon(a-.1,-.58+r[i],.84+r[(i+4)%7]*.7)}
 pl=F3.diamante=[];pon(0,90*g,.36);for(let i=0;i<8;i++)pon(i/8*6.2832,40*g,.95*Math.cos(40*g));for(let i=0;i<12;i++)pon(i/12*6.2832+.13,-43*g,.95*Math.cos(43*g)+.05);
 pl=F3.tarjeta=[];const A=.95,B=.6,C=.13,b=.085;for(const s of[1,-1]){v(s,0,0,A);v(0,s,0,B);v(0,0,s,C);for(const t of[1,-1]){v(s,t,0,A+B-.14);v(s,0,t,A+C-b);v(0,s,t,B+C-b)}}for(let i=0;i<3;i++)v(0,0,1,9)}
const NP=21;
const FS=`precision highp float;
uniform vec2 c;uniform float s,p,cl,ancho;uniform vec4 pl[${NP}];uniform mat3 M;uniform sampler2D tx;uniform vec2 borde;uniform float lz,te;
const vec3 UP=vec3(.08,.78,.88),DN=vec3(.98,.30,.46),ICE=vec3(.80,.97,1.);
vec3 fondo(vec3 o,vec3 d){if(d.z>-.05)return vec3(0.);vec3 q=o+d*((-1.9-o.z)/d.z);vec2 u=vec2((q.x+ancho*.5)/ancho,q.y/2.6+.5);if(u.x<0.||u.x>1.||u.y<0.||u.y>1.)return vec3(0.);float a=texture2D(tx,u).r;return lz>.5?vec3(-.95,-.75,-.68)*a:ICE*a*1.4;}
vec3 amb(vec3 o,vec3 d){float h=d.y+(p-.5)*2.2+.18*sin(d.x*3.+1.);vec3 t=mix(DN,UP,smoothstep(-.35,.35,h));
 if(lz>.2)t=t*1.5+vec3(.12,.16,.22);vec3 k=mix(lz>.2?vec3(.16,.34,1.05):vec3(.03,.15,.20),t,.24+.55*pow(abs(d.y),1.4));
 float a=atan(d.x,d.z);
 k+=ICE*1.7*smoothstep(.16,.10,abs(a-.75))*smoothstep(-.55,-.3,d.y)*smoothstep(.85,.6,d.y);
 k+=t*1.5*smoothstep(.30,.16,abs(a+1.15))*smoothstep(-.8,-.5,d.y);
 k+=ICE*.9*smoothstep(.10,.05,abs(a-2.5))+t*.9*smoothstep(.35,.1,abs(a+2.3));
 k+=ICE*1.5*smoothstep(.80,.92,d.y);
 float g=dot(k,vec3(.3,.55,.15));k=mix(vec3(g)*vec3(.82,.95,1.),k,.22+.78*cl);
 if(lz>.5){t=(t-vec3(.12,.16,.22))/1.5;k=vec3(.90,.97,.99)-(1.-t)*(.10+.55*smoothstep(.1,.9,abs(d.y))+.5*smoothstep(.45,.1,abs(a+1.15)))*(.3+.7*cl)+.25*smoothstep(.2,.1,abs(a-.75));}
 return k+fondo(o,d);}
#define CA (lz>.5?vec3(-.75,-.42,-.34):ICE)
float F(float x){return .045+.955*pow(1.-clamp(x,0.,1.),5.);}
float canto(vec3 q){float a=9.,b=9.;for(int i=0;i<${NP};i++){float e=pl[i].w-dot(pl[i].xyz,q);if(e<a){b=a;a=e;}else b=min(b,e);}return b;}
float sale(vec3 o,vec3 d,out vec3 n){float t=1e3;n=vec3(0.,1.,0.);for(int i=0;i<${NP};i++){float k=dot(pl[i].xyz,d);if(k>1e-4){float u=(pl[i].w-dot(pl[i].xyz,o))/k;if(u<t){t=u;n=pl[i].xyz;}}}return max(t,0.);}
vec3 dentro(vec3 o,vec3 d,vec3 n0,float ior,mat3 R,vec3 ce,float es){d=refract(d,n0,1./ior);vec3 col=vec3(0.),th=vec3(1.),n;
 for(int b=0;b<4;b++){float t=sale(o,d,n);o+=d*t;th*=exp(-t*mix(vec3(.30,.20,.17),lz>.5?vec3(.26,.06,.04):vec3(.28,.08,.06),cl));
  float e=canto(o);col+=th*CA*.5*smoothstep(.016,.004,e)*(b==0?1.:.35);
  vec3 r=refract(d,-n,ior);float f=1.;if(dot(r,r)>.01){f=F(dot(r,n));col+=th*(1.-f)*amb((o*R)*es+ce,r*R);}
  th*=f;d=reflect(d,-n);}
 return col+th*amb((o*R)*es+ce,d*R)*.6;}
vec4 gema(vec3 ro,vec3 rd,vec3 ce,float es,mat3 R,bool fina){
 vec3 q=ro-ce;float b=dot(q,rd);if(b*b-dot(q,q)+es*es*3.4<0.)return vec4(0.);
 vec3 o=R*q/es,d=R*rd;float a=-1e3,z=1e3;vec3 n=vec3(0.);
 for(int i=0;i<${NP};i++){float k=dot(pl[i].xyz,d),m=pl[i].w-dot(pl[i].xyz,o);float u=m/k;if(k<0.){if(u>a){a=u;n=pl[i].xyz;}}else z=min(z,u);}
 if(a>z||z<0.)return vec4(0.);
 vec3 h=o+d*a;float f=F(-dot(d,n));vec3 rf=amb((h*R)*es+ce,reflect(d,n)*R)*f*1.2,k;
 if(fina)k=vec3(dentro(h,d,n,1.36,R,ce,es).r,dentro(h,d,n,1.42,R,ce,es).g,dentro(h,d,n,1.49,R,ce,es).b);
 else k=dentro(h,d,n,1.42,R,ce,es);
 k=k*(1.-f)+rf;float e=canto(h);k+=CA*(.75*smoothstep(.014,.003,e)+.16*smoothstep(.07,.0,e));
 k=max(k,0.);k=mix(mix(k,vec3(.50,.62,.66)*(1.+.5*lz)*(.45+.4*n.y+.35*f),.62),k,cl);
 return vec4(k,clamp((z-a)*18.,0.,1.));}
mat3 gi(float a,float b){float x=cos(a),y=sin(a),u=cos(b),v=sin(b);return mat3(x,y,0.,-y,x,0.,0.,0.,1.)*mat3(u,0.,-v,0.,1.,0.,v,0.,u);}
uniform float an;
void main(){vec2 u=(gl_FragCoord.xy-c)/s;vec3 ro=vec3(0.,0.,5.2),rd=normalize(vec3(u,-2.9));
 vec3 k=fondo(ro,rd)*.62*smoothstep(borde.x,borde.x+.6,u.x)*(1.-smoothstep(borde.y-.6,borde.y,u.x));float al=lz>.5?-k.r:0.;if(lz>.5)k=vec3(.02,.2,.25)*al;
 float gl0=exp(-dot(u,u)*1.5);vec3 luz=mix(mix(DN,UP,smoothstep(.35,.65,p)),vec3(.5,.6,.65),1.-cl);k+=luz*gl0*(.22-.22*lz);
 vec4 g;
 g=gema(ro,rd,vec3(1.55,.98,-1.1),.24,gi(.5,an*1.3),false);k=mix(k,g.rgb*.75,g.a);al=max(al,g.a);
 g=gema(ro,rd,vec3(-1.22,-.92,-.8),.20,gi(-.6,-an*1.1),false);k=mix(k,g.rgb*.8,g.a);al=max(al,g.a);
 g=gema(ro,rd,vec3(0.),te,M,true);k=mix(k,g.rgb,g.a);al=max(al,g.a);
 g=gema(ro,rd,vec3(lz>.2&&lz<.5?.86:1.22,-.98,.75),lz>.2&&lz<.5?.2:.27,gi(.9,an*1.6+1.),false);k=mix(k,g.rgb,g.a);al=max(al,g.a);
 if(lz>.5){gl_FragColor=vec4(clamp(k,0.,1.)*(al>.999?1.:1.),al);return;}
 k=1.-exp(-k*1.35);float l=max(k.r,max(k.g,k.b));gl_FragColor=vec4(k,max(al,l*.9));}`;
if(gl){
 const sh=(t,f)=>{const o=gl.createShader(t);gl.shaderSource(o,f);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))console.warn(gl.getShaderInfoLog(o));return o};
 const P=gl.createProgram();gl.attachShader(P,sh(gl.VERTEX_SHADER,'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}'));gl.attachShader(P,sh(gl.FRAGMENT_SHADER,FS));gl.linkProgram(P);
 if(gl.getProgramParameter(P,gl.LINK_STATUS)){
  gl.useProgram(P);gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
  const a=gl.getAttribLocation(P,'a');gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,2,gl.FLOAT,false,0,0);
  U={};for(const k of['c','s','p','cl','ancho','M','borde','an','pl','lz','te'])U[k]=gl.getUniformLocation(P,k);
  
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,true);
  for(const[k,v]of[[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,k,v);
 }}
function textura(){ // la linea de precio real, que el cristal refracta
 if(!U)return;const x=lin.getContext('2d'),c=D.serie.c.slice(-160),lo=Math.min(...c),hi=Math.max(...c);
 x.fillStyle='#000';x.fillRect(0,0,1024,512);x.lineJoin='round';
 for(const[w,s]of[[26,'#0d0d0d'],[12,'#2a2a2a'],[4.500,'#fff']]){x.beginPath();c.forEach((q,i)=>x.lineTo(i/(c.length-1)*1024,440-(q-lo)/(hi-lo||1)*368));x.lineWidth=w;x.strokeStyle=s;x.stroke()}
 gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,lin);dib();
}
function dib(){
 if(!U)return;const w=cv.clientWidth,h=cv.clientHeight,r=Math.min(w>900?1.25:1.6,Math.max(1.25,devicePixelRatio||1)),W=Math.round(w*r),H=Math.round(h*r);
 if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H}
 const es1=w<=760,e=es1?Math.min(w*.88,400)*.47:Math.min(h*.43,w*.27),tj=M=='tarjeta',di=M=='diamante',cx=es1||di?w/2:tj?w*.285:w*.725,cy=es1?24+document.querySelector('.top').offsetHeight+Math.min(w*.88,400)*.52:di?h*.43:h*.49,gy=tj?-.35+Math.sin(giro)*.5:giro,b0=tj?.16:di?.42:.2;
 gl.viewport(0,0,W,H);gl.uniform2f(U.c,cx*r,H-cy*r);gl.uniform1f(U.s,e*r);gl.uniform1f(U.p,vp);gl.uniform1f(U.cl,vc);
 gl.uniform4fv(U.pl,F3[M]);gl.uniform1f(U.lz,tj?1:di?.4:0);gl.uniform1f(U.te,tj?1.62:di?1.36:1.1);gl.uniform1f(U.ancho,es1?5.400:7);
 const lt=document.querySelector('.lect').getBoundingClientRect(),hz=cv.getBoundingClientRect().left;
 gl.uniform2f(U.borde,es1||tj?-9:di?-1.25:(lt.right-hz-cx)/e,es1?9:tj?(lt.left-hz-cx)/e:di?1.05:9);gl.uniform1f(U.an,giro);
 const a=Math.cos(gy),b=Math.sin(gy),c=Math.cos(b0+incl),d=Math.sin(b0+incl),f=Math.cos(.17),g=Math.sin(.17);
 // M = giroY * inclinacionX * inclinacionZ (por columnas)
 const Y=[[a,0,b],[0,1,0],[-b,0,a]],X=[[1,0,0],[0,c,-d],[0,d,c]],Z=[[f,-g,0],[g,f,0],[0,0,1]],mu=(A,B)=>A.map(q=>[0,1,2].map(j=>q[0]*B[0][j]+q[1]*B[1][j]+q[2]*B[2][j])),R=mu(mu(Y,X),Z);
 gl.uniformMatrix3fv(U.M,false,[0,1,2].flatMap(j=>[R[0][j],R[1][j],R[2][j]]));gl.drawArrays(gl.TRIANGLES,0,3);
}
function paso(t){
 requestAnimationFrame(paso);if(!visto||document.hidden||t-ult<30)return;
 const dt=Math.min(.1,(t-ult)/1000),mv=Math.abs(vp-D.p)+Math.abs(vc-(D.ventaja?1:0));ult=t;
 if(quieto.matches){if(mv<.001)return;vp=D.p;vc=D.ventaja?1:0;return dib()}
 vp+=(D.p-vp)*Math.min(1,dt*3);vc+=((D.ventaja?1:0)-vc)*Math.min(1,dt*3);if(!tira)giro+=dt*.22;dib();
}
let tira=null;
cv.style.cursor='grab';cv.style.touchAction='pan-y';
cv.addEventListener('pointerdown',e=>{tira=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)});
cv.addEventListener('pointermove',e=>{if(!tira)return;giro+=(e.clientX-tira[0])*.008;incl=Math.max(-.6,Math.min(.6,incl+(e.clientY-tira[1])*.005));tira=[e.clientX,e.clientY];if(quieto.matches)dib()});
for(const k of['pointerup','pointercancel'])cv.addEventListener(k,()=>tira=null);
const io=new IntersectionObserver(e=>visto=e[0].isIntersecting);io.observe(cv);
const ro=new ResizeObserver(()=>{graf();dib()});ro.observe($('gr'));ro.observe(cv);

// ------------------------------------------------ controles
const grupo=(id,ops,act,f)=>{const b=$(id);b.innerHTML=ops.map(([v,t])=>`<button type="button" data-v="${v}" aria-pressed="${v==act}">${esc(t)}</button>`).join('');b.onclick=e=>{const q=e.target.closest('button');if(!q)return;for(const o of b.children)o.setAttribute('aria-pressed',o===q);f(+q.dataset.v)}};
if(E.length>1)grupo('esc',E.map((e,i)=>[i,e.nombre]),0,i=>{D=E[i];pinta()});else $('esc').remove();
const ks=Object.keys(MU),pon=()=>{document.documentElement.dataset.m=M;grupo('mue',ks.map((k,i)=>[i,MU[k]]),ks.indexOf(M),i=>{M=ks[i];try{history.replaceState(null,'','#'+M)}catch{}document.documentElement.dataset.m=M;pinta()})};pon();
addEventListener('hashchange',()=>{M=has();pon();pinta()});
grupo('ran',[[100,'100'],[300,'300'],[1000,'1.000 velas']],N,n=>{N=n;sel=null;graf()});
vp=D.p;vc=D.ventaja?1:0;pinta();requestAnimationFrame(paso);
}</script></body></html>
"""


if __name__ == "__main__":
    main()
