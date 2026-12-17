"""
Indicador de direccion para MetaTrader 5, version 2: order flow + ML + LSTM.

1. Compara temporalidades y horizontes con una parte del historial.
2. Confirma la mejor opcion UNA sola vez con otra parte que nadie ha visto.
3. Se queda en marcha: da senal solo si hay algo claro y lleva un registro en vivo.

Uso (Windows, con MetaTrader 5 abierto y tu cuenta conectada):
  python indicador_lstm.py --mt5 ORO NASDAQ
  python indicador_lstm.py --mt5 ORO NASDAQ --comparar     (repite la comparacion)

Otras fuentes:
  python indicador_lstm.py --csv mis_datos.csv
  python indicador_lstm.py --demo senal     (simulado, con patron escondido)
  python indicador_lstm.py --demo azar      (simulado, sin patron)

Solo LEE precios: no abre, modifica ni cierra operaciones.
Uso educativo. No es asesoria financiera.
"""
import argparse
import json
import os
import re
import time
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn

BAJA, NADA, SUBE = 0, 1, 2
CARPETA = Path(__file__).resolve().parent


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
CALENTAMIENTO = 450  # velas previas que necesitan las variables mas largas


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
    # Order flow
    x["delta"] = delta / v.replace(0, np.nan)
    for k in (5, 20):
        suma_v = v.rolling(k).sum().replace(0, np.nan)
        x[f"cvd_{k}"] = delta.rolling(k).sum() / suma_v
        x[f"dist_vwap_{k}"] = (c - (c * v).rolling(k).sum() / suma_v) / atr
    # Precio y tendencia de temporalidades mayores
    for k in (1, 5, 20, 80, 320):
        x[f"ret_{k}"] = np.log(c).diff(k) / (sigma * np.sqrt(k))
    for k in (20, 96):
        techo, suelo = df["high"].rolling(k).max(), df["low"].rolling(k).min()
        x[f"posicion_{k}"] = (c - suelo) / (techo - suelo).replace(0, np.nan) - 0.5
    x["absorcion"] = x["cvd_5"] - np.tanh(x["ret_5"])
    x["volumen"] = np.log(v.replace(0, np.nan) / v.rolling(50).mean())
    x["cuerpo"] = ((c - df["open"]) / rango).fillna(0)
    x["volatilidad"] = np.log(sigma / sigma.rolling(200).mean())
    # Sesiones, en hora de Nueva York
    hora = df["hora_ny"] if "hora_ny" in df else df["time"].dt.hour + df["time"].dt.minute / 60
    x["hora_sen"], x["hora_cos"] = np.sin(hora * np.pi / 12), np.cos(hora * np.pi / 12)
    x["londres"] = ((hora >= 3) & (hora < 8)).astype(float)
    x["cruce"] = ((hora >= 8) & (hora < 12)).astype(float)
    x["nueva_york"] = ((hora >= 12) & (hora < 17)).astype(float)
    # Dolar: euro y yen
    for col in [q for q in df if q.startswith("ref_")]:
        r = np.log(df[col]).diff()
        sr = r.rolling(50).std().replace(0, np.nan)
        for k in (1, 5, 20):
            x[f"{col}_{k}"] = np.log(df[col]).diff(k) / (sr * np.sqrt(k))
        x[f"{col}_corr"] = ret.rolling(50).corr(r)
    return x.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- LSTM
class RedLSTM(nn.Module):
    def __init__(self, n_var, oculto=32):
        super().__init__()
        self.lstm = nn.LSTM(n_var, oculto, batch_first=True)
        self.salida = nn.Sequential(nn.Dropout(0.3), nn.Linear(oculto, 3))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.salida(h[:, -1])


def lotes(X, idx, ventana, tam=512):
    for i in range(0, len(idx), tam):
        b = idx[i:i + tam]
        yield b, torch.from_numpy(X[b[:, None] + np.arange(-ventana + 1, 1)])


def predecir_lstm(red, X, idx, ventana):
    red.eval()
    with torch.no_grad():
        return np.concatenate([torch.log_softmax(red(x), 1).numpy() for _, x in lotes(X, idx, ventana)])


def entrenar_lstm(X, y, i_ent, i_val, ventana, epocas, semilla):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    red = RedLSTM(X.shape[1])
    opt = torch.optim.AdamW(red.parameters(), lr=1e-3, weight_decay=1e-3)
    perdida = nn.CrossEntropyLoss()
    y_val = torch.from_numpy(y[i_val])
    mejor, pesos, espera = np.inf, None, 0
    for ep in range(epocas):
        red.train()
        for b, x in lotes(X, rng.permutation(i_ent), ventana, 256):
            opt.zero_grad()
            perdida(red(x), torch.from_numpy(y[b])).backward()
            nn.utils.clip_grad_norm_(red.parameters(), 1.0)
            opt.step()
        val = nn.functional.nll_loss(torch.from_numpy(predecir_lstm(red, X, i_val, ventana)), y_val).item()
        if val < mejor - 1e-5:
            mejor, espera = val, 0
            pesos = {k: t.clone() for k, t in red.state_dict().items()}
        else:
            espera += 1
            if espera >= 4:
                break
    if pesos is None:
        raise ValueError("La LSTM no pudo entrenar: revisa los datos.")
    red.load_state_dict(pesos)
    return red


# ---------------------------------------------------------------- modelo
class Datos:
    """Variables, resultado futuro y costo de cada vela para un horizonte."""

    def __init__(self, df, H, W):
        self.df, self.H = df, H
        var = crear_variables(df)
        self.var, self.crudo = var, var.to_numpy(np.float64)
        ok = var.notna().all(axis=1).rolling(W).sum().eq(W)
        c = df["close"]
        self.mov = (c.shift(-H) - c).to_numpy()
        self.spread = df["spread"].to_numpy() if "spread" in df else np.zeros(len(df))
        # Movimiento tipico a H velas: sirve para comparar temporalidades entre si
        self.tipico = (c * np.log(c).diff().rolling(50).std() * np.sqrt(H)).to_numpy()
        # Solo cuenta como subida o bajada lo que supera con holgura el costo y el ruido
        minimo = np.maximum(1.5 * self.spread, 0.4 * self.tipico)
        self.clase = np.where(self.mov > minimo, SUBE, np.where(self.mov < -minimo, BAJA, NADA))
        self.ultima_ok = bool(ok.iloc[-1])
        self.idx = np.flatnonzero(ok & np.isfinite(self.mov) & (self.tipico > 0))

    def bloques(self, *cortes):
        """Tramos cronologicos, con H velas de separacion para que nada se filtre."""
        n = len(self.idx)
        limites = [0, *(self.idx[int(n * q)] for q in cortes), self.idx[-1] + 1 + self.H]
        return [self.idx[(self.idx >= a) & (self.idx < b - self.H)] for a, b in zip(limites, limites[1:])]


class Modelo:
    """Gradient boosting + LSTM, unidos por una regresion que calibra las probabilidades."""

    def __init__(self, d, i_ent, i_val, i_com, a):
        self.W = a.ventana
        self.media, self.desv = d.crudo[i_ent].mean(0), d.crudo[i_ent].std(0) + 1e-9
        X, y = self._normalizar(d.crudo), d.clase
        if len(np.unique(y[i_ent])) < 3 or len(np.unique(y[i_com])) < 3:
            raise ValueError("el precio casi no se mueve en este historial")
        self.ml = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=100,
            l2_regularization=5.0, early_stopping=False, random_state=a.semilla).fit(X[i_ent], y[i_ent])
        self.red = entrenar_lstm(X, y, i_ent, i_val, self.W, a.epocas, a.semilla)
        self.comb = LogisticRegression(max_iter=1000).fit(self._partes(X, i_com), y[i_com])

    def _normalizar(self, crudo):
        return np.nan_to_num(np.clip((crudo - self.media) / self.desv, -5, 5)).astype(np.float32)

    def _partes(self, X, i):
        return np.c_[np.log(self.ml.predict_proba(X[i]) + 1e-6), predecir_lstm(self.red, X, i, self.W)]

    def predecir(self, d, i):
        """Probabilidades [baja, nada, sube] de cada vela pedida."""
        return self.comb.predict_proba(self._partes(self._normalizar(d.crudo), i))


def inclinacion(prob):
    return prob[:, SUBE] - prob[:, BAJA]


def simular(d, i, s, umbral):
    """Una operacion a la vez: entra si la inclinacion supera el umbral y sale H velas despues."""
    libre, filas = -1, []
    for j, k in enumerate(i):
        if k >= libre and abs(s[j]) >= umbral:
            neto = np.sign(s[j]) * d.mov[k] - d.spread[k]
            filas.append((neto, neto / d.tipico[k]))
            libre = k + d.H
    return np.array(filas).reshape(-1, 2)


def resumir(ops):
    """Resultado medio tras el spread. 'r' va en fraccion del movimiento tipico."""
    n = len(ops)
    if n < 2:
        return {"n": n, "r": 0.0, "margen": 9.0, "neto": 0.0, "ganadoras": 0.0, "t": -9.0}
    r, error = ops[:, 1].mean(), ops[:, 1].std(ddof=1) / np.sqrt(n) + 1e-12
    return {"n": n, "r": float(r), "margen": float(1.96 * error), "neto": float(ops[:, 0].mean()),
            "ganadoras": float((ops[:, 0] > 0).mean()), "t": float(r / error)}


# ---------------------------------------------------------------- comparador
FILTROS = (0.5, 0.7, 0.85)  # que parte de las velas, las menos claras, se descarta
MIN_OPS = 40


def comparar(proveedor, intervalos, a):
    """Elige con el tramo de seleccion y confirma una sola vez con el tramo final."""
    tabla, mejor = [], None
    print(f"  {'Velas':<6}{'Horizonte':>10}{'Senales':>9}{'Ganadoras':>11}{'Resultado':>11}   (tramo de seleccion)")
    for iv in intervalos:
        try:
            df, origen = proveedor(iv)
        except ValueError as err:
            print(f"  {iv:<6} {err}")
            continue
        for H in a.horizontes:
            d = Datos(df, H, a.ventana)
            if len(d.idx) < 4000:
                print(f"  {iv:<6}{H:>10}   solo {len(d.idx)} velas utiles, se omite")
                continue
            ent, val, com, sel, fin = d.bloques(0.5, 0.6, 0.7, 0.85)
            try:
                m = Modelo(d, ent, val, com, a)
            except ValueError as err:
                print(f"  {iv:<6}{H:>10}   {err}")
                continue
            s_com, s_sel = np.abs(inclinacion(m.predecir(d, com))), inclinacion(m.predecir(d, sel))
            opciones = []
            for q in FILTROS:
                umbral = float(np.quantile(s_com, q))
                opciones.append((resumir(simular(d, sel, s_sel, umbral)), q, umbral))
            validas = [o for o in opciones if o[0]["n"] >= MIN_OPS] or opciones[:1]
            res, q, umbral = max(validas, key=lambda o: o[0]["t"])
            print(f"  {iv:<6}{H:>10}{res['n']:>9}{res['ganadoras']:>11.1%}{res['r']:>+11.1%}")
            tabla.append({"intervalo": iv, "H": H, "n": res["n"], "r": res["r"], "ganadoras": res["ganadoras"]})
            if res["n"] >= MIN_OPS and (mejor is None or res["t"] > mejor["t"]):
                mejor = {"t": res["t"], "d": d, "m": m, "fin": fin, "q": q, "umbral": umbral,
                         "intervalo": iv, "H": H, "origen": origen}
    if mejor is None:
        raise ValueError("no hay historial suficiente para comparar.")

    d, fin = mejor["d"], mejor["fin"]
    s = inclinacion(mejor["m"].predecir(d, fin))
    final = resumir(simular(d, fin, s, mejor["umbral"]))
    ventaja = final["n"] >= MIN_OPS and final["r"] - final["margen"] > 0
    q = fin[-1000:]
    cfg = {"intervalo": mejor["intervalo"], "H": mejor["H"], "filtro": mejor["q"], "origen": mejor["origen"],
           "umbral_prueba": mejor["umbral"], "ventaja": bool(ventaja), "final": final, "tabla": tabla,
           "con_spread": "spread" in d.df, "desde": f"{d.df['time'].iloc[fin[0]]:%Y-%m-%d}",
           "hasta": f"{d.df['time'].iloc[fin[-1]]:%Y-%m-%d}", "fecha": time.strftime("%Y-%m-%d"),
           "serie": {"t": epoca(d.df["time"].iloc[q]).astype(int).tolist(),
                     "c": [float(f"{v:.7g}") for v in d.df["close"].iloc[q]],
                     "i": s[-1000:].round(4).tolist(), "m": [float(f"{v:.5g}") for v in d.mov[q]]}}
    print(f"  Elegida: velas de {cfg['intervalo']}, horizonte de {cfg['H']} velas")
    print(f"\n=== PRUEBA FINAL, {cfg['desde']} a {cfg['hasta']}: datos que no influyeron en nada ===")
    print(f"Senales                  {final['n']}")
    print(f"Ganadoras tras spread    {final['ganadoras']:.1%}")
    print(f"Resultado medio          {final['r']:+.1%} de un movimiento tipico "
          f"(rango 95%: {final['r'] - final['margen']:+.1%} a {final['r'] + final['margen']:+.1%})")
    print(f"                         {final['neto']:+.3f} en precio por senal")
    print("VEREDICTO:", "ventaja en la prueba final. Confirmala en demo con el registro en vivo." if ventaja
          else "SIN ventaja demostrable. La tarjeta no dara senales.")
    return cfg


class Produccion:
    """Modelo en uso: misma configuracion, reentrenado con todo el historial."""

    def __init__(self, df, cfg, a):
        d = Datos(df, cfg["H"], a.ventana)
        ent, val, com = d.bloques(0.8, 0.9)
        self.cfg, self.a, self.modelo = cfg, a, Modelo(d, ent, val, com, a)
        self.umbral = float(np.quantile(np.abs(inclinacion(self.modelo.predecir(d, com))), cfg["filtro"]))

    def escena(self, df):
        d = Datos(df, self.cfg["H"], self.a.ventana)
        if not d.ultima_ok:
            raise ValueError("a las ultimas velas les faltan datos.")
        baja, nada, sube = self.modelo.predecir(d, np.array([len(df) - 1]))[0]
        inc = sube - baja
        idea = int(np.sign(inc)) if abs(inc) >= self.umbral else 0
        return {"H": self.cfg["H"], "intervalo": self.cfg["intervalo"], "sube": float(sube), "baja": float(baja),
                "nada": float(nada), "idea": idea, "senal": idea if self.cfg["ventaja"] else 0,
                "cierre": float(df["close"].iloc[-1]), "t": float(epoca(df["time"].iloc[-1:]).iloc[0]),
                "spread": float(d.spread[-1]), "vivo": False, "simulado": False, "registro": None,
                "flujo": {k: float(d.var[k].iloc[-1]) for k in ("delta", "cvd_5", "cvd_20", "absorcion")},
                "delta": self.cfg["origen"],
                **{k: self.cfg[k] for k in ("ventaja", "final", "tabla", "serie", "umbral_prueba", "con_spread",
                                            "desde", "hasta")}}


def epoca(tiempos):
    return (tiempos - pd.Timestamp(0, tz="UTC")).dt.total_seconds()


# ---------------------------------------------------------------- registro en vivo
class Registro:
    """Anota cada idea del modelo al nacer y su resultado H velas despues. No opera."""

    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self.filas = json.loads(self.ruta.read_text(encoding="utf-8")) if self.ruta.exists() else []

    def actualizar(self, df, e, anotar):
        t = epoca(df["time"]).astype("int64").to_numpy()
        c = df["close"].to_numpy()
        for f in self.filas:
            if f["neto"] is None:
                k = int(np.searchsorted(t, f["t"]))
                if f["intervalo"] != e["intervalo"] or (k == 0 and t[0] > f["t"]):
                    f["neto"] = "sin dato"  # estuvo apagado demasiado tiempo
                elif k + f["H"] < len(t):
                    f["neto"] = round(f["dir"] * (float(c[k + f["H"]]) - f["entrada"]) - f["spread"], 6)
        if anotar and e["idea"] and all(f["neto"] is not None for f in self.filas):
            self.filas.append({"t": int(e["t"]), "intervalo": e["intervalo"], "H": e["H"], "dir": e["idea"],
                               "entrada": e["cierre"], "spread": e["spread"], "neto": None})
        escribir_seguro(self.ruta, json.dumps(self.filas, indent=0))
        netos = [f["neto"] for f in self.filas if isinstance(f["neto"], (int, float))]
        return {"n": len(netos), "ganadoras": float(np.mean([x > 0 for x in netos])) if netos else 0.0,
                "neto": float(np.mean(netos)) if netos else 0.0}


# ---------------------------------------------------------------- MetaTrader 5
ALIAS = {
    "ORO": ["XAUUSD", "GOLD"],
    "NASDAQ": ["USTEC", "NAS100", "US100", "USTECH", "NDX100", "NQ100", "NDX"],
}
INTERVALOS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}


MINIMO = 5000  # velas necesarias para entrenar y examinar


def candidatos(pedido, simbolos):
    """Nombres posibles en el broker, del mejor al peor: XAUUSD, XAUUSDm, GOLD, USTEC, NAS100.cash..."""
    orden = []

    def sumar(filtro):
        hallados = [s.name for s in simbolos if filtro(s)]
        orden.extend(n for n in sorted(hallados, key=len) if n not in orden)

    clave = pedido.upper()
    alias = ALIAS.get(clave, [])
    # Con ORO y NASDAQ mandan los alias: "ORO" tambien puede ser el ticker de una accion
    for a in alias:
        sumar(lambda s: s.name.upper().startswith(a))
    for a in alias:
        sumar(lambda s: a in s.name.upper())
    if clave == "ORO":
        oro = {s.name for s in simbolos if getattr(s, "currency_base", "") == "XAU"
               and getattr(s, "currency_profit", "") == "USD"}
        orden.sort(key=lambda n: n not in oro)
    sumar(lambda s: s.name.upper() == clave)
    if not alias:
        sumar(lambda s: s.name.upper().startswith(clave))
    return orden


def elegir_simbolo(mt5, pedido, simbolos, marco):
    """Primer candidato con historial suficiente. Devuelve (nombre, velas) o (None, 0)."""
    mejor = (None, 0)
    for nombre in candidatos(pedido, simbolos)[:8]:
        if not mt5.symbol_select(nombre, True):
            continue
        n = 0
        for intento in range(6):  # al principio MT5 entrega pocas velas mientras descarga
            filas = mt5.copy_rates_from_pos(nombre, marco, 1, MINIMO)
            n = max(n, 0 if filas is None else len(filas))
            if n >= MINIMO:
                return nombre, n
            time.sleep(1)
        print(f"  {nombre}: solo {n} velas de historial, pruebo otro nombre.")
        if n > mejor[1]:
            mejor = (nombre, n)
    return mejor


def leer_velas(mt5, simbolo, marco, cuantas, desde=1, bloque=20000):
    """Velas cerradas (la 0 sigue en formacion). Pide por bloques hasta donde haya historial."""
    partes, pos = [], desde
    while cuantas > 0:
        n = min(bloque, cuantas)
        filas = None
        for intento in range(4 if not partes else 2):  # MT5 descarga historial en segundo plano
            filas = mt5.copy_rates_from_pos(simbolo, marco, pos, n)
            if filas is not None and len(filas):
                break
            time.sleep(1)
        if filas is None or not len(filas):
            if n > 1000:
                bloque = n // 2
                continue
            break
        partes.insert(0, pd.DataFrame(filas))
        pos, cuantas = pos + len(filas), cuantas - len(filas)
        if len(filas) < n:
            break
    if not partes:
        raise ValueError(f"MT5 no entrego velas de {simbolo}: {mt5.last_error()}")
    return pd.concat(partes).drop_duplicates("time").sort_values("time").reset_index(drop=True)


MENORES = {"5m": ["1m"], "15m": ["1m", "5m"], "30m": ["1m", "5m", "15m"], "1h": ["5m", "15m"],
           "4h": ["15m", "30m", "1h"], "1d": ["1h", "4h"]}


def marco_mt5(mt5, intervalo):
    return getattr(mt5, "TIMEFRAME_" + intervalo[-1].upper() + intervalo[:-1])


def desfase_ny(mt5, simbolo):
    """Horas entre el servidor del broker y Nueva York. Lo habitual es 7."""
    tick = mt5.symbol_info_tick(simbolo)
    if tick is not None:
        ny = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
        dif = (pd.Timestamp(tick.time, unit="s") - ny).total_seconds() / 3600
        if abs(dif - round(dif)) < 0.1 and -5 <= dif <= 14:  # precio reciente
            return round(dif)
    return 7


def delta_menor(mt5, simbolo, intervalo, tiempos, cuantas, origen):
    """Estima compras menos ventas con velas mas cortas. Usa las mas finas que cubran el historial."""
    seg = INTERVALOS[intervalo]
    for menor in ([origen] if origen else MENORES.get(intervalo, [])):
        faltan = cuantas * seg // INTERVALOS[menor]
        marco = marco_mt5(mt5, menor)
        if not origen:
            lejos = mt5.copy_rates_from_pos(simbolo, marco, int(faltan * 0.85), 10)
            if lejos is None or not len(lejos):
                continue
        try:
            m = leer_velas(mt5, simbolo, marco, faltan, desde=0)
        except ValueError:
            continue
        rango = (m["high"] - m["low"]).replace(0, np.nan)
        g = pd.DataFrame({"t": m["time"] - m["time"] % seg, "v": m["tick_volume"].astype(float)})
        g["d"] = g["v"] * ((2 * m["close"] - m["high"] - m["low"]) / rango).fillna(0)
        g = g.groupby("t").sum()
        razon = tiempos.map(g["d"] / g["v"].replace(0, np.nan))
        if origen or razon.notna().mean() > 0.97:
            return razon, menor
    return None, "vela"


def datos_mt5(mt5, simbolo, intervalo, cuantas, ny, refs, origen=None):
    """Velas cerradas con spread, hora de Nueva York, delta estimado y referencias del dolar."""
    marco = marco_mt5(mt5, intervalo)
    d = leer_velas(mt5, simbolo, marco, cuantas)
    df = d[["open", "high", "low", "close"]].astype(float)
    vol = d["real_volume"] if (d["real_volume"] > 0).all() else d["tick_volume"]
    df["volume"] = vol.astype(float)
    sp = d["spread"].astype(float)
    if (sp > 0).any():
        sp = sp.where(sp > 0, sp[sp > 0].median())  # algunas velas guardan spread 0
    df["spread"] = sp * mt5.symbol_info(simbolo).point
    df.insert(0, "time", pd.to_datetime(d["time"], unit="s", utc=True))  # hora del servidor
    df["hora_ny"] = (d["time"] / 3600 - ny) % 24
    if origen != "vela":
        razon, origen = delta_menor(mt5, simbolo, intervalo, d["time"], cuantas, origen)
        if razon is not None:
            rv = (df["high"] - df["low"]).replace(0, np.nan)
            aprox = ((2 * df["close"] - df["high"] - df["low"]) / rv).fillna(0)
            df["buy_volume"] = df["volume"] * (1 + razon.fillna(aprox)) / 2
    for nombre, ref in refs.items():
        # La vela 0 de la referencia ya cerro si su hora no pasa de la ultima cerrada aqui
        q = leer_velas(mt5, ref, marco, cuantas + 50, desde=0)
        serie = pd.Series(q["close"].to_numpy(float), index=q["time"].to_numpy())
        serie = serie[serie.index <= d["time"].iloc[-1]]
        pos = np.searchsorted(serie.index, d["time"], side="right") - 1
        valor = np.where(pos >= 0, serie.to_numpy()[np.maximum(pos, 0)], np.nan)
        df["ref_" + nombre] = valor
    return df, origen


def escribir_seguro(ruta, texto):
    """Reemplaza el archivo de una vez, para que MT5 o el navegador no lean la mitad."""
    ruta = Path(ruta)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(texto, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, ruta)
            return True
        except PermissionError:  # alguien lo esta leyendo en este instante
            time.sleep(0.1)
    print(f"  No se pudo actualizar {ruta}; se reintenta en la proxima vela.")
    return False


def escribir_senal(carpeta, simbolo, e):
    """Archivo que lee el indicador CristalLSTM dentro de MT5."""
    iv, r = e["intervalo"], e["registro"] or {"n": 0, "ganadoras": 0}
    campos = {"version": 2, "vela": int(e["t"]), "marco": iv[-1].upper() + iv[:-1], "horizonte": e["H"],
              "senal": e["senal"], "idea": e["idea"], "sube": round(e["sube"], 4), "baja": round(e["baja"], 4),
              "nada": round(e["nada"], 4), "ventaja": int(e["ventaja"]),
              "ganadoras": round(e["final"]["ganadoras"], 4), "resultado": round(e["final"]["r"], 4),
              "vivo_n": r["n"], "vivo_ganadoras": round(r["ganadoras"], 4)}
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    nombre = "cristal_" + limpio(simbolo) + ".txt"
    escribir_seguro(Path(carpeta) / nombre, "".join(f"{k}={v}\n" for k, v in campos.items()))


def limpio(simbolo):
    return re.sub(r"[^A-Za-z0-9]", "_", simbolo)


def escribir_panel(ruta, escenas):
    plantilla = (CARPETA / "plantilla.html").read_text(encoding="utf-8")
    datos = json.dumps(escenas, ensure_ascii=False).replace("<", "\\u003c")
    return escribir_seguro(ruta, plantilla.replace("__DATOS__", datos))


# ---------------------------------------------------------------- modos de uso
def modo_mt5(a):
    try:
        import MetaTrader5 as mt5
    except ImportError:
        raise SystemExit("Falta la libreria de MT5 (solo Windows): pip install MetaTrader5")
    if not mt5.initialize():
        raise SystemExit(f"No pude conectar con MetaTrader 5. Abre el terminal e inicia sesion. {mt5.last_error()}")
    try:
        simbolos = mt5.symbols_get() or []
        base = marco_mt5(mt5, a.intervalos[0])
        mercados = []
        for pedido in a.mt5:
            simbolo, n = elegir_simbolo(mt5, pedido, simbolos, base)
            if simbolo is None:
                print(f"AVISO: no encontre {pedido}. Mira el nombre exacto en Observacion del mercado.")
                continue
            print(f"{pedido} -> {simbolo}")
            if n < MINIMO:
                print(f"AVISO: {simbolo} tiene poco historial ({n} velas). Abre su grafico en MT5 y "
                      "pulsa Inicio para descargar mas, o indica otro nombre con --mt5.")
            mercados.append({"pedido": pedido, "simbolo": simbolo, "ultima": None, "entrenado": 0.0,
                             "pausa": 0.0, "modelo": None, "escena": None,
                             "registro": Registro(a.datos / f"registro_{limpio(simbolo)}.json")})
        if not mercados:
            raise SystemExit("Ningun simbolo disponible.")
        refs = {}
        for nombre in ("EURUSD", "USDJPY"):
            ref, n = elegir_simbolo(mt5, nombre, simbolos, base)
            if n >= MINIMO:
                refs[nombre] = ref
        print("Referencias del dolar:", ", ".join(refs.values()) or "ninguna disponible")
        ny = desfase_ny(mt5, mercados[0]["simbolo"])
        carpeta = Path(mt5.terminal_info().commondata_path) / "Files"
        ciclo_mt5(mt5, mercados, refs, ny, carpeta, a)
    except KeyboardInterrupt:
        print("\nDetenido. La tarjeta de MT5 marcara los datos como vencidos.")
    finally:
        mt5.shutdown()


def ciclo_mt5(mt5, mercados, refs, ny, carpeta, a):
    ruta = a.datos / "configuracion.json"
    guardado = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    abierto = False
    while True:
        cambio = False
        for m in mercados:
            if time.time() < m["pausa"]:
                continue
            sim = m["simbolo"]
            try:
                cfg = guardado.get(sim)
                if cfg is None or (a.comparar and m["modelo"] is None):
                    print(f"\n##### {sim}: comparando. Puede tardar varios minutos...")
                    cfg = comparar(lambda iv: datos_mt5(mt5, sim, iv, a.velas, ny, refs), a.intervalos, a)
                    cfg["refs"] = list(refs)
                    guardado[sim] = cfg
                    escribir_seguro(ruta, json.dumps(guardado))
                usar = {k: v for k, v in refs.items() if k in cfg["refs"]}
                iv = cfg["intervalo"]
                cabeza = mt5.copy_rates_from_pos(sim, marco_mt5(mt5, iv), 1, 1)
                if cabeza is None or not len(cabeza) or int(cabeza[0]["time"]) == m["ultima"]:
                    continue
                nuevo = m["modelo"] is None
                if nuevo or time.time() - m["entrenado"] > a.reentrenar * 3600:
                    print(f"{sim}: entrenando el modelo en uso...")
                    df, _ = datos_mt5(mt5, sim, iv, a.velas, ny, usar, cfg["origen"])
                    m["modelo"], m["entrenado"] = Produccion(df, cfg, a), time.time()
                else:  # basta con las velas que necesitan las variables
                    df, _ = datos_mt5(mt5, sim, iv, CALENTAMIENTO + a.ventana, ny, usar, cfg["origen"])
                e = m["modelo"].escena(df)
                # La primera vela tras arrancar puede llevar rato cerrada: no se anota
                e["registro"] = m["registro"].actualizar(df, e, anotar=not nuevo)
                e.update(nombre=m["pedido"].capitalize(), mercado=sim, vivo=True, seg=INTERVALOS[iv], gen=time.time())
                m["escena"], m["ultima"], cambio = e, int(e["t"]), True
                escribir_senal(carpeta, sim, e)
                texto = {1: "SUBE", -1: "BAJA", 0: "SIN SENAL"}[e["senal"]]
                if e["idea"] and not e["senal"]:
                    texto += f" (en observacion: {'sube' if e['idea'] > 0 else 'baja'})"
                print(f"{df['time'].iloc[-1]:%d/%m %H:%M} {sim:<10}{iv:>4}  {texto}   "
                      f"sube {e['sube']:.0%}, baja {e['baja']:.0%}, nada {e['nada']:.0%}")
            except ValueError as err:
                m["pausa"] = time.time() + 300
                print(f"{sim}: {err} Reintento en 5 minutos.")
        if cambio:
            escribir_panel(a.panel, [m["escena"] for m in mercados if m["escena"]])
            if not abierto:
                abierto = True
                print(f"\nPanel: {Path(a.panel).resolve()}\nEn marcha. No cierres esta ventana. Ctrl+C para detener.")
                if not a.una_vez:
                    webbrowser.open(Path(a.panel).resolve().as_uri())
        if a.una_vez:
            return
        time.sleep(3)


def modo_archivo(a):
    df = cargar_csv(a.csv) if a.csv else datos_demo(a.demo, a.velas, a.semilla)
    minutos = int(round(epoca(df["time"]).diff().median() / 60))
    iv = f"{minutos}m" if minutos < 60 else f"{minutos / 60:g}h"
    origen = "real" if "buy_volume" in df else "vela"
    try:
        cfg = comparar(lambda _: (df, origen), [iv], a)
        e = Produccion(df, cfg, a).escena(df)
    except ValueError as err:
        raise SystemExit(str(err))
    e.update(nombre={"senal": "Con patrón", "azar": "Puro azar"}.get(a.demo, "Mercado"),
             mercado=Path(a.csv).stem if a.csv else "Mercado simulado", simulado=bool(a.demo))
    escribir_panel(a.panel, [e])
    print(f"\nUltima vela: sube {e['sube']:.0%}, baja {e['baja']:.0%}, nada {e['nada']:.0%}. Panel en {a.panel}")


def main():
    p = argparse.ArgumentParser(description="Indicador de direccion para MT5: order flow + ML + LSTM")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--mt5", nargs="+", metavar="SIMBOLO", help="ORO, NASDAQ o el nombre exacto de tu broker")
    g.add_argument("--csv")
    g.add_argument("--demo", choices=["senal", "azar"])
    p.add_argument("--intervalos", nargs="+", choices=list(INTERVALOS), default=["15m", "30m", "1h", "4h"])
    p.add_argument("--horizontes", nargs="+", type=int, default=[4, 8], help="velas hacia adelante")
    p.add_argument("--comparar", action="store_true", help="repite la comparacion aunque ya este guardada")
    p.add_argument("--velas", type=int, default=20000)
    p.add_argument("--ventana", type=int, default=32, help="velas que mira la LSTM")
    p.add_argument("--epocas", type=int, default=20)
    p.add_argument("--semilla", type=int, default=7)
    p.add_argument("--reentrenar", type=float, default=24, metavar="HORAS")
    p.add_argument("--una-vez", action="store_true", help="con --mt5: calcula una vez y termina")
    p.add_argument("--panel", default=str(CARPETA / "panel.html"), metavar="ARCHIVO.html")
    p.add_argument("--datos", type=Path, default=CARPETA / "datos", help="carpeta de configuracion y registro")
    a = p.parse_args()
    if min(a.horizontes) < 1 or a.ventana < 2:
        p.error("los horizontes deben ser >= 1 y la ventana >= 2")
    a.datos.mkdir(parents=True, exist_ok=True)
    modo_mt5(a) if a.mt5 else modo_archivo(a)


if __name__ == "__main__":
    main()
