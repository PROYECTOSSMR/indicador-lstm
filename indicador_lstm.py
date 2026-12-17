"""
Indicador de direccion del mercado para MetaTrader 5: order flow + ML + LSTM.

Estima la probabilidad de que el precio este mas arriba dentro de H velas,
y mide el acierto en datos que los modelos nunca vieron.

Uso con MetaTrader 5 (Windows, con el terminal abierto y tu cuenta conectada):
  python indicador_lstm.py --mt5 ORO NASDAQ
  python indicador_lstm.py --mt5 XAUUSDm USTEC --intervalo 15m
Se queda en marcha: actualiza la senal en cada vela cerrada y reentrena cada dia.
Solo LEE precios. No abre, modifica ni cierra operaciones.

Otras fuentes:
  python indicador_lstm.py --csv mis_datos.csv
  python indicador_lstm.py --demo senal      (simulado, con patron escondido)
  python indicador_lstm.py --demo azar       (simulado, sin patron)

Columnas del CSV: time, open, high, low, close, volume  (opcional: buy_volume)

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
    print(f"  LSTM: {ep + 1} epocas, error de validacion {mejor:.4f}")
    return red


# ---------------------------------------------------------------- MetaTrader 5
ALIAS = {
    "ORO": ["XAUUSD", "GOLD"],
    "NASDAQ": ["USTEC", "NAS100", "US100", "USTECH", "NDX100", "NQ100", "NDX"],
}
INTERVALOS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}


MINIMO = 3500  # velas necesarias para entrenar con holgura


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


def datos_mt5(mt5, simbolo, intervalo, cuantas, origen=None):
    """Devuelve (velas, origen del delta). El delta se estima con velas de 1 minuto."""
    seg = INTERVALOS[intervalo]
    marco = marco_mt5(mt5, intervalo)
    d = leer_velas(mt5, simbolo, marco, cuantas)
    df = d[["open", "high", "low", "close"]].astype(float)
    vol = d["real_volume"] if (d["real_volume"] > 0).all() else d["tick_volume"]
    df["volume"] = vol.astype(float)
    df["spread"] = d["spread"] * mt5.symbol_info(simbolo).point
    df.insert(0, "time", pd.to_datetime(d["time"], unit="s", utc=True))  # hora del servidor
    if seg > 60 and origen != "vela":
        try:
            m = leer_velas(mt5, simbolo, mt5.TIMEFRAME_M1, cuantas * seg // 60)
        except ValueError:
            m = None
        if m is not None:
            rango = (m["high"] - m["low"]).replace(0, np.nan)
            signo = ((2 * m["close"] - m["high"] - m["low"]) / rango).fillna(0)
            g = pd.DataFrame({"t": m["time"] - m["time"] % seg, "v": m["tick_volume"].astype(float)})
            g["d"] = g["v"] * signo
            g = g.groupby("t").sum()
            razon = d["time"].map(g["d"] / g["v"].replace(0, np.nan))
            cubierto = razon.notna()
            # Entrenar y predecir deben usar el mismo tipo de delta
            if origen == "m1" or cubierto.mean() > 0.97:
                rv = (df["high"] - df["low"]).replace(0, np.nan)
                aprox = ((2 * df["close"] - df["high"] - df["low"]) / rv).fillna(0)
                df["buy_volume"] = df["volume"] * (1 + razon.where(cubierto, aprox)) / 2
                return df, "m1"
            print(f"  Velas de 1 minuto: cubren el {cubierto.mean():.0%}. Para mejorar el delta sube en MT5 "
                  "Herramientas > Opciones > Graficos > Max. barras en el grafico.")
    return df, "vela"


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


def escribir_senal(carpeta, simbolo, intervalo, e):
    """Archivo que lee el indicador CristalLSTM dentro de MT5."""
    marco = intervalo[-1].upper() + intervalo[:-1]
    banda = next((b for b in e["bandas"] if b[0] <= max(e["p"], 1 - e["p"]) < b[1] + (b[1] == 1)), None)
    campos = {"vela": int(e["t"]), "prob": round(e["p"], 4), "horizonte": e["H"],
              "acierto": round(e["acierto"], 4), "base": round(e["base"], 4),
              "ventaja": int(e["ventaja"]), "acierto_banda": round(banda[2], 4) if banda else -1}
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    nombre = "cristal_" + re.sub(r"[^A-Za-z0-9]", "_", simbolo) + "_" + marco + ".txt"
    escribir_seguro(Path(carpeta) / nombre, "".join(f"{k}={v}\n" for k, v in campos.items()))
    return nombre


# ---------------------------------------------------------------- modelo
class Modelo:
    """Entrena, examina y predice. Todo en orden cronologico."""

    def __init__(self, df, a):
        self.H, self.W = H, W = a.horizonte, a.ventana
        var, ventana_ok = self._variables(df)
        futuro = df["close"].shift(-H)
        y = (futuro > df["close"]).to_numpy().astype(int)
        idx = np.flatnonzero(ventana_ok & futuro.notna() & (futuro != df["close"]))
        if len(idx) < 3000:
            raise ValueError(f"Solo hay {len(idx)} velas utiles de {len(df)} descargadas; se necesitan al menos 3000.")

        # 60% entrena, 10% frena la LSTM, 10% combina, 20% examen.
        # Se descartan H velas en cada corte para que las etiquetas no se filtren.
        cortes = [idx[int(len(idx) * q)] for q in (0.6, 0.7, 0.8)]
        i_ent = idx[idx < cortes[0] - H]
        i_val = idx[(idx >= cortes[0]) & (idx < cortes[1] - H)]
        i_com = idx[(idx >= cortes[1]) & (idx < cortes[2] - H)]
        i_exa = idx[idx >= cortes[2]]

        crudo = var.to_numpy(np.float64)
        self.media, self.desv = crudo[i_ent].mean(0), crudo[i_ent].std(0) + 1e-9
        X = self._normalizar(crudo)
        print(f"Entrenando con {len(df)} velas, {df['time'].iloc[0]:%Y-%m-%d} a {df['time'].iloc[-1]:%Y-%m-%d}...")
        self.ml = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=100,
            l2_regularization=5.0, early_stopping=False, random_state=a.semilla)
        self.ml.fit(X[i_ent], y[i_ent])
        self.red = entrenar_lstm(X, y, i_ent, i_val, W, a.epocas, a.semilla)
        # El combinador tambien calibra la probabilidad final
        self.comb = LogisticRegression(C=1.0).fit(self._puntajes(X, i_com), y[i_com])
        self._examinar(df, X, y, futuro.to_numpy(), i_exa)

    def _variables(self, df):
        var = crear_variables(df)
        return var, var.notna().all(axis=1).rolling(self.W).sum().eq(self.W)

    def _normalizar(self, crudo):
        return np.nan_to_num(np.clip((crudo - self.media) / self.desv, -5, 5)).astype(np.float32)

    def _puntajes(self, X, i):
        return np.c_[self.ml.decision_function(X[i]), predecir_lstm(self.red, X, i, self.W)]

    def _examinar(self, df, X, y, futuro, i):
        s, real = self._puntajes(X, i), y[i]
        prob = self.comb.predict_proba(s)[:, 1]
        acierto = (prob > 0.5) == real
        tasa = acierto.mean()
        # Los resultados se solapan H velas: la muestra efectiva es menor
        margen = 1.96 * np.sqrt(tasa * (1 - tasa) / (len(real) / self.H))
        base = max(real.mean(), 1 - real.mean())
        neto = None
        if "spread" in df:
            mov = (futuro - df["close"].to_numpy())[i]
            neto = float((np.where(prob > 0.5, mov, -mov) - df["spread"].to_numpy()[i]).mean())
        conf, bandas = np.maximum(prob, 1 - prob), []
        for lo, hi in ((.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, 1.0)):
            m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
            if m.any():
                bandas.append([lo, hi, float(acierto[m].mean()), int(m.sum())])
        self.historial = pd.DataFrame({
            "time": df["time"].iloc[i].values, "close": df["close"].iloc[i].values,
            "prob_sube": prob.round(4), "subio": real})
        q = i[-1000:]
        self.examen = {
            "H": self.H, "acierto": float(tasa), "margen": float(margen), "base": float(base),
            "ml": float(((s[:, 0] > 0) == real).mean()), "lstm": float(((s[:, 1] > 0) == real).mean()),
            "auc": float(roc_auc_score(real, prob)), "brier": float(brier_score_loss(real, prob)),
            "neto": neto, "n": len(real), "bandas": bandas,
            "ventaja": bool(tasa - margen > base and (neto is None or neto > 0)),
            "serie": {"t": epoca(df["time"].iloc[q]).astype(int).tolist(),
                      "c": [float(f"{v:.7g}") for v in df["close"].iloc[q]],
                      "p": prob[-1000:].round(4).tolist(), "s": real[-1000:].tolist()},
        }

    def imprimir(self):
        e = self.examen
        print(f"\n=== EXAMEN: {e['n']} velas nunca vistas ===")
        print(f"Acierto combinado        {e['acierto']:.1%}  (rango 95%: "
              f"{e['acierto'] - e['margen']:.1%} a {e['acierto'] + e['margen']:.1%})")
        print(f"  solo machine learning  {e['ml']:.1%}\n  solo LSTM              {e['lstm']:.1%}")
        print(f"Referencia ingenua       {e['base']:.1%}  (apostar siempre al lado mas frecuente)")
        print(f"AUC {e['auc']:.3f} (0.5 = azar)   Brier {e['brier']:.4f} (0.25 = azar)")
        if e["neto"] is not None:
            print(f"Resultado medio por senal, tras el spread: {e['neto']:+.3f} en precio")
        print("Confianza del modelo -> acierto real")
        for lo, hi, v, n in e["bandas"]:
            print(f"  {lo:.0%}-{hi:.0%}:  {v:.1%} en {n} velas")
        print("VEREDICTO:", "supera a la referencia en este examen." if e["ventaja"]
              else "NO hay ventaja demostrable. No te fies de la senal.")

    def escena(self, df):
        """Senal de la ultima vela cerrada, mas los datos del examen."""
        var, ok = self._variables(df)
        if not ok.iloc[-1]:
            raise ValueError("a las ultimas velas les faltan datos")
        ult = np.array([len(df) - 1])
        p = self.comb.predict_proba(self._puntajes(self._normalizar(var.to_numpy(np.float64)), ult))[0, 1]
        return {**self.examen, "p": float(p), "cierre": float(df["close"].iloc[-1]),
                "t": float(epoca(df["time"].iloc[-1:]).iloc[0]), "vivo": False, "simulado": False,
                "flujo": {k: float(var[k].iloc[-1]) for k in ("delta", "cvd_5", "cvd_20", "absorcion")}}


def epoca(tiempos):
    return (tiempos - pd.Timestamp(0, tz="UTC")).dt.total_seconds()


# ---------------------------------------------------------------- panel
def escribir_panel(ruta, escenas):
    plantilla = Path(__file__).with_name("plantilla.html").read_text(encoding="utf-8")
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
        marco = marco_mt5(mt5, a.intervalo)
        mercados = []
        for pedido in a.mt5:
            simbolo, n = elegir_simbolo(mt5, pedido, simbolos, marco)
            if simbolo is None:
                print(f"AVISO: no encontre {pedido}. Mira el nombre exacto en Observacion del mercado.")
                continue
            print(f"{pedido} -> {simbolo}")
            if n < MINIMO:
                print(f"AVISO: {simbolo} tiene poco historial ({n} velas). Abre su grafico en MT5, "
                      "pulsa Inicio para descargar mas, o indica otro nombre con --mt5.")
            mercados.append({"pedido": pedido, "simbolo": simbolo, "ultima": None, "entrenado": 0.0, "pausa": 0.0,
                             "modelo": None, "escena": None})
        if not mercados:
            raise SystemExit("Ningun simbolo disponible.")
        carpeta = Path(mt5.terminal_info().commondata_path) / "Files"
        ciclo_mt5(mt5, mercados, carpeta, a)
    except KeyboardInterrupt:
        print("\nDetenido. La tarjeta de MT5 marcara la senal como vencida.")
    finally:
        mt5.shutdown()


def marco_mt5(mt5, intervalo):
    return getattr(mt5, "TIMEFRAME_" + intervalo[-1].upper() + intervalo[:-1])


def ciclo_mt5(mt5, mercados, carpeta, a):
    seg = INTERVALOS[a.intervalo]
    marco = marco_mt5(mt5, a.intervalo)
    abierto = False
    while True:
        cambio = False
        for m in mercados:
            if time.time() < m["pausa"]:
                continue
            try:
                cabeza = mt5.copy_rates_from_pos(m["simbolo"], marco, 1, 1)
                if cabeza is None or not len(cabeza) or int(cabeza[0]["time"]) == m["ultima"]:
                    continue
                if m["modelo"] is None or time.time() - m["entrenado"] > a.reentrenar * 3600:
                    print(f"\n##### {m['simbolo']}")
                    df, m["origen"] = datos_mt5(mt5, m["simbolo"], a.intervalo, a.velas)
                    m["modelo"], m["entrenado"] = Modelo(df, a), time.time()
                    m["modelo"].imprimir()
                else:  # basta con las velas que necesitan las variables
                    df, _ = datos_mt5(mt5, m["simbolo"], a.intervalo, 320 + a.ventana, m["origen"])
                e = m["modelo"].escena(df)
                e.update(nombre=m["pedido"].capitalize(), mercado=m["simbolo"], intervalo=a.intervalo,
                         delta=m["origen"], vivo=True, seg=seg, gen=time.time())
                m["escena"], m["ultima"], cambio = e, int(e["t"]), True
                escribir_senal(carpeta, m["simbolo"], a.intervalo, e)
                print(f"{df['time'].iloc[-1]:%d/%m %H:%M} {m['simbolo']:<12} SUBE {e['p']:.1%} | BAJA {1 - e['p']:.1%}"
                      f"{'' if e['ventaja'] else '   (sin ventaja demostrable)'}")
            except ValueError as err:
                m["pausa"] = time.time() + 300
                print(f"{m['simbolo']}: {err} Reintento en 5 minutos.")
        if cambio:
            escribir_panel(a.panel, [m["escena"] for m in mercados if m["escena"]])
            if not abierto:
                abierto = True
                print(f"\nPanel: {Path(a.panel).resolve()}\nEn marcha. Ctrl+C para detener.")
                if not a.una_vez:
                    webbrowser.open(Path(a.panel).resolve().as_uri())
        if a.una_vez:
            return
        time.sleep(3)


def modo_archivo(a):
    df = cargar_csv(a.csv) if a.csv else datos_demo(a.demo, a.velas, a.semilla)
    try:
        modelo = Modelo(df, a)
        modelo.imprimir()
        e = modelo.escena(df)
    except ValueError as err:
        raise SystemExit(str(err))
    minutos = int(round(epoca(df["time"]).diff().median() / 60))
    e.update(nombre={"senal": "Con patrón", "azar": "Puro azar"}.get(a.demo, "Mercado"),
             mercado=Path(a.csv).stem if a.csv else "Mercado simulado",
             intervalo=f"{minutos}m" if minutos < 60 else f"{minutos / 60:g}h",
             simulado=bool(a.demo), delta="real" if "buy_volume" in df else "vela")
    modelo.historial.to_csv(a.salida, index=False)
    escribir_panel(a.panel, [e])
    print(f"\nULTIMA VELA {df['time'].iloc[-1]}:  SUBE {e['p']:.1%}  |  BAJA {1 - e['p']:.1%}")
    print(f"Panel en {a.panel}, historial del examen en {a.salida}")


def main():
    p = argparse.ArgumentParser(description="Indicador de direccion para MT5: order flow + ML + LSTM")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--mt5", nargs="+", metavar="SIMBOLO", help="ORO, NASDAQ o el nombre exacto de tu broker")
    g.add_argument("--csv")
    g.add_argument("--demo", choices=["senal", "azar"])
    p.add_argument("--intervalo", choices=list(INTERVALOS), default="15m", help="solo con --mt5")
    p.add_argument("--velas", type=int, default=20000)
    p.add_argument("--horizonte", type=int, default=4, help="velas hacia adelante")
    p.add_argument("--ventana", type=int, default=32, help="velas que mira la LSTM")
    p.add_argument("--epocas", type=int, default=25)
    p.add_argument("--semilla", type=int, default=7)
    p.add_argument("--reentrenar", type=float, default=24, metavar="HORAS")
    p.add_argument("--una-vez", action="store_true", help="con --mt5: calcula una vez y termina")
    p.add_argument("--panel", default="panel.html", metavar="ARCHIVO.html")
    p.add_argument("--salida", default="predicciones.csv")
    a = p.parse_args()
    if a.horizonte < 1 or a.ventana < 2:
        p.error("horizonte debe ser >= 1 y ventana >= 2")
    modo_mt5(a) if a.mt5 else modo_archivo(a)


if __name__ == "__main__":
    main()
