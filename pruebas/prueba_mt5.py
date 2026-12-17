"""Prueba el recorrido completo con un MetaTrader 5 simulado. Uso: python pruebas/prueba_mt5.py"""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import indicador_lstm as ind

TIPO = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
        ("tick_volume", "u8"), ("spread", "i4"), ("real_volume", "u8")]
MARCOS = {"M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400}


def mercado(precio, semilla, dias, spread=20):
    """Velas de 5 minutos al azar, sin fines de semana, y sus temporalidades mayores."""
    rng = np.random.default_rng(semilla)
    t = 1672531200 + 300 * np.arange(int(dias * 288))
    t = t[pd.to_datetime(t, unit="s").dayofweek < 5]
    c = precio * np.exp(np.cumsum(rng.normal(0, 0.0006, len(t))))
    o = np.r_[precio, c[:-1]]
    m = np.abs(rng.normal(0, 0.0002, (2, len(t))))
    d = pd.DataFrame({"time": t, "open": o, "high": np.maximum(o, c) * (1 + m[0]),
                      "low": np.minimum(o, c) * (1 - m[1]), "close": c,
                      "tick_volume": rng.integers(20, 300, len(t)), "spread": spread, "real_volume": 0})
    return {k: d.groupby(d["time"] - d["time"] % seg).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        tick_volume=("tick_volume", "sum"), spread=("spread", "last"), real_volume=("real_volume", "sum"))
        .rename_axis("time").reset_index() for k, seg in MARCOS.items()}


class FalsoMT5(types.ModuleType):
    TIMEFRAME_M1, TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_M30, TIMEFRAME_H1, TIMEFRAME_H4 = "M1", *MARCOS

    def __init__(self, carpeta):
        super().__init__("MetaTrader5")
        self.datos = {"XAUUSDm": mercado(4000, 1, 500), "USTEC.cash": mercado(25000, 2, 500),
                      "EURUSDm": mercado(1.1, 4, 500, 0), "ORO": mercado(20, 3, 3)}
        self.carpeta, self.cerrado = carpeta, False
        self.ahora = int(self.datos["XAUUSDm"]["M15"]["time"].iloc[-30])

    def initialize(self): return True
    def shutdown(self): self.cerrado = True
    def last_error(self): return (1, "ok")
    def symbol_select(self, s, v): return s in self.datos
    def symbol_info(self, s): return types.SimpleNamespace(point=0.01)
    def symbol_info_tick(self, s): return types.SimpleNamespace(time=self.ahora)
    def terminal_info(self): return types.SimpleNamespace(commondata_path=self.carpeta)

    def symbols_get(self):  # incluye una accion llamada ORO con muy poco historial
        return [types.SimpleNamespace(name=n, currency_base="XAU" if "XAU" in n else "USD", currency_profit="USD")
                for n in ["ORO", "XAUUSDm_i", *list(self.datos)[:3]]]

    def copy_rates_from_pos(self, s, marco, pos, n):
        d = self.datos[s].get(marco)
        if d is None:
            return None
        d = d[d["time"] <= self.ahora]
        if pos >= len(d):
            return None
        r = d.iloc[max(0, len(d) - pos - n):len(d) - pos]
        return np.array(list(r.itertuples(index=False, name=None)), dtype=TIPO)


with tempfile.TemporaryDirectory() as tmp:
    falso = FalsoMT5(tmp)
    sys.modules["MetaTrader5"] = falso
    ind.webbrowser.open = lambda url: None
    datos, panel, vistas = Path(tmp) / "datos", Path(tmp) / "panel.html", []

    def dormir(seg):  # en cada pausa del ciclo aparece una vela nueva de 15 minutos
        if seg < 3:
            return
        vistas.append({f.name: dict(x.split("=") for x in f.read_text().split())
                       for f in Path(tmp, "Files").glob("*.txt")})
        if len(vistas) == 25:
            raise KeyboardInterrupt
        falso.ahora += 900

    ind.time.sleep = dormir
    comun = ["--velas", "8000", "--epocas", "2", "--panel", str(panel), "--datos", str(datos)]
    sys.argv = ["x", "--mt5", "ORO", "NASDAQ", "BITCOIN", "--intervalos", "15m", "30m", "--horizontes", "4", *comun]
    ind.main()
    assert falso.cerrado
    assert set(vistas[0]) == {"cristal_XAUUSDm.txt", "cristal_USTEC_cash.txt"}, set(vistas[0])

    cfg = json.loads((datos / "configuracion.json").read_text())
    oro = cfg["XAUUSDm"]
    assert oro["origen"] == "5m" and oro["refs"] == ["EURUSD"], (oro["origen"], oro["refs"])
    seg = ind.INTERVALOS[oro["intervalo"]]
    velas = [int(v["cristal_XAUUSDm.txt"]["vela"]) for v in vistas]
    assert velas == sorted(velas) and velas[-1] == falso.ahora - falso.ahora % seg - seg, "solo velas CERRADAS"
    for v in vistas:
        for c in v.values():
            assert c["ventaja"] == "1" or c["senal"] == "0", "sin ventaja no puede haber senal"
            assert abs(float(c["sube"]) + float(c["baja"]) + float(c["nada"]) - 1) < 1e-3

    # El registro en vivo: una idea a la vez y resultado correcto tras H velas, menos el spread
    total = 0
    for sim in ("XAUUSDm", "USTEC.cash"):
        filas = json.loads((datos / f"registro_{ind.limpio(sim)}.json").read_text())
        d = falso.datos[sim]["M" + cfg[sim]["intervalo"][:-1]].set_index("time")["close"]
        for a, b in zip(filas, filas[1:]):
            assert b["t"] >= a["t"] + a["H"] * ind.INTERVALOS[a["intervalo"]]
        for f in filas:
            if isinstance(f["neto"], float):
                k = d.index.get_loc(f["t"])
                assert abs(f["dir"] * (d.iloc[k + f["H"]] - d.iloc[k]) - 0.2 - f["neto"]) < 1e-4
                total += 1
    print("Registros en vivo comprobados:", total)
    assert total

    # Al reiniciar usa la configuracion guardada, sin gastar otra vez la prueba final
    texto, vistas[:] = io.StringIO(), []
    with contextlib.redirect_stdout(texto):
        sys.argv = ["x", "--mt5", "ORO", "--una-vez", *comun]
        ind.main()
    assert "PRUEBA FINAL" not in texto.getvalue() and "XAUUSDm" in texto.getvalue()

    # Prediccion rapida (pocas velas) = prediccion con todo el historial
    a = types.SimpleNamespace(ventana=32, epocas=2, semilla=1)
    refs = {"EURUSD": "EURUSDm"}
    todo, origen = ind.datos_mt5(falso, "XAUUSDm", "15m", 8000, 7, refs)
    corto, _ = ind.datos_mt5(falso, "XAUUSDm", "15m", ind.CALENTAMIENTO + 32, 7, refs, origen)
    prod = ind.Produccion(todo, oro, a)
    e1, e2 = prod.escena(todo), prod.escena(corto)
    assert max(abs(e1[k] - e2[k]) for k in ("sube", "baja", "nada")) < 1e-4, (e1["sube"], e2["sube"])

    # Las variables no miran al futuro
    v = ind.crear_variables(todo).iloc[:5000]
    w = ind.crear_variables(todo.iloc[:5000].copy())
    assert np.allclose(v, w, equal_nan=True, atol=1e-7)
    # La referencia del dolar es la de la misma vela
    eur = falso.datos["EURUSDm"]["M15"].set_index("time")["close"]
    t = (todo["time"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().astype(int)
    assert np.allclose(todo["ref_EURUSD"], eur.loc[t])

    # ORO es el metal, no la accion; el nombre exacto se respeta
    sims = falso.symbols_get()
    assert ind.candidatos("ORO", sims) == ["XAUUSDm", "XAUUSDm_i", "ORO"]
    assert ind.candidatos("XAUUSDm_i", sims)[0] == "XAUUSDm_i"

    # Sin historial avisa y hace pausa, no entra en bucle
    vueltas, texto = [], io.StringIO()

    def contar(seg):
        if seg >= 3:
            vueltas.append(1)
            if len(vueltas) == 20:
                raise KeyboardInterrupt

    ind.time.sleep = contar
    falso.symbols_get = lambda: [s for s in sims if s.name == "ORO"]
    sys.argv = ["x", "--mt5", "ORO", *comun]
    with contextlib.redirect_stdout(texto):
        ind.main()
    assert texto.getvalue().count("Reintento") == 1, texto.getvalue()
    if os.environ.get("GUARDAR_PANEL"):
        Path(os.environ["GUARDAR_PANEL"]).write_text(panel.read_text(encoding="utf-8"), encoding="utf-8")
print("TODO CORRECTO")
