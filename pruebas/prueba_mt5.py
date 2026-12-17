"""Prueba el recorrido completo con un MetaTrader 5 simulado. Uso: python pruebas/prueba_mt5.py"""
import re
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


def mercado(precio, semilla, minutos):
    """Velas de 1 minuto al azar, con huecos de fin de semana, y sus velas de 15."""
    rng = np.random.default_rng(semilla)
    t = 1735689600 + 60 * np.arange(int(minutos * 1.5))
    t = t[pd.to_datetime(t, unit="s").dayofweek < 5][:minutos]
    c = precio * np.exp(np.cumsum(rng.normal(0, 0.0003, len(t))))
    o = np.r_[precio, c[:-1]]
    m = np.abs(rng.normal(0, 0.0001, (2, len(t))))
    d = pd.DataFrame({"time": t, "open": o, "high": np.maximum(o, c) * (1 + m[0]),
                      "low": np.minimum(o, c) * (1 - m[1]), "close": c,
                      "tick_volume": rng.integers(20, 300, len(t)), "spread": 20, "real_volume": 0})
    q = d.groupby(d["time"] - d["time"] % 900).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        tick_volume=("tick_volume", "sum"), spread=("spread", "last"), real_volume=("real_volume", "sum"))
    q = q.rename_axis("time").reset_index()
    return {"M1": d, "M15": q}


class FalsoMT5(types.ModuleType):
    TIMEFRAME_M1, TIMEFRAME_M15 = "M1", "M15"

    def __init__(self, carpeta, max_barras):
        super().__init__("MetaTrader5")
        self.datos = {"XAUUSDm": mercado(4000, 1, 120000), "USTEC.cash": mercado(25000, 2, 120000),
                      "ORO": mercado(20, 3, 3000)}
        self.carpeta, self.max, self.oculta = carpeta, max_barras, 1
        self.cerrado = False

    def initialize(self): return True
    def shutdown(self): self.cerrado = True
    def last_error(self): return (1, "ok")
    def symbols_get(self):  # incluye una accion llamada ORO con muy poco historial
        return [types.SimpleNamespace(name=n, currency_base="XAU" if "XAU" in n else "USD", currency_profit="USD")
                for n in ["EURUSDm", "ORO", "XAUUSDm_i", *self.datos]]
    def symbol_select(self, s, v): return s in self.datos
    def symbol_info(self, s): return types.SimpleNamespace(point=0.01)
    def terminal_info(self): return types.SimpleNamespace(commondata_path=self.carpeta)

    def copy_rates_from_pos(self, s, marco, pos, n):
        d = self.datos[s][marco]
        corte = self.datos[s]["M15"]["time"].iloc[-self.oculta]  # oculta las ultimas velas
        d = d[d["time"] <= corte].iloc[-self.max:]
        if pos >= len(d):
            return None
        r = d.iloc[max(0, len(d) - pos - n):len(d) - pos]
        return np.array(list(r.itertuples(index=False, name=None)), dtype=TIPO)


with tempfile.TemporaryDirectory() as tmp:
    falso = FalsoMT5(tmp, 200000)
    falso.oculta = 3
    sys.modules["MetaTrader5"] = falso
    ind.webbrowser.open = lambda url: None
    panel, leidas = Path(tmp) / "panel.html", []

    def dormir(seg):  # en cada pausa del ciclo aparece una vela nueva
        if seg < 3:
            return
        leidas.append({f.name: f.read_text() for f in Path(tmp, "Files").glob("*.txt")})
        if falso.oculta == 1:
            raise KeyboardInterrupt
        falso.oculta -= 1

    ind.time.sleep = dormir
    sys.argv = ["x", "--mt5", "ORO", "NASDAQ", "BITCOIN", "--velas", "7000", "--epocas", "3", "--panel", str(panel)]
    ind.main()
    assert falso.cerrado and len(leidas) == 3
    assert set(leidas[0]) == {"cristal_XAUUSDm_M15.txt", "cristal_USTEC_cash_M15.txt"}, set(leidas[0])
    velas = [int(re.search(r"vela=(\d+)", x["cristal_XAUUSDm_M15.txt"])[1]) for x in leidas]
    assert velas == sorted(set(velas)), velas
    assert velas[-1] == falso.datos["XAUUSDm"]["M15"]["time"].iloc[-2], "debe usar la ultima vela CERRADA"

    # ORO debe ser el metal, no la accion; y el nombre exacto se respeta
    sims = falso.symbols_get()
    assert ind.candidatos("ORO", sims) == ["XAUUSDm", "XAUUSDm_i", "ORO"], ind.candidatos("ORO", sims)
    assert ind.candidatos("XAUUSDm_i", sims)[0] == "XAUUSDm_i"

    # Un simbolo sin historial avisa una vez y hace pausa, no entra en bucle
    import contextlib
    import io
    vueltas, texto = [], io.StringIO()

    def contar(seg):
        if seg >= 3:
            vueltas.append(1)
            if len(vueltas) == 20:
                raise KeyboardInterrupt

    ind.time.sleep = contar
    sims_todos, falso.symbols_get = falso.symbols_get, lambda: [s for s in sims if s.name == "ORO"]
    sys.argv = ["x", "--mt5", "ORO", "--panel", str(panel.with_name("otro.html"))]
    with contextlib.redirect_stdout(texto):
        ind.main()
    assert texto.getvalue().count("Solo hay") == 1, texto.getvalue()
    falso.symbols_get = sims_todos

    # La prediccion rapida (pocas velas) debe coincidir con la que usa todo el historial
    a = types.SimpleNamespace(horizonte=4, ventana=32, epocas=2, semilla=1)
    todo, origen = ind.datos_mt5(falso, "XAUUSDm", "15m", 7000)
    corto, _ = ind.datos_mt5(falso, "XAUUSDm", "15m", 352, origen)
    assert origen == "m1"
    mod = ind.Modelo(todo, a)
    assert abs(mod.escena(todo)["p"] - mod.escena(corto)["p"]) < 1e-5
    assert not mod.examen["ventaja"], "con datos al azar no puede haber ventaja"

    # Pocas velas de 1 minuto: cambia a la aproximacion sin fallar
    falso.max = 8000
    assert ind.datos_mt5(falso, "XAUUSDm", "15m", 7000)[1] == "vela"
    if len(sys.argv) and (destino := __import__("os").environ.get("GUARDAR_PANEL")):
        Path(destino).write_text(panel.read_text(encoding="utf-8"), encoding="utf-8")
print("\nTODO CORRECTO")
