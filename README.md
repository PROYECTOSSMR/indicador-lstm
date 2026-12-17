# Indicador de dirección: order flow + ML + LSTM

Estima la probabilidad de que el precio esté más arriba dentro de las próximas velas y mide su acierto con datos que los modelos no vieron al entrenar. También genera un panel visual con un cristal 3D.

![Panel, estilo cuarzo](docs/cuarzo.png)

> Proyecto educativo. No es asesoría financiera ni ejecuta operaciones. El acierto no descuenta comisiones ni *spread*.

## Instalación

```
pip install -r requirements.txt
```

## Uso

```
# Bitcoin, con datos públicos de Binance (sin clave)
python indicador_lstm.py --binance BTCUSDT --intervalo 15m --panel panel.html

# Tus propios datos
python indicador_lstm.py --csv mis_datos.csv --panel panel.html --estilo diamante

# Datos simulados: con un patrón escondido, o puro azar
python indicador_lstm.py --demo senal
python indicador_lstm.py --demo azar
```

El CSV necesita las columnas `time, open, high, low, close, volume`. Si incluye `buy_volume` (volumen comprador agresivo), el delta es real; si no, se aproxima con la forma de la vela.

| Opción | Qué hace | Por defecto |
|---|---|---|
| `--horizonte` | Velas hacia adelante que predice | 4 |
| `--ventana` | Velas que mira la LSTM | 32 |
| `--velas` | Velas que descarga o simula | 20000 |
| `--epocas` | Máximo de épocas de la LSTM | 25 |
| `--panel` | Archivo HTML del panel | no se crea |
| `--estilo` | `cuarzo`, `tarjeta` o `diamante` | `cuarzo` |
| `--salida` | CSV con el historial del examen | `predicciones.csv` |

Hacen falta al menos 3.000 velas útiles; se recomiendan 20.000 o más.

## Cómo funciona

1. Calcula variables de order flow y precio: delta, CVD, absorción, distancia al VWAP, volumen y volatilidad.
2. Entrena un *gradient boosting* y una red LSTM.
3. Una regresión logística combina los dos y calibra la probabilidad.
4. Examina el resultado con el 20 % más reciente de los datos, en orden cronológico.

## Resultados con datos simulados

| Prueba | Acierto | Referencia ingenua |
|---|---|---|
| Con un patrón escondido | 60,0 % | 51,0 % |
| Puro azar | 49,2 % | 50,1 % |

El patrón de la primera prueba es artificial: ese 60 % no es una expectativa para mercados reales. El rendimiento en un mercado real aún no se ha medido.

## Estilos del panel

| Tarjeta | Diamante |
|---|---|
| ![Tarjeta](docs/tarjeta.png) | ![Diamante](docs/diamante.png) |

Para verlo con datos simulados, descarga `docs/index.html` y ábrelo en el navegador.
