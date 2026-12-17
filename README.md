# Indicador de dirección para MetaTrader 5: oro y Nasdaq

Busca subidas y bajadas que superen el spread, con variables de order flow, *gradient boosting* y una red LSTM. Si no hay nada claro, lo dice. La señal se ve como una tarjeta de vidrio dentro de MT5 y en un panel del navegador.

![Panel con datos simulados](docs/tarjeta.png)

> Proyecto educativo. No es asesoría financiera. Solo lee precios: no abre, modifica ni cierra operaciones.

## Instalación (Windows)

1. Instala [Python 3.12](https://www.python.org/downloads/windows/) de 64 bits.
2. Abre MetaTrader 5 e inicia sesión en tu cuenta.
3. Haz doble clic en `iniciar.bat`. La primera vez instala las librerías y puede tardar varios minutos. No cierres esa ventana: mantiene la señal al día.
4. En MT5 abre **Archivo > Abrir carpeta de datos** y copia `mt5/CristalLSTM.mq5` en `MQL5/Indicators`.
5. Abre ese archivo con MetaEditor y pulsa **F7** para compilar.
6. En MT5, arrastra **CristalLSTM** desde el Navegador a un gráfico de oro y a otro de Nasdaq.

## Cómo trabaja

1. **Compara** velas de 15 min, 30 min, 1 hora y 4 horas, con horizontes de 4 y 8 velas. Usa *gradient boosting* y una LSTM, y solo cuenta como subida o bajada lo que supera el spread y el ruido.
2. **Elige** la mejor opción de cada mercado con una parte del historial.
3. **Confirma** esa opción una sola vez con el 15 % más reciente, que no influyó en nada. Si no gana tras el spread con un 95 % de confianza, la tarjeta no da señales.
4. **Anota en vivo** lo que opina el modelo y su resultado, también cuando no tiene ventaja. Es la prueba más honesta, porque son datos que no existían al entrenar.

La primera comparación puede tardar bastante. Queda guardada en `datos/configuracion.json`, así que los siguientes arranques son más rápidos.

Las variables incluyen delta, CVD, absorción, VWAP, volumen, volatilidad, tendencia larga, sesiones de Londres y Nueva York, y el dólar (EURUSD y USDJPY, si tu bróker los ofrece).

## Opciones

`ORO` y `NASDAQ` buscan solos el nombre que usa tu bróker. También puedes escribir el nombre exacto:

```
python indicador_lstm.py --mt5 XAUUSD USTEC
```

| Opción | Qué hace | Por defecto |
|---|---|---|
| `--intervalos` | Temporalidades que compara | `15m 30m 1h 4h` |
| `--horizontes` | Velas hacia adelante que compara | `4 8` |
| `--velas` | Velas de historial por temporalidad | 20000 |
| `--reentrenar` | Horas entre reentrenamientos | 24 |
| `--comparar` | Repite la comparación | no |

Evita repetir `--comparar` hasta que salga bien: cada intento gasta la prueba final y aumenta la probabilidad de acertar por suerte.

También acepta `--csv archivo.csv`, `--demo senal` y `--demo azar`.

## Cómo leer la tarjeta

- **Sube / Baja:** el modelo superó la prueba final y ve algo claro en esta vela.
- **Sin señal, vidrio claro:** el modelo superó la prueba, pero esta vela no es clara.
- **Sin señal, vidrio gris:** sin ventaja demostrable, o datos vencidos. No operes con ella.
- **En observación:** lo que opina un modelo sin ventaja. Solo se anota para medirlo.

La tarjeta funciona en cualquier temporalidad del gráfico: ella misma indica qué velas usa.

## Control con datos al azar

En 40 comparaciones con precios puramente aleatorios, el programa declaró ventaja en 1 (2,5 %). Es lo esperado con ese nivel de confianza: ni siquiera un veredicto positivo es una garantía.

## Limitaciones

- MT5 no suele dar compras y ventas reales de oro y Nasdaq. El delta se **estima** con velas más cortas y volumen de ticks.
- Descuenta el spread que guarda MT5, pero no comisiones, *swap* ni deslizamiento.
- El rendimiento de esta versión con datos reales aún no se ha medido.

## Prueba

`python pruebas/prueba_mt5.py` recorre todo el proceso con un MetaTrader simulado. Puede tardar unos minutos.
