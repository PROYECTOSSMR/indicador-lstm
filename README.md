# Indicador de dirección para MetaTrader 5: oro y Nasdaq

Estima la probabilidad de que el precio suba o baje en las próximas velas, con variables de order flow, *gradient boosting* y una red LSTM. La señal se ve como una tarjeta de vidrio dentro de MT5 y en un panel del navegador.

![Panel con datos simulados](docs/tarjeta.png)

> Proyecto educativo. No es asesoría financiera. Solo lee precios: no abre, modifica ni cierra operaciones.

## Instalación (Windows)

1. Instala [Python 3.12](https://www.python.org/downloads/windows/) de 64 bits.
2. Abre MetaTrader 5 e inicia sesión en tu cuenta.
3. Haz doble clic en `iniciar.bat`. La primera vez instala las librerías y puede tardar varios minutos. No cierres esa ventana: mantiene la señal al día.
4. En MT5 abre **Archivo > Abrir carpeta de datos** y copia `mt5/CristalLSTM.mq5` en `MQL5/Indicators`.
5. Abre ese archivo con MetaEditor y pulsa **F7** para compilar.
6. En MT5, arrastra **CristalLSTM** desde el Navegador a un gráfico **M15** de oro y a otro de Nasdaq.

## Símbolos y temporalidad

`ORO` y `NASDAQ` buscan solos el nombre que usa tu bróker (XAUUSD, GOLD, USTEC, NAS100, US100...). Si elige mal, escribe el nombre exacto:

```
python indicador_lstm.py --mt5 XAUUSDm USTEC --intervalo 15m
```

El gráfico de MT5 debe tener el mismo símbolo y la misma temporalidad.

| Opción | Qué hace | Por defecto |
|---|---|---|
| `--intervalo` | `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d` | `15m` |
| `--horizonte` | Velas hacia adelante que predice | 4 |
| `--velas` | Velas de historial para entrenar | 20000 |
| `--reentrenar` | Horas entre entrenamientos | 24 |
| `--una-vez` | Calcula una vez y termina | no |

También acepta `--csv archivo.csv`, `--demo senal` y `--demo azar`.

## Cómo leer la tarjeta

- **Vidrio claro:** en el examen, el modelo superó a la referencia y el resultado medio por señal cubrió el spread.
- **Vidrio gris:** sin ventaja demostrable, o datos vencidos. No uses la señal.
- **"Con esta confianza":** cuánto acertó en el examen cuando estaba así de seguro.

El examen usa el 20 % más reciente del historial, que los modelos no ven al entrenar.

## Limitaciones

- El oro y el Nasdaq de un bróker suelen ser CFD: MT5 no da las compras y ventas reales. El delta se **estima** con velas de 1 minuto y volumen de ticks.
- Si avisa de que faltan velas de 1 minuto, sube **Herramientas > Opciones > Gráficos > Máx. barras en el gráfico**.
- El resultado descuenta el spread histórico que guarda MT5, pero no comisiones, *swap* ni deslizamiento.
- El rendimiento con datos reales aún no se ha medido.

## Prueba

`python pruebas/prueba_mt5.py` recorre todo el proceso con un MetaTrader simulado.
