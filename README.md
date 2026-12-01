# Proyecto S2 — Detección de ataques FDI y DoS en el lazo en red

Análisis y Diseño de Sistemas Ciber-Físicos, UdeC 2026-2.
Integrantes: Pablo Bettancourt P., Gabriela Escalona W., Diego San Martín A., Bastián Zapata P.

## Contenido
| Archivo | Qué hace |
|---|---|
| `cps_lazo.py` | Planta (cámara térmica 1.er orden, ZOH), PI, canal `ya(k) = [1-a(k)] y(k) + d(k)` y los 4 ataques |
| `hito1_lazo_sin_ataque.py` | Hito 1: lazo cerrado sin ataque vs respuesta analítica (OE1) |
| `pruebas_basicas.py` | Plan de pruebas P1-P6 del simulador (PASA/FALLA) |
| `deteccion.py` | Detector Kalman + CUSUM, prueba chi2 y contador de DoS; simulación por lotes |
| `calibracion.py` | Calibración de h para ARL0 y estudio de sensibilidad a Q |
| `montecarlo.py` | Barridos Monte Carlo por ataque, KPIs K1-K6 y figuras |
| `resultados/` | Figuras, tablas (`barrido_*.json`, `kpis.json`) y resúmenes con fecha |

## Ejecución
```
pip install -r requirements.txt
python hito1_lazo_sin_ataque.py
python pruebas_basicas.py
python calibracion.py      # estudio de Q (opcional, ~1 min)
python montecarlo.py       # calibra h, corre barridos y genera resultados/
```

## Parámetros
tau = 50 s, K = 0,5 °C/W, T_amb = 20 °C, P_max = 100 W, sigma_y = 0,1 °C, Ts = 0,1 s.
PI con Ti = tau y Kp*K = 5 (Kp = 10 W/°C), consigna r = 28 °C.
Detector: Q = 1e-7 °C², nu = 0,5, h calibrado para ARL0 >= 1e4. Pérdida natural de paquetes 1 %.

## Convenciones
- DoS de duración L: a(k) = 1 para k0 <= k < k0 + L. El controlador mantiene la última medición válida.
- Replay: ya(k) = y(k - tau_r/Ts).
- Los ataques parten en k0 = 300 con el lazo en régimen; el CUSUM parte de 0 en k0 (retardo en el peor caso).
- P_D de bias en <= 100 muestras; de rampa y replay en <= 60 s.
