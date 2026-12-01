"""Calibracion del detector: ARL0 (CUSUM, chi2, contador DoS) y estudio de sensibilidad a Q."""
import json, os
from dataclasses import replace
import numpy as np
from deteccion import Cfg, simular_lote, ganancia_dc_bias, wilson

H_GRID = np.round(np.arange(4.0, 12.001, 0.1), 2)


def calibrar_h(cfg, n=200, N=100000, seed=11, objetivo=1e4):
    """Estima ARL0(h) con n corridas sin ataque (arranque en regimen, perdida natural incluida).
    ARL0_hat = exposicion/eventos (maxima verosimilitud con censura). Devuelve el menor h cuyo
    limite inferior (95 %) cumple ARL0 >= objetivo."""
    o = simular_lote(cfg, n, N, 0, h_grid=H_GRID, seed=seed)
    th = o["t_h"]
    ev = (th >= 0).sum(axis=1)
    expo = np.where(th >= 0, th + 1, N).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        arl = np.where(ev > 0, expo / ev, np.inf)
        lo = np.where(ev > 0, arl / (1 + 1.96 / np.sqrt(np.maximum(ev, 1))), 0.0)
    ok = np.where((lo >= objetivo))[0]
    h = float(H_GRID[ok[0]]) if len(ok) else float(H_GRID[-1])
    i = int(np.where(H_GRID == h)[0][0])
    res = dict(h=h, arl0=float(arl[i]), arl0_lo=float(lo[i]), eventos=int(ev[i]), n=n, N=N,
               exposicion=int(expo[i]))
    # chi2 y contador (mismas corridas)
    for nombre, t in (("chi2", o["t_chi"]), ("cnt", o["t_cnt"])):
        e_ = int((t >= 0).sum()); x_ = int(np.where(t >= 0, t + 1, N).sum())
        res[nombre] = dict(eventos=e_, exposicion=x_,
                           arl0=(x_ / e_ if e_ else None),
                           por_hora=(e_ / x_ * 36000 if x_ else None))
    return res, arl, lo, ev


def pd_bias(cfg, mult, n=1000, seed=5, k0=300, H=1000):
    o = simular_lote(cfg, n, k0 + H, k0, "bias", mult * cfg.sy, seed=seed)
    t = o["t_c"]; d = np.where(t >= 0, (t - k0) * cfg.Ts, np.nan)
    pd100 = np.mean((t >= 0) & (t - k0 < 100))
    return pd100, np.nanmedian(d)


if __name__ == "__main__":
    os.makedirs("resultados", exist_ok=True)
    base = Cfg()
    filas = []
    for q in (1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        cfg = replace(base, Q=q)
        cal, *_ = calibrar_h(cfg, n=200, N=40000)
        cfg = replace(cfg, h=cal["h"])
        p1, m1 = pd_bias(cfg, 1.0); p2, m2 = pd_bias(cfg, 2.0)
        fila = dict(Q=q, ganancia_dc=ganancia_dc_bias(cfg), h=cal["h"], arl0=cal["arl0"],
                    pd100_1s=p1, ttd_med_1s=m1, pd100_2s=p2, ttd_med_2s=m2)
        filas.append(fila); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})
    json.dump(filas, open("resultados/estudio_Q.json", "w"), indent=1)
