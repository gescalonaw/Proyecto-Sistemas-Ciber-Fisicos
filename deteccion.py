"""Detector Kalman + CUSUM (y chi2 de referencia) sobre el lazo en red del proyecto S2.

Simulacion vectorizada por lotes: n replicas independientes avanzan en paralelo.
Misma dinamica que cps_lazo.py (planta 1.er orden exacta ZOH + PI con anti-windup),
pero arrancando en regimen permanente (T = r) para medir ataques sobre un lazo estacionario.
"""
from dataclasses import dataclass
from math import exp, sqrt
import numpy as np

CHI2_1_1E4 = 15.136705   # chi2.ppf(1 - 1e-4, df = 1): umbral de e^2 para alpha = 1e-4 (ARL0 = 1e4)


@dataclass(frozen=True)
class Cfg:
    tau: float = 50.0
    K: float = 0.5
    Tamb: float = 20.0
    Pmax: float = 100.0
    sy: float = 0.1          # sigma_y [°C]
    Ts: float = 0.1          # [s]
    Kp: float = 10.0
    Ti: float = 50.0
    r: float = 28.0
    Q: float = 1e-8          # varianza de proceso del filtro de Kalman [°C^2]
    nu: float = 0.5          # holgura del CUSUM (en unidades de la innovacion normalizada)
    h: float = 8.0           # umbral del CUSUM
    p_loss: float = 0.01     # perdida natural de paquetes en operacion normal
    Lmin: int = 3            # rafaga minima que dispara el contador de DoS


def p_estacionaria(ad, Q, R):
    """Covarianza a priori estacionaria del Kalman escalar (solucion cerrada de la DARE)."""
    c = R * (1 - ad * ad) - Q
    return (-c + sqrt(c * c + 4 * Q * R)) / 2


def ganancia_dc_bias(cfg):
    """Fraccion de un bias constante d que se ve en la innovacion en regimen permanente."""
    ad = exp(-cfg.Ts / cfg.tau); R = cfg.sy ** 2
    P = p_estacionaria(ad, cfg.Q, R); L = P / (P + R)
    return (1 - ad) / (1 - ad + ad * L)


def simular_lote(cfg, n, N, k0, ataque="ninguno", mag=0.0, wm=0.0, seed=0,
                 h_grid=None, guardar=False, p_loss=None):
    """Simula n replicas de N muestras. El ataque comienza en k0 (CUSUM, chi2 y contador
    se evaluan desde k0; el CUSUM parte en 0 en k0). mag y wm pueden ser escalares o arreglos (n,).
    ataque: ninguno | bias [°C] | rampa [°C/s] | dos [muestras] | replay [s]. wm: watermark [W]."""
    rng = np.random.default_rng(seed)
    ad = exp(-cfg.Ts / cfg.tau); bd = cfg.K * (1 - ad); R = cfg.sy ** 2
    P0 = p_estacionaria(ad, cfg.Q, R)
    mag = np.broadcast_to(np.asarray(mag, float), (n,)).copy()
    wm = np.broadcast_to(np.asarray(wm, float), (n,)).copy()
    ploss = cfg.p_loss if p_loss is None else p_loss
    xss = cfg.r - cfg.Tamb
    x = np.full(n, xss); I = np.full(n, xss / cfg.K); xh = x.copy(); P = np.full(n, P0)
    ya_last = np.full(n, cfg.r)
    cnt = np.zeros(n, int); gp = np.zeros(n); gm = np.zeros(n)
    t_c = np.full(n, -1); t_chi = np.full(n, -1); t_cnt = np.full(n, -1)
    if h_grid is not None:
        t_h = np.full((len(h_grid), n), -1); M = np.zeros(n)
    yhist = np.empty((N, n)) if ataque == "replay" else None
    lag = np.round(mag / cfg.Ts).astype(int)
    idx = np.arange(n)
    sT2 = np.zeros(n); su2 = np.zeros(n); uss = xss / cfg.K
    if guardar:
        G = {k: np.empty((N, n)) for k in ("e", "ya", "u", "a")}
    for k in range(N):
        y = x + cfg.Tamb + cfg.sy * rng.standard_normal(n)
        if yhist is not None:
            yhist[k] = y
        a = rng.random(n) < ploss
        d = 0.0; base = y
        if k >= k0:
            if ataque == "bias":
                d = mag
            elif ataque == "rampa":
                d = mag * cfg.Ts * (k - k0)
            elif ataque == "dos":
                a = a | (k < k0 + mag)
            elif ataque == "replay":
                base = yhist[np.maximum(0, k - lag), idx]
        ya = np.where(a, 0.0, base) + d
        # controlador (mantiene la ultima medicion valida si hay perdida)
        yc = np.where(a, ya_last, ya); ya_last = yc
        ec = cfg.r - yc
        u_raw = cfg.Kp * ec + I
        u_c = np.clip(u_raw, 0.0, cfg.Pmax)
        I = I + (u_raw == u_c) * cfg.Kp / cfg.Ti * cfg.Ts * ec
        u = np.clip(u_c + wm * rng.standard_normal(n), 0.0, cfg.Pmax) if wm.any() else u_c
        # detector: Kalman
        nu_k = (ya - cfg.Tamb) - xh
        S = P + R
        e = nu_k / np.sqrt(S)
        upd = ~a
        Lk = P / S
        xp = xh + upd * Lk * nu_k
        Pp = P * (1 - upd * Lk)
        cnt = np.where(a, cnt + 1, 0)
        if k >= k0:
            gp = np.where(upd, np.maximum(0.0, gp + e - cfg.nu), gp)
            gm = np.where(upd, np.maximum(0.0, gm - e - cfg.nu), gm)
            Gm = np.maximum(gp, gm)
            t_c[(Gm > cfg.h) & (t_c < 0)] = k
            t_chi[(e * e > CHI2_1_1E4) & upd & (t_chi < 0)] = k
            t_cnt[(cnt >= cfg.Lmin) & (t_cnt < 0)] = k
            if h_grid is not None:
                M = np.maximum(M, Gm)
                t_h[(t_h < 0) & (M[None, :] > h_grid[:, None])] = k
            sT2 += (x - xss) ** 2; su2 += (u - uss) ** 2
        if guardar:
            G["e"][k] = e; G["ya"][k] = ya; G["u"][k] = u; G["a"][k] = a
        xh = ad * xp + bd * u
        P = ad * ad * Pp + cfg.Q
        x = ad * x + bd * u
    out = dict(t_c=t_c, t_chi=t_chi, t_cnt=t_cnt, k0=k0, N=N,
               rms_T=np.sqrt(sT2 / max(1, N - k0)), rms_u=np.sqrt(su2 / max(1, N - k0)))
    if h_grid is not None:
        out["t_h"] = t_h
    if guardar:
        out.update(G)
    return out


def wilson(k, n, z=1.96):
    """Intervalo de Wilson para una proporcion k/n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - w, c + w


class DetectorEscalar:
    """Misma logica que el lote, muestra a muestra (para medir el costo computacional K6)."""
    def __init__(self, cfg):
        self.c = cfg
        self.ad = exp(-cfg.Ts / cfg.tau); self.bd = cfg.K * (1 - self.ad); self.R = cfg.sy ** 2
        self.P = p_estacionaria(self.ad, cfg.Q, self.R)
        self.xh = cfg.r - cfg.Tamb
        self.gp = self.gm = 0.0; self.cnt = 0

    def paso(self, ya, u, perdida):
        c = self.c
        if perdida:
            self.cnt += 1; xp, Pp, e = self.xh, self.P, 0.0
        else:
            self.cnt = 0
            nu_k = (ya - c.Tamb) - self.xh
            S = self.P + self.R
            e = nu_k / sqrt(S); L = self.P / S
            xp = self.xh + L * nu_k; Pp = self.P * (1 - L)
            self.gp = max(0.0, self.gp + e - c.nu); self.gm = max(0.0, self.gm - e - c.nu)
        self.xh = self.ad * xp + self.bd * u
        self.P = self.ad * self.ad * Pp + c.Q
        return e, (self.gp > c.h or self.gm > c.h), (self.cnt >= c.Lmin)
