"""Monte Carlo del detector Kalman + CUSUM (vs chi2): calibracion de ARL0, curvas P_D/TTD por ataque y KPIs K1-K6.
Uso: python montecarlo.py   (genera figuras y tablas en resultados/)"""
import json, os, time
from dataclasses import replace
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from deteccion import Cfg, simular_lote, ganancia_dc_bias, wilson, DetectorEscalar
from calibracion import calibrar_h, H_GRID

OUT = "resultados"; os.makedirs(OUT, exist_ok=True)
NREP = 500; K0 = 300
cfg0 = Cfg(Q=1e-7)

# ---------------- 1. Calibracion de h (OE2) y blancura de la innovacion ----------------
cal, arl, lo, ev = calibrar_h(cfg0, n=200, N=100000, seed=11)
cfg = replace(cfg0, h=cal["h"])
o = simular_lote(cfg, 20, 20000, 0, guardar=True, seed=21)
e, a = o["e"], o["a"].astype(bool)
ok1 = (~a[:-1]) & (~a[1:]); ok10 = (~a[:-10]) & (~a[10:])
blancura = dict(media=float(e[~a].mean()), var=float(e[~a].var()),
                ac1=float(np.mean(e[:-1][ok1] * e[1:][ok1])), ac10=float(np.mean(e[:-10][ok10] * e[10:][ok10])),
                muestras=int((~a).sum()))

# ---------------- 2. Barridos ----------------
def barrido(atq, mags, H, wm=0.0, tau_r=0.0, seed=2):
    m = np.repeat(mags, NREP); w = np.repeat(np.broadcast_to(wm, (len(mags),)), NREP)
    if atq == "replay":
        m = np.full(len(mags) * NREP, tau_r)
    o = simular_lote(cfg, len(m), K0 + H, K0, atq, m, wm=w, seed=seed)
    filas = []
    for i, mg in enumerate(mags):
        s = slice(i * NREP, (i + 1) * NREP); fila = dict(mag=float(mg))
        for nom, t in (("cusum", o["t_c"][s]), ("chi2", o["t_chi"][s]), ("cnt", o["t_cnt"][s])):
            det = t >= 0; d = np.where(det, (t - K0) * cfg.Ts, np.inf)
            fila[f"pd_{nom}"] = float(det.mean()); fila[f"pd100_{nom}"] = float((det & (t - K0 < 100)).mean())
            fila[f"lo_{nom}"], fila[f"hi_{nom}"] = [float(v) for v in wilson(det.sum(), NREP)]
            fila[f"ttd_med_{nom}"] = float(np.median(d)); fila[f"ttd_p90_{nom}"] = float(np.percentile(d, 90, method="higher"))
        fila["rms_T"] = float(o["rms_T"][s].mean()); fila["rms_u"] = float(o["rms_u"][s].mean())
        filas.append(fila)
    return filas

sy = cfg.sy
bias_mult = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5]); bias = barrido("bias", bias_mult * sy, 1000)
ramp_vals = np.array([0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.02, 0.03, 0.05])
ramp = barrido("rampa", ramp_vals, 600, seed=3)
Ls = np.arange(1, 21); dos = barrido("dos", Ls.astype(float), 100, seed=4)
wms = np.array([0, 0.5, 1, 2, 3, 5, 8.0]); rep = barrido("replay", wms, 600, wm=wms, tau_r=10.0, seed=5)
base = simular_lote(cfg, 2000, K0 + 600, K0, "ninguno", seed=6)       # falsa alarma base en 60 s
fa60 = dict(cusum=float((base["t_c"] >= 0).mean()), chi2=float((base["t_chi"] >= 0).mean()))
for nom, f in (("bias", bias), ("rampa", ramp), ("dos", dos), ("replay", rep)):
    with open(f"{OUT}/barrido_{nom}.json", "w") as fh: json.dump(f, fh, indent=1)

def dmin(filas, clave, lim=0.95):
    for f in filas:
        if f[clave] >= lim: return f["mag"]
    return None

# ---------------- 3. KPIs ----------------
D = DetectorEscalar(cfg); ya_s, u_s = o["ya"][:, 0], o["u"][:, 0]; a_s = o["a"][:, 0].astype(bool)
reps = 5; t0 = time.perf_counter()
for _ in range(reps):
    D = DetectorEscalar(cfg)
    for k in range(len(ya_s)): D.paso(ya_s[k], u_s[k], bool(a_s[k]))
t_paso = (time.perf_counter() - t0) / (reps * len(ya_s))
i1 = [i for i, m in enumerate(bias_mult) if m == 1][0]; i2 = [i for i, m in enumerate(bias_mult) if m == 2][0]
arl0 = cal["arl0"]
kpi = dict(
    fecha=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), Q=cfg.Q, nu=cfg.nu, h=cfg.h, nrep=NREP,
    ganancia_dc_bias=ganancia_dc_bias(cfg), calibracion=cal, blancura=blancura, falsa_alarma_60s=fa60,
    K1=dict(pd100_2s_cusum=bias[i2]["pd100_cusum"], pd100_2s_chi2=bias[i2]["pd100_chi2"]),
    K2=dict(arl0=arl0, arl0_lo=cal["arl0_lo"], FAR_h=3600 / (arl0 * cfg.Ts), FAR_h_peor=3600 / (cal["arl0_lo"] * cfg.Ts),
            chi2_arl0=cal["chi2"]["arl0"], contador_por_hora=cal["cnt"]["por_hora"]),
    K3=dict(med_1s=bias[i1]["ttd_med_cusum"], p90_1s=bias[i1]["ttd_p90_cusum"],
            med_2s=bias[i2]["ttd_med_cusum"], p90_2s=bias[i2]["ttd_p90_cusum"],
            med_1s_chi2=bias[i1]["ttd_med_chi2"], med_2s_chi2=bias[i2]["ttd_med_chi2"]),
    K4=dict(bias_cusum=dmin([dict(mag=f["mag"], v=f["pd100_cusum"]) for f in bias], "v"),
            bias_chi2=dmin([dict(mag=f["mag"], v=f["pd100_chi2"]) for f in bias], "v"),
            rampa_cusum=dmin(ramp, "pd_cusum"), rampa_chi2=dmin(ramp, "pd_chi2"),
            replay_sin_wm=rep[0]["pd_cusum"], replay_wm_min_W=dmin(rep, "pd_cusum")),
    K5=dict(cobertura={int(l): f["pd_cnt"] for l, f in zip(Ls, dos)}, ttd_s=float(dos[5]["ttd_med_cnt"])),
    K6=dict(t_paso_ms=t_paso * 1e3),
)
json.dump(kpi, open(f"{OUT}/kpis.json", "w"), indent=1)

# ---------------- 4. Figuras ----------------
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.titlesize": 9.5})
C1, C2 = "#1f5fa8", "#c0392b"
# 4a calibracion + estudio de Q
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
hh = H_GRID; kk = cfg.nu; bb = hh + 1.166
siegmund = 0.5 * (np.exp(2 * kk * bb) - 2 * kk * bb - 1) / (2 * kk * kk)
ok = np.isfinite(arl)
ax[0].semilogy(hh[ok], arl[ok], color=C1, label="Monte Carlo (200 corridas)")
ax[0].fill_between(hh[ok], lo[ok], arl[ok] * (2 - lo[ok] / np.maximum(arl[ok], 1e-9)), color=C1, alpha=0.15)
ax[0].semilogy(hh, siegmund, "--", color="gray", label="aprox. de Siegmund")
ax[0].axhline(1e4, color="k", ls=":", lw=1); ax[0].axvline(cfg.h, color=C2, lw=1, label=f"h elegido = {cfg.h:g}")
ax[0].set_xlim(5, 10); ax[0].set_ylim(10, 1e6); ax[0].set_xlabel("Umbral h"); ax[0].set_ylabel("ARL$_0$ [muestras]")
ax[0].set_title("(a) Calibración de ARL$_0$"); ax[0].legend(fontsize=7.5)
est = json.load(open(f"{OUT}/estudio_Q.json")); Qs = [f["Q"] for f in est]
ax[1].semilogx(Qs, [f["pd100_1s"] for f in est], "o-", color=C1, label="$P_D$ bias 1$\\sigma_y$")
ax[1].semilogx(Qs, [f["pd100_2s"] for f in est], "s-", color="#2f6b2f", label="$P_D$ bias 2$\\sigma_y$")
ax[1].semilogx(Qs, [f["ganancia_dc"] for f in est], "^--", color="gray", label="ganancia DC bias → innovación")
ax[1].axhline(0.95, color="k", ls=":", lw=1); ax[1].axvline(cfg.Q, color=C2, lw=1, label=f"Q elegido = {cfg.Q:g}")
ax[1].set_xlabel("Q del filtro de Kalman [°C²]"); ax[1].set_ylabel("$P_D$ (≤ 100 muestras) / ganancia"); ax[1].set_ylim(0, 1.05)
ax[1].set_title("(b) El Kalman absorbe el bias si Q es grande"); ax[1].legend(fontsize=7.5, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_calibracion.png", dpi=200); plt.close(fig)

# 4b bias y rampa
def curva(axx, x, filas, clave, **kw):
    v = np.array([f[clave] for f in filas], float)
    if clave.startswith("ttd"): v = np.maximum(v, cfg.Ts / 2)   # TTD = 0 (misma muestra) se grafica en Ts/2
    axx.plot(x, v, **kw)
fig, ax = plt.subplots(2, 2, figsize=(9, 6))
xb = bias_mult
curva(ax[0, 0], xb, bias, "pd100_cusum", marker="o", color=C1, label="Kalman + CUSUM")
curva(ax[0, 0], xb, bias, "pd100_chi2", marker="s", color=C2, label="$\\chi^2$ (1 muestra)")
ax[0, 0].axhline(0.95, color="k", ls=":", lw=1); ax[0, 0].set_xlabel("Bias $b/\\sigma_y$"); ax[0, 0].set_ylabel("$P_D$ (≤ 100 muestras)")
ax[0, 0].set_title("(a) Bias: probabilidad de detección"); ax[0, 0].legend(fontsize=8)
curva(ax[0, 1], xb, bias, "ttd_med_cusum", marker="o", color=C1, label="CUSUM (mediana)")
curva(ax[0, 1], xb, bias, "ttd_p90_cusum", marker="o", ls="--", color=C1, alpha=0.6, label="CUSUM (p90)")
curva(ax[0, 1], xb, bias, "ttd_med_chi2", marker="s", color=C2, label="$\\chi^2$ (mediana)")
ax[0, 1].set_yscale("log"); ax[0, 1].set_ylim(0.05, 120); ax[0, 1].set_xlabel("Bias $b/\\sigma_y$"); ax[0, 1].set_ylabel("Retardo TTD [s]")
ax[0, 1].set_title("(b) Bias: retardo de detección"); ax[0, 1].legend(fontsize=8)
curva(ax[1, 0], ramp_vals, ramp, "pd_cusum", marker="o", color=C1, label="Kalman + CUSUM")
curva(ax[1, 0], ramp_vals, ramp, "pd_chi2", marker="s", color=C2, label="$\\chi^2$ (1 muestra)")
ax[1, 0].axhline(0.95, color="k", ls=":", lw=1); ax[1, 0].axhline(fa60["cusum"], color="gray", ls="--", lw=1, label="falsa alarma base (60 s)")
ax[1, 0].set_xscale("log"); ax[1, 0].set_xlabel("Pendiente $\\rho$ [°C/s]"); ax[1, 0].set_ylabel("$P_D$ (≤ 60 s)")
ax[1, 0].set_title("(c) Rampa: probabilidad de detección"); ax[1, 0].legend(fontsize=8)
curva(ax[1, 1], ramp_vals, ramp, "ttd_med_cusum", marker="o", color=C1, label="CUSUM (mediana)")
curva(ax[1, 1], ramp_vals, ramp, "ttd_med_chi2", marker="s", color=C2, label="$\\chi^2$ (mediana)")
ax[1, 1].set_xscale("log"); ax[1, 1].set_yscale("log"); ax[1, 1].set_ylim(1, 100)
ax[1, 1].set_xlabel("Pendiente $\\rho$ [°C/s]"); ax[1, 1].set_ylabel("Retardo TTD [s]")
ax[1, 1].set_title("(d) Rampa: retardo de detección"); ax[1, 1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_bias_rampa.png", dpi=200); plt.close(fig)

# 4c DoS y replay
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
ax[0].step(Ls, [f["pd_cnt"] for f in dos], where="mid", color=C1, marker="o", ms=4)
ax[0].axvline(2.5, color="gray", ls=":", lw=1); ax[0].set_xlabel("Duración de la ráfaga $L$ [muestras]"); ax[0].set_ylabel("Cobertura")
ax[0].set_title("(a) DoS: contador de pérdidas ($L_{min}=3$)"); ax[0].set_ylim(-0.05, 1.05)
curva(ax[1], wms, rep, "pd_cusum", marker="o", color=C1, label="Kalman + CUSUM")
curva(ax[1], wms, rep, "pd_chi2", marker="s", color=C2, label="$\\chi^2$")
ax[1].axhline(0.95, color="k", ls=":", lw=1); ax[1].axhline(fa60["cusum"], color="gray", ls="--", lw=1, label="falsa alarma base")
ax[1].set_xlabel("Amplitud del watermark $\\sigma_w$ [W]"); ax[1].set_ylabel("$P_D$ (≤ 60 s)"); ax[1].set_title("(b) Replay ($\\tau_r$ = 10 s)"); ax[1].legend(fontsize=7.5)
ax[2].plot(wms, [f["rms_T"] for f in rep], "o-", color="#2f6b2f", label="RMS$(T-r)$ [°C]")
ax[2].axhline(cfg.sy, color="gray", ls="--", lw=1, label="$\\sigma_y$")
ax[2].set_xlabel("Amplitud del watermark $\\sigma_w$ [W]"); ax[2].set_ylabel("RMS$(T-r)$ [°C]"); ax[2].set_title("(c) Costo del watermark en el lazo"); ax[2].legend(fontsize=7.5, loc="center left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_dos_replay.png", dpi=200); plt.close(fig)

# ---------------- 5. Resumen de texto ----------------
f = lambda v, d=3: "n/d" if v is None else f"{v:.{d}g}"
txt = f"""Resultados Monte Carlo - {kpi['fecha']}
Configuracion: Q = {cfg.Q:g} °C^2, nu = {cfg.nu}, h = {cfg.h} (calibrado), {NREP} replicas por punto, k0 = {K0}, Ts = {cfg.Ts} s
Calibracion: ARL0 = {cal['arl0']:.0f} (IC95 inferior {cal['arl0_lo']:.0f}) con {cal['n']} corridas x {cal['N']} muestras, {cal['eventos']} alarmas
Blancura de e(k): media {blancura['media']:+.4f}, var {blancura['var']:.4f}, autocorr lag1 {blancura['ac1']:+.4f}, lag10 {blancura['ac10']:+.4f}
chi2 (alpha=1e-4): ARL0 = {f(cal['chi2']['arl0'],4)}; contador DoS: {f(cal['cnt']['por_hora'])} falsas alarmas/h (teorico 0.036)
K1  P_D(bias 2 sigma_y, <=100 muestras): CUSUM {kpi['K1']['pd100_2s_cusum']:.3f} | chi2 {kpi['K1']['pd100_2s_chi2']:.3f}   meta >= 0.95
K2  FAR = {kpi['K2']['FAR_h']:.2f} alarmas/h (peor caso IC: {kpi['K2']['FAR_h_peor']:.2f})   meta <= 3.6
K3  TTD bias 1 sigma_y: mediana {kpi['K3']['med_1s']:.1f} s, p90 {kpi['K3']['p90_1s']:.1f} s (meta mediana <= 2 s) | bias 2 sigma_y: mediana {kpi['K3']['med_2s']:.1f} s, p90 {kpi['K3']['p90_2s']:.1f} s (meta <= 1 s)
K4  delta_min bias (P_D>=0.95 en <=100 muestras): CUSUM {f(kpi['K4']['bias_cusum']/sy if kpi['K4']['bias_cusum'] else None)} sigma_y = {f(kpi['K4']['bias_cusum'])} °C | chi2 {f(kpi['K4']['bias_chi2']/sy if kpi['K4']['bias_chi2'] else None)} sigma_y
K4  delta_min rampa (<=60 s): CUSUM {f(kpi['K4']['rampa_cusum'])} °C/s | chi2 {f(kpi['K4']['rampa_chi2'])} °C/s   (meta <= 0.05)
K4  replay: P_D sin watermark = {kpi['K4']['replay_sin_wm']:.3f} (falsa alarma base {fa60['cusum']:.3f}); watermark minimo con P_D>=0.95: {f(kpi['K4']['replay_wm_min_W'])} W
K5  cobertura DoS: L=1: {dos[0]['pd_cnt']:.2f}, L=2: {dos[1]['pd_cnt']:.2f}, L>=3: min {min(f_['pd_cnt'] for f_ in dos[2:]):.2f}; TTD del contador = {kpi['K5']['ttd_s']:.1f} s
K6  tiempo por muestra (Kalman + CUSUM, Python escalar) = {kpi['K6']['t_paso_ms']*1e3:.1f} microsegundos = {kpi['K6']['t_paso_ms']:.4f} ms   meta <= 10 ms
"""
open(f"{OUT}/resultados_montecarlo.txt", "w", encoding="utf-8").write(txt); print(txt)
