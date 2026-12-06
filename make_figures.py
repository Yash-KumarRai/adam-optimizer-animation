"""Generate the static figures and LaTeX tables used in the report.
Run:  python make_figures.py   (writes into ../report/figures and ../report)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adam_core import SURFACES, OPT_NAMES, OPT_COLORS, run, run_all

FIG = os.path.join("..", "report", "figures")
REP = os.path.join("..", "report")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# ---------- Fig A: optimiser paths on all three surfaces ----------
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (name, s) in zip(axs, SURFACES.items()):
    res = run_all(name, s["start"], s["lr"], steps=s["steps"])
    xs = np.linspace(*s["xlim"], 300); ys = np.linspace(*s["ylim"], 300)
    X, Y = np.meshgrid(xs, ys); Z = s["f"]((X, Y)); fm = s["f"](s["opt"])
    ax.contour(X, Y, Z, levels=fm + np.geomspace(0.05, np.percentile(Z - fm, 88), 16),
               cmap="Blues_r", linewidths=0.8)
    for o in OPT_NAMES:
        p = res[o]["path"]
        lab = o + (" (diverged)" if res[o]["diverged_at"] else "")
        ax.plot(p[:, 0], p[:, 1], color=OPT_COLORS[o], lw=2.2 if o == "Adam" else 1.2, label=lab)
        ax.plot(*p[-1], "o", color=OPT_COLORS[o], mec="k", ms=5)
    ax.plot(*s["opt"], "*", color="gold", mec="k", ms=14, zorder=5)
    ax.plot(*s["start"], "ks", ms=5)
    ax.set_xlim(s["xlim"]); ax.set_ylim(s["ylim"]); ax.grid(False)
    ax.set_title(f"{name} ($\\alpha$={s['lr']}, {s['steps']} steps)", fontsize=10)
    ax.set_xlabel(r"$\theta_1$"); ax.set_ylabel(r"$\theta_2$"); ax.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_paths.png", dpi=200); plt.close(fig)

# ---------- Fig B: why bias correction is needed (constant gradient g=1) ----------
t = np.arange(1, 201)
b1, b2 = 0.9, 0.999
m = 1 - b1**t            # E[m_t] when every g = 1 (m_0 = 0)
v = 1 - b2**t
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].plot(t[:60], m[:60], label=r"raw $m_t$", color="#d62728")
axs[0].plot(t[:60], m[:60] / (1 - b1**t[:60]), "--", label=r"corrected $\hat m_t$", color="#1F3864")
axs[0].set_title(r"First moment, $\beta_1=0.9$"); axs[0].set_xlabel("step t"); axs[0].legend()
axs[1].plot(t, v, label=r"raw $v_t$", color="#d62728")
axs[1].plot(t, v / (1 - b2**t), "--", label=r"corrected $\hat v_t$", color="#1F3864")
axs[1].set_title(r"Second moment, $\beta_2=0.999$"); axs[1].set_xlabel("step t"); axs[1].legend()
for a in axs: a.set_ylabel("value (true $E[g]$ = $E[g^2]$ = 1)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_bias.png", dpi=200); plt.close(fig)

# ---------- Fig C: sensitivity to the learning rate (Rosenbrock) ----------
s = SURFACES["Rosenbrock valley"]; fm = s["f"](s["opt"])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for lr in [0.01, 0.03, 0.1, 0.3, 1.0]:
    r = run("Adam", "Rosenbrock valley", s["start"], lr, steps=300)
    axs[0].semilogy(np.maximum(r["loss"] - fm, 1e-12), label=fr"$\alpha$={lr}")
axs[0].set_title("Adam on the Rosenbrock valley"); axs[0].set_xlabel("step t"); axs[0].set_ylabel("f - f*")
axs[0].legend(fontsize=8)
for o in ["SGD", "Momentum", "RMSProp", "Adam"]:
    cnt = []
    lrs = np.geomspace(0.003, 1.0, 25)
    for lr in lrs:
        r = run(o, "Rosenbrock valley", s["start"], lr, steps=300)
        gap = r["loss"][-1] - fm
        cnt.append(gap if np.isfinite(gap) and r["diverged_at"] is None else np.nan)
    axs[1].loglog(lrs, cnt, "o-", ms=3, color=OPT_COLORS[o], label=o)
axs[1].set_title("Final loss gap after 300 steps vs $\\alpha$ (missing = diverged)")
axs[1].set_xlabel(r"learning rate $\alpha$"); axs[1].set_ylabel("f - f* at t=300"); axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_lr.png", dpi=200); plt.close(fig)

# ---------- Fig D: Adam rescales each coordinate (bowl, gradients differ 20x) ----------
s = SURFACES["Elongated bowl"]
ra = run("Adam", "Elongated bowl", s["start"], 0.2, steps=30)
rs = run("SGD", "Elongated bowl", s["start"], 0.2, steps=30)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, r, ttl in zip(axs, [rs, ra], ["SGD", "Adam"]):
    ax.plot(np.arange(1, 31), np.abs(r["delta"][:, 0]), label=r"$|\Delta\theta_1|$", color="#1F3864")
    ax.plot(np.arange(1, 31), np.abs(r["delta"][:, 1]), label=r"$|\Delta\theta_2|$", color="#ff7f0e")
    ax.set_title(f"{ttl}: step size per coordinate"); ax.set_xlabel("step t"); ax.legend()
axs[0].set_ylabel("|step|")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_stepsize.png", dpi=200); plt.close(fig)

# ---------- Worked example (hand-checkable): f = th1^2 + 10 th2^2 ----------
alpha, B1, B2, eps = 0.1, 0.9, 0.999, 1e-8
th = np.array([1.0, 1.0]); m = np.zeros(2); v = np.zeros(2)
rows = []
for t in range(1, 4):
    g = np.array([2 * th[0], 20 * th[1]])
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g**2
    mh = m / (1 - B1**t); vh = v / (1 - B2**t)
    new = th - alpha * mh / (np.sqrt(vh) + eps)
    rows.append((t, th.copy(), g, m.copy(), v.copy(), mh, vh, new.copy()))
    th = new
f = lambda p: p[0]**2 + 10 * p[1]**2
def c(x): return f"{x:.4f}"
lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"\textbf{Quantity} & $t=0$ & $t=1$ & $t=2$ & $t=3$ \\ \midrule"]
lines.append(r"$\theta_{t-1}$ (before step) & -- & " + " & ".join(f"$({r[1][0]:.4f},\\,{r[1][1]:.4f})$" for r in rows) + r" \\")
for name, idx, fmt in [(r"$g_t$", 2, "{:.4f}"), (r"$m_t$", 3, "{:.4f}"), (r"$v_t$", 4, "{:.4f}"),
                       (r"$\hat m_t$", 5, "{:.4f}"), (r"$\hat v_t$", 6, "{:.4f}")]:
    lines.append(name + " & -- & " + " & ".join(f"$({fmt.format(r[idx][0])},\\,{fmt.format(r[idx][1])})$" for r in rows) + r" \\")
lines.append(r"$\theta_t$ (after step) & $(1.0000,\,1.0000)$ & " + " & ".join(f"$({r[7][0]:.4f},\\,{r[7][1]:.4f})$" for r in rows) + r" \\")
lines.append(r"$f(\theta_t)$ & " + f"{f(np.array([1.0,1.0])):.4f} & " + " & ".join(f"{f(r[7]):.4f}" for r in rows) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(REP, "worked_table.tex"), "w").write("\n".join(lines))
for r in rows: print(r[0], np.round(r[2],4), np.round(r[3],4), np.round(r[4],5), np.round(r[5],4), np.round(r[6],4), np.round(r[7],4))

# ---------- Results table: steps to reach f - f* < 1e-2 ----------
out = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
       r"\textbf{Surface} & \textbf{SGD} & \textbf{Momentum} & \textbf{RMSProp} & \textbf{Adam} \\ \midrule"]
for name, s in SURFACES.items():
    res = run_all(name, s["start"], s["lr"], steps=300)
    fm = s["f"](s["opt"]); cells = []
    for o in OPT_NAMES:
        gap = res[o]["loss"] - fm
        idx = np.where(gap < 1e-2)[0]
        cells.append("diverged" if res[o]["diverged_at"] else (str(idx[0]) if len(idx) else r"$>300$"))
    out.append(f"{name} ($\\alpha$={s['lr']}) & " + " & ".join(cells) + r" \\")
    print(name, cells)
out += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(REP, "results_table.tex"), "w").write("\n".join(out))
