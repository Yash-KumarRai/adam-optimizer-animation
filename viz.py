"""Drawing code shared by the Matplotlib animation and the Streamlit app."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from adam_core import SURFACES, OPT_NAMES, OPT_COLORS

NAVY = "#1F3864"


def make_figure():
    fig = plt.figure(figsize=(13, 7.4))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.3, 1],
                  height_ratios=[1, 0.85, 1.35], hspace=0.6, wspace=0.2,
                  left=0.05, right=0.985, top=0.9, bottom=0.07)
    axes = dict(contour=fig.add_subplot(gs[:, 0]), loss=fig.add_subplot(gs[0, 1]),
                bars=fig.add_subplot(gs[1, 1]), text=fig.add_subplot(gs[2, 1]))
    return fig, axes


def _fmt(v):
    return "(" + ", ".join(f"{x:+.4f}" for x in v) + ")"


def draw_frame(fig, axes, res, surface, t, lr, beta1, beta2, eps, show_others=True):
    s = SURFACES[surface]
    for ax in axes.values():
        ax.clear()

    # ---------------- contour + trajectories ----------------
    ax = axes["contour"]
    xs = np.linspace(*s["xlim"], 300)
    ys = np.linspace(*s["ylim"], 300)
    X, Y = np.meshgrid(xs, ys)
    Z = s["f"]((X, Y))
    fmin = s["f"](s["opt"])
    levels = fmin + np.geomspace(0.05, np.percentile(Z - fmin, 88), 18)
    ax.contour(X, Y, Z, levels=levels, cmap="Blues_r", linewidths=0.9)
    ax.plot(*s["opt"], marker="*", ms=16, color="gold", mec="k", zorder=5)
    ax.annotate("minimum", s["opt"], xytext=(6, 8), textcoords="offset points", fontsize=9)
    names = OPT_NAMES if show_others else ["Adam"]
    for o in names:
        p = res[o]["path"][: t + 1]
        lw = 2.4 if o == "Adam" else 1.3
        dv = res[o]["diverged_at"]
        lab = o + (" (diverged)" if dv is not None and t >= dv else "")
        ax.plot(p[:, 0], p[:, 1], "-", color=OPT_COLORS[o], lw=lw, alpha=0.9, label=lab,
                zorder=3 if o != "Adam" else 4)
        ax.plot(*p[-1], "o", color=OPT_COLORS[o], ms=8 if o == "Adam" else 6,
                mec="k", zorder=6)
    ax.plot(*res["Adam"]["path"][0], "s", color="k", ms=7, zorder=6)
    ax.annotate("start", res["Adam"]["path"][0], xytext=(6, -14),
                textcoords="offset points", fontsize=9)
    ax.set_xlim(s["xlim"]); ax.set_ylim(s["ylim"])
    ax.set_xlabel(r"$\theta_1$"); ax.set_ylabel(r"$\theta_2$")
    ax.set_title(f"{surface}: optimiser paths after t = {t} steps", fontsize=11, color=NAVY)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # ---------------- loss curves ----------------
    ax = axes["loss"]
    for o in names:
        L = res[o]["loss"][: t + 1] - fmin
        ax.semilogy(np.arange(t + 1), np.maximum(L, 1e-12), color=OPT_COLORS[o],
                    lw=2.2 if o == "Adam" else 1.3, label=o)
    n = len(res["Adam"]["loss"]) - 1
    ax.set_xlim(0, n)
    allL = np.concatenate([res[o]["loss"] - fmin for o in names])
    ax.set_ylim(max(allL[allL > 0].min() * 0.5, 1e-7), min(allL.max(), 1e3) * 3)
    ax.set_xlabel("step t"); ax.set_ylabel("f(θ) − f*")
    ax.set_title("Loss above the minimum (log scale)", fontsize=10, color=NAVY)
    ax.grid(alpha=0.3)

    # ---------------- per-coordinate step sizes ----------------
    ax = axes["bars"]
    if t >= 1:
        a = np.abs(res["Adam"]["delta"][t - 1])
        sg = np.abs(res["SGD"]["delta"][t - 1])
        w = 0.35
        ax.bar(np.arange(2) - w / 2, sg, w, color=OPT_COLORS["SGD"], label="SGD step |Δθ|")
        ax.bar(np.arange(2) + w / 2, a, w, color=OPT_COLORS["Adam"], label="Adam step |Δθ|")
        ax.axhline(lr, color=NAVY, ls="--", lw=1)
        ax.text(1.45, lr * 1.02, "α", color=NAVY, va="bottom", ha="right", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([r"$\theta_1$", r"$\theta_2$"])
    ax.set_title("Size of this step, per coordinate", fontsize=10, color=NAVY)
    if t >= 1:
        ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.82))
    ax.grid(alpha=0.3, axis="y")

    # ---------------- step-by-step labels ----------------
    ax = axes["text"]
    ax.axis("off")
    A = res["Adam"]
    if t == 0:
        txt = ("Press play / move the step slider.\n\n"
               "Each Adam step does five things:\n"
               "  1. compute gradient   g_t\n"
               "  2. update 1st moment  m_t = β1 m + (1-β1) g\n"
               "  3. update 2nd moment  v_t = β2 v + (1-β2) g²\n"
               "  4. bias-correct       m̂ = m/(1-β1^t), v̂ = v/(1-β2^t)\n"
               "  5. move               θ ← θ − α m̂ /(√v̂ + ε)")
    else:
        i = t - 1
        txt = (f"Adam, step t = {t}   (α={lr}, β1={beta1}, β2={beta2})\n"
               f"1. gradient      g  = {_fmt(A['g'][i])}\n"
               f"2. 1st moment    m  = {_fmt(A['m'][i])}\n"
               f"3. 2nd moment    v  = {_fmt(A['v'][i])}\n"
               f"4. bias-correct  m̂  = {_fmt(A['mhat'][i])}\n"
               f"                 v̂  = {_fmt(A['vhat'][i])}\n"
               f"5. step  Δθ = −α m̂/(√v̂+ε) = {_fmt(A['delta'][i])}\n"
               f"   new θ = {_fmt(A['path'][t])}    loss = {A['loss'][t]:.5f}")
    ax.text(0.0, 1.0, txt, va="top", ha="left", family="monospace", fontsize=8.6,
            bbox=dict(boxstyle="round", fc="#EAF1FB", ec=NAVY, lw=0.8),
            transform=ax.transAxes)
    fig.suptitle("Adam (Adaptive Moment Estimation): step-by-step on a 2-D loss surface",
                 fontsize=14, color=NAVY, fontweight="bold")
