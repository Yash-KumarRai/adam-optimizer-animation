"""Create the Adam animation (GIF + MP4) and key-frame screenshots.

Examples
  python animate.py                                   # default surface
  python animate.py --surface "Beale function" --lr 0.2 --noise 0.5
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from adam_core import SURFACES, run_all
from viz import make_figure, draw_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="Elongated bowl", choices=list(SURFACES))
    ap.add_argument("--lr", type=float)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--noise", type=float, default=0.0, help="std of gradient noise")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--out", default="output")
    ap.add_argument("--no-mp4", action="store_true")
    a = ap.parse_args()

    s = SURFACES[a.surface]
    lr = a.lr or s["lr"]
    steps = a.steps or s["steps"]
    res = run_all(a.surface, s["start"], lr, a.beta1, a.beta2, a.eps, steps, a.noise)
    os.makedirs(a.out, exist_ok=True)
    fig, axes = make_figure()

    def frame(t):
        draw_frame(fig, axes, res, a.surface, t, lr, a.beta1, a.beta2, a.eps)

    # key-frame screenshots for the report
    marks = [0, max(2, steps // 12), max(4, steps // 4), steps]
    for k, t in enumerate(marks, 1):
        frame(t)
        fig.savefig(os.path.join(a.out, f"frame{k}.png"), dpi=110)

    anim = FuncAnimation(fig, frame, frames=range(0, steps + 1), interval=1000 / a.fps)
    anim.save(os.path.join(a.out, "adam_animation.gif"), writer=PillowWriter(fps=a.fps))
    if not a.no_mp4:
        anim.save(os.path.join(a.out, "adam_animation.mp4"), writer=FFMpegWriter(fps=a.fps))
    print("saved to", a.out, "| frames at steps", marks)


if __name__ == "__main__":
    main()
