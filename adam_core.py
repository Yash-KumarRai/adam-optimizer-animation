"""Core optimiser code for the Adam (Adaptive Moment Estimation) project.

Everything here is plain NumPy so it is easy to read, test and reuse.
Four optimisers are implemented from scratch: SGD, SGD with momentum,
RMSProp and Adam, and they all run on the same 2-D test surfaces.
"""
import warnings
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ----------------------------------------------------------------------
# Test surfaces: each has f(p), grad(p), plotting bounds, default start,
# the known minimiser and a sensible default learning rate.
# ----------------------------------------------------------------------
def _bowl_f(p):
    x, y = p
    return 0.1 * x**2 + 2.0 * y**2

def _bowl_g(p):
    x, y = p
    return np.array([0.2 * x, 4.0 * y])

def _rosen_f(p):
    x, y = p
    return (1 - x) ** 2 + 10.0 * (y - x**2) ** 2

def _rosen_g(p):
    x, y = p
    return np.array([-2 * (1 - x) - 40.0 * x * (y - x**2), 20.0 * (y - x**2)])

def _beale_f(p):
    x, y = p
    return ((1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2
            + (2.625 - x + x * y**3) ** 2)

def _beale_g(p):
    x, y = p
    a = 1.5 - x + x * y
    b = 2.25 - x + x * y**2
    c = 2.625 - x + x * y**3
    gx = 2 * a * (y - 1) + 2 * b * (y**2 - 1) + 2 * c * (y**3 - 1)
    gy = 2 * a * x + 2 * b * (2 * x * y) + 2 * c * (3 * x * y**2)
    return np.array([gx, gy])

SURFACES = {
    "Elongated bowl": dict(f=_bowl_f, grad=_bowl_g, xlim=(-5, 5), ylim=(-3, 3),
                           start=(-4.0, 2.5), opt=(0.0, 0.0), lr=0.2, steps=60),
    "Rosenbrock valley": dict(f=_rosen_f, grad=_rosen_g, xlim=(-2, 2), ylim=(-1, 3),
                              start=(-1.5, 2.0), opt=(1.0, 1.0), lr=0.1, steps=150),
    "Beale function": dict(f=_beale_f, grad=_beale_g, xlim=(-4.5, 4.5), ylim=(-4.5, 4.5),
                           start=(-2.0, -2.0), opt=(3.0, 0.5), lr=0.3, steps=120),
}

OPT_NAMES = ["SGD", "Momentum", "RMSProp", "Adam"]
OPT_COLORS = {"SGD": "#7f7f7f", "Momentum": "#2ca02c",
              "RMSProp": "#ff7f0e", "Adam": "#d62728"}


def run(opt, surface, start, lr, beta1=0.9, beta2=0.999, eps=1e-8,
        steps=50, noise=0.0, seed=0):
    """Run one optimiser and log everything needed for the animation.

    Returns a dict with arrays (index 0 is the starting point):
      path (steps+1, 2), loss (steps+1,), and for t = 1..steps:
      g, m, v, mhat, vhat, delta (each shape (steps, 2)).
    """
    s = SURFACES[surface]
    rng = np.random.default_rng(seed)           # same noise for every optimiser
    theta = np.array(start, dtype=float)
    m = np.zeros(2)
    v = np.zeros(2)
    path, loss = [theta.copy()], [s["f"](theta)]
    diverged_at = None
    log = {k: [] for k in ("g", "m", "v", "mhat", "vhat", "delta")}

    for t in range(1, steps + 1):
        if diverged_at is not None:              # frozen after blow-up
            path.append(theta.copy()); loss.append(loss[-1])
            for k in log:
                log[k].append(np.zeros(2))
            continue
        g = s["grad"](theta) + noise * rng.standard_normal(2)
        if opt == "SGD":
            delta = -lr * g
            m_, v_, mh, vh = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
        elif opt == "Momentum":
            m = beta1 * m + (1 - beta1) * g          # EMA form: same scale as SGD
            delta = -lr * m
            m_, v_, mh, vh = m.copy(), np.zeros(2), np.zeros(2), np.zeros(2)
        elif opt == "RMSProp":
            v = 0.9 * v + 0.1 * g**2
            delta = -lr * g / (np.sqrt(v) + eps)
            m_, v_, mh, vh = np.zeros(2), v.copy(), np.zeros(2), np.zeros(2)
        elif opt == "Adam":
            m = beta1 * m + (1 - beta1) * g              # 1st moment
            v = beta2 * v + (1 - beta2) * g**2           # 2nd moment
            mh = m / (1 - beta1**t)                      # bias correction
            vh = v / (1 - beta2**t)
            delta = -lr * mh / (np.sqrt(vh) + eps)
            m_, v_ = m.copy(), v.copy()
        else:
            raise ValueError(opt)
        new = theta + delta
        if (not np.all(np.isfinite(new))) or np.max(np.abs(new)) > 1e3:
            diverged_at = t                      # plain SGD can blow up: freeze it
        else:
            theta = new
        path.append(theta.copy())
        loss.append(s["f"](theta))
        for k, val in zip(log, (g, m_, v_, mh, vh, delta)):
            log[k].append(np.array(val))

    out = dict(path=np.array(path), loss=np.array(loss), diverged_at=diverged_at)
    out.update({k: np.array(val) for k, val in log.items()})
    return out


def run_all(surface, start, lr, beta1=0.9, beta2=0.999, eps=1e-8,
            steps=50, noise=0.0, seed=0):
    return {o: run(o, surface, start, lr, beta1, beta2, eps, steps, noise, seed)
            for o in OPT_NAMES}
