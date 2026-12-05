from fwi3d import Grid, forward, misfit_and_grad, make_obs, ricker, lowpass

try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:
    _ssim = None

def metrics(v, vt):
    """MAE / RMSE (m/s), relative L2 error (%) and 3D SSIM of v against the truth vt (same grid)."""
    v = np.asarray(v, np.float64); vt = np.asarray(vt, np.float64); e = v - vt
    out = dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), rel=float(100 * np.linalg.norm(e) / np.linalg.norm(vt)))
    if _ssim is not None:
        out['ssim'] = float(_ssim(vt, v, data_range=float(vt.max() - vt.min())))
    return out

# ---------------------------------------------------------------------------
# Experiment driver: models, survey, optimizers (baselines + ours), metrics.
# ---------------------------------------------------------------------------
import os, json, time, math
import numpy as np
import torch
import torch.nn.functional as F


# --------------------------- survey on three grids -------------------------
SRC_XY = (12, 36, 62, 88)          # 4 x 4 sources (100 m grid indices) = 1.2 ... 8.8 km
F0, T_REC = 2.0, 4.5               # Ricker peak (Hz), record length (s)


def build_grids(nx100=101, ny100=101, nz100=47):
    src100 = [(i, j, 2) for i in SRC_XY for j in SRC_XY]            # 200 m depth
    g50 = Grid((2 * nx100 - 1, 2 * ny100 - 1, 2 * nz100), 50.0, 0.003, int(round(T_REC / 0.003)), 20,
               [(2 * i, 2 * j, 2 * k) for i, j, k in src100], rec_k=4, rec_stride=2, rec_every=4)
    g100 = Grid((nx100, ny100, nz100), 100.0, 0.006, int(round(T_REC / 0.006)), 12,
                src100, rec_k=2, rec_stride=1, rec_every=2)
    g200 = Grid(((nx100 + 1) // 2, (ny100 + 1) // 2, (nz100 + 1) // 2), 200.0, 0.012, int(round(T_REC / 0.012)), 8,
                [(i // 2, j // 2, k // 2) for i, j, k in src100], rec_k=1, rec_stride=1, rec_every=1)
    return g50, g100, g200


def wavelet(grid, fc=None):
    w = ricker(F0, grid.dt, grid.nt)
    return lowpass(w, grid.dt, fc) if fc else w


def to200(v100):
    return v100[::2, ::2, ::2].contiguous()


def to100(v200, shape100):
    x = F.interpolate(v200[None, None], size=shape100, mode="trilinear", align_corners=True)
    return x[0, 0]


def depth_mask(grid, dev, k0=None):
    """Zero the gradient at and above the source/receiver depth (standard source-imprint mute)."""
    k0 = grid.rec_k if k0 is None else k0
    m = torch.ones(grid.shape, device=dev)
    m[:, :, :k0 + 1] = 0.0
    return m


class Problem:
    """One inversion problem on one grid: data, wavelet, mask, metric target."""

    def __init__(self, grid, dobs, wav, vtrue, devices, batch=4, ck=32, store=torch.float32):
        self.g, self.dobs, self.wav, self.vt = grid, dobs, wav, vtrue
        self.dev = devices; self.batch, self.ck, self.store = batch, ck, store
        self.mask = depth_mask(grid, devices[0])
        self.n_grad = 0; self.n_fwd = 0

    def loss_grad(self, v):
        self.n_grad += 1
        l, g = misfit_and_grad(self.g, v, self.wav, self.dobs, self.batch, self.ck, self.store, self.dev)
        return l, g * self.mask

    def loss(self, v):
        self.n_fwd += 1
        l, _ = misfit_and_grad(self.g, v, self.wav, self.dobs, self.batch, self.ck, self.store, self.dev, want_grad=False)
        return l

    def illumination(self, v):
        """Source-side illumination sum_s sum_t u_s^2 (diagonal pseudo-Hessian), one no-grad pass."""
        ill = torch.zeros(self.g.shape, device=self.dev[0])
        P = self.g.P
        for j in range(0, len(self.g.src), self.batch):
            sh = list(range(j, min(j + self.batch, len(self.g.src))))
            with torch.no_grad():
                _, il = forward(self.g, v.detach(), self.wav, sh, ck=None, illum=True)
            ill += il[P:-P, P:-P, P:-P]
        return ill


VMIN, VMAX = 1500.0, 6500.0


class Recorder:
    def __init__(self, name, vt_eval, eval_fn):
        self.name, self.vt, self.f = name, vt_eval, eval_fn
        self.t0 = time.time(); self.hist = []

    def log(self, v, loss, it, stage=""):
        vv = self.f(v)
        m = metrics(vv, self.vt)
        m.update(t=time.time() - self.t0, loss=float(loss), it=int(it), stage=stage)
        self.hist.append(m)
        print(f"[{self.name}] {stage} it {it:3d} t {m['t']:7.1f}s loss {loss:.4e} MAE {m['mae']:6.1f} SSIM {m.get('ssim', 0):.4f}", flush=True)


def run_sd(prob, v0, iters, rec, step0=100.0):
    """Baseline 1: steepest descent + backtracking line search (textbook FWI)."""
    v = v0.clone(); step = step0
    l, g = prob.loss_grad(v); rec.log(v, l, 0, "SD")
    for k in range(1, iters + 1):
        p = -g / g.abs().max()
        a = step
        for _ in range(6):
            vt = (v + a * p).clamp(VMIN, VMAX)
            lt = prob.loss(vt)
            if lt < l:
                break
            a *= 0.5
        if lt < l:
            v = vt; step = 1.5 * a
        l, g = prob.loss_grad(v); rec.log(v, l, k, "SD")
    return v


def run_lbfgs(prob, v0, max_evals, rec, first_step=100.0):
    """Baseline 2: L-BFGS (history 10) with strong-Wolfe line search, torch.optim.LBFGS."""
    x = (v0 / 1000.0).clone().requires_grad_(True)
    cache = {}
    def closure():
        v = (x.detach() * 1000.0).clamp(VMIN, VMAX)
        l, g = prob.loss_grad(v)
        x.grad = (g * 1000.0).to(x.dtype)
        rec.log(v, l, prob.n_grad, "LBFGS")
        return torch.tensor(l)
    # choose lr so that the first trial step changes the model by first_step m/s at most
    l0, g0 = prob.loss_grad((x.detach() * 1000).clamp(VMIN, VMAX)); prob.n_grad -= 1
    gk = g0 * 1000.0
    lr = (first_step / 1000.0) / (min(1.0, 1.0 / float(gk.abs().sum())) * float(gk.abs().max()))
    opt = torch.optim.LBFGS([x], lr=lr, max_iter=max_evals, max_eval=max_evals, history_size=10,
                            tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")
    opt.step(closure)
    return (x.detach() * 1000.0).clamp(VMIN, VMAX)


def gauss_smooth(g, sigma):
    if sigma <= 0:
        return g
    r = int(3 * sigma) + 1
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=g.device, dtype=g.dtype) / sigma) ** 2); k = k / k.sum()
    x = g[None, None]
    x = F.conv3d(F.pad(x, (0, 0, 0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1, 1))
    x = F.conv3d(F.pad(x, (0, 0, r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1, 1))
    x = F.conv3d(F.pad(x, (r, r, 0, 0, 0, 0), mode="replicate"), k.view(1, 1, 1, 1, -1))
    return x[0, 0]


def run_ours(stages, v0_100, rec, precond=True, smooth=True, beta=0.5):
    """Ours: frequency-matched multigrid + illumination-preconditioned, wavelength-smoothed,
    normalized heavy-ball steps (one gradient per iteration, no line search).
    stages: list of dict(prob, iters, step0, fpeak, coarse(bool))."""
    v100 = v0_100.clone()
    it_total = 0
    for si, st in enumerate(stages):
        prob = st["prob"]; coarse = st["coarse"]
        vbase = to200(v100) if coarse else v100
        v = vbase.clone()
        lam = 2179.0 / st["fpeak"]                    # shortest wavelength of the stage (m)
        sigma = (0.25 * lam / prob.g.dx) if smooth else 0.0
        if precond:
            ill = prob.illumination(v)
            ill = ill / ill.max()
            P = 1.0 / (ill + 1e-3)
        mom = torch.zeros_like(v); step0 = st["step0"]
        compose = (lambda w: (v100 + to100(w - vbase, v100.shape)).clamp(VMIN, VMAX)) if coarse else (lambda w: w)
        l, g = prob.loss_grad(v)
        rec.log(compose(v), l, it_total, f"S{si}")
        for k in range(st["iters"]):
            d = g * P if precond else g
            d = gauss_smooth(d, sigma) * prob.mask
            d = d / (d.abs().max() + 1e-30)
            mom = beta * mom + d
            step = step0 * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * k / max(1, st["iters"]))))
            vn = (v - step * mom / (mom.abs().max() + 1e-30)).clamp(VMIN, VMAX)
            ln, gn = prob.loss_grad(vn)
            it_total += 1
            if ln > 1.02 * l:               # safeguard: reject, halve the step, reset momentum
                step0 *= 0.5; mom.zero_()
            else:
                v, l, g = vn, ln, gn
            rec.log(compose(v), l, it_total, f"S{si}")
        if coarse:
            v100 = (v100 + to100(v - vbase, v100.shape)).clamp(VMIN, VMAX)
        else:
            v100 = v
    return v100
