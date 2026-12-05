
# ---------------------------------------------------------------------------
# fwi3d: 3D acoustic time-domain FWI in PyTorch (GPU), adjoint by autograd with
# time-chunk checkpointing. Written for the Kaggle hackathon
# "Three-Dimensional Full Waveform Inversion Optimization". MIT licence.
# ---------------------------------------------------------------------------
import math, time, threading
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

C4 = (-2.5, 4.0 / 3.0, -1.0 / 12.0)  # 4th-order 2nd-derivative stencil


def lap4(u):
    """4th-order 3D Laplacian (without 1/dx^2) on the interior; zero 2-cell rim."""
    c0, c1, c2 = C4
    i = u[:, 2:-2, 2:-2, 2:-2]
    L = (3 * c0) * i
    L = L + c1 * (u[:, 3:-1, 2:-2, 2:-2] + u[:, 1:-3, 2:-2, 2:-2]
                  + u[:, 2:-2, 3:-1, 2:-2] + u[:, 2:-2, 1:-3, 2:-2]
                  + u[:, 2:-2, 2:-2, 3:-1] + u[:, 2:-2, 2:-2, 1:-3])
    L = L + c2 * (u[:, 4:, 2:-2, 2:-2] + u[:, :-4, 2:-2, 2:-2]
                  + u[:, 2:-2, 4:, 2:-2] + u[:, 2:-2, :-4, 2:-2]
                  + u[:, 2:-2, 2:-2, 4:] + u[:, 2:-2, 2:-2, :-4])
    return F.pad(L, (2, 2, 2, 2, 2, 2))


_KC = {}


def lap4_conv(u):
    """Same 4th-order Laplacian as one cuDNN conv3d (one read of u instead of ~20 temporaries)."""
    dev = u.device
    if dev not in _KC:
        k = torch.zeros(1, 1, 5, 5, 5, device=dev)
        c0, c1, c2 = C4
        k[0, 0, 2, 2, 2] = 3 * c0
        for o, c in ((1, c1), (2, c2)):
            for s_ in (-o, o):
                k[0, 0, 2 + s_, 2, 2] += c; k[0, 0, 2, 2 + s_, 2] += c; k[0, 0, 2, 2, 2 + s_] += c
        _KC[dev] = k
    return F.pad(F.conv3d(u[:, None], _KC[dev])[:, 0], (2, 2, 2, 2, 2, 2))


LAP = {"fn": lap4}   # switched to lap4_conv when it is faster on the device (measured below)


def ricker(f0, dt, nt, t0=None):
    t0 = 1.2 / f0 if t0 is None else t0
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def lowpass(w, dt, fc, order=6):
    """Zero-phase Butterworth low-pass along the last axis (numpy or torch)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, fc, btype="low", fs=1.0 / dt, output="sos")
    if isinstance(w, torch.Tensor):
        dev = w.device
        return torch.from_numpy(sosfiltfilt(sos, w.cpu().numpy(), axis=-1).copy()).to(dev)
    return sosfiltfilt(sos, w, axis=-1).astype(np.float32)


class Grid:
    """One finite-difference grid: model shape (nx, ny, nz), spacing dx (m), time step dt (s)."""

    def __init__(self, shape, dx, dt, nt, npml, src_ijk, rec_k, rec_stride=1, rec_every=1, vmax=6500.0):
        self.shape, self.dx, self.dt, self.nt, self.P = tuple(shape), float(dx), float(dt), int(nt), int(npml)
        self.src = np.asarray(src_ijk, dtype=np.int64)  # (ns, 3) model-grid indices
        self.rec_k, self.rs, self.re = int(rec_k), int(rec_stride), int(rec_every)
        P = self.P
        # damping profile (quadratic), R = 1e-4
        L = P * self.dx
        eta_max = 3.0 * vmax * math.log(1e4) / (2.0 * L)
        def prof(n):
            d = np.zeros(n + 2 * P, np.float32)
            r = (np.arange(P, 0, -1) / P) ** 2
            d[:P] = r; d[-P:] = r[::-1]
            return d
        px, py, pz = (prof(n) for n in self.shape)
        eta = eta_max * np.maximum(np.maximum(px[:, None, None], py[None, :, None]), pz[None, None, :])
        self.eta = torch.from_numpy(eta.astype(np.float32))

    def nrec_t(self):
        return len(range(0, self.nt, self.re))


def forward(grid, v, wavelet, shots, ck=None, store=torch.float32, illum=False):
    """Simulate shots (indices into grid.src) through velocity v (m/s, model shape, on device).
    Returns receiver traces (nb, nrx, nry, nt_rec). Gradients flow to v.
    ck: checkpoint chunk length in time steps (None = keep the whole graph: 'store-all').
    store: dtype used for the wavefield states saved at chunk boundaries (float32 or bfloat16)."""
    dev = v.device
    P, dx, dt = grid.P, grid.dx, grid.dt
    nb = len(shots)
    vp = F.pad(v[None, None], (P,) * 6, mode="replicate")[0, 0]
    a = (vp * dt / dx) ** 2  # Courant^2, multiplies the dimensionless Laplacian
    eta = grid.eta.to(dev)
    ea = (1.0 - eta * dt)[None]
    eb = (1.0 / (1.0 + eta * dt))[None]
    s = torch.as_tensor(grid.src[shots], device=dev) + P
    b_idx = torch.arange(nb, device=dev)
    # point source: dt^2 v^2 w / dx^3, with dx^3 measured in units of (100 m)^3 to keep amplitudes O(1)
    samp = (vp[s[:, 0], s[:, 1], s[:, 2]] * dt) ** 2 / (dx / 100.0) ** 3
    w = torch.as_tensor(wavelet, device=dev, dtype=torch.float32)
    nx, ny, _ = grid.shape
    rk, rs, re = grid.rec_k + P, grid.rs, grid.re
    shp = (nb,) + tuple(n + 2 * P for n in grid.shape)
    up = torch.zeros(shp, device=dev)
    u = torch.zeros(shp, device=dev)
    ill = torch.zeros(shp[1:], device=dev) if illum else None

    def steps(up, u, t0, t1):
        up = up.float(); u = u.float()
        out = []
        for it in range(t0, t1):
            un = (2.0 * u - ea * up + a * LAP["fn"](u)) * eb
            un = un.index_put((b_idx, s[:, 0], s[:, 1], s[:, 2]), samp * w[it] * eb[0, s[:, 0], s[:, 1], s[:, 2]], accumulate=True)
            if it % re == 0:
                out.append(un[:, P:P + nx:rs, P:P + ny:rs, rk].clone())  # clone: a view would keep the whole field alive
            if ill is not None:
                ill.add_((un.detach() ** 2).sum(0))
            up, u = u, un
        tr = torch.stack(out, -1) if out else None
        return up.to(store), u.to(store), tr

    traces = []
    if ck is None or not v.requires_grad:
        up, u, tr = steps(up, u, 0, grid.nt)
        traces.append(tr)
    else:
        for t0 in range(0, grid.nt, ck):
            t1 = min(grid.nt, t0 + ck)
            up, u, tr = checkpoint(steps, up, u, t0, t1, use_reentrant=False)
            if tr is not None:
                traces.append(tr)
    d = torch.cat([t for t in traces if t is not None], -1)
    return (d, ill) if illum else d


def misfit_and_grad(grid, v, wavelet, dobs, batch=4, ck=32, store=torch.float32, devices=None, want_grad=True):
    """L2 misfit 0.5*sum((d-dobs)^2)/sum(dobs^2) over all shots and its gradient w.r.t. v.
    Shots are split over the given GPUs (one Python thread each) in mini-batches."""
    devices = devices or [v.device]
    ns = len(grid.src)
    norm = float(sum((d ** 2).sum().item() for d in dobs.values())) if isinstance(dobs, dict) else None
    groups = [list(range(i, ns, len(devices))) for i in range(len(devices))]
    res = [None] * len(devices)

    def work(k):
        dev = devices[k]
        vv = v.detach().to(dev).requires_grad_(want_grad)
        tot = 0.0
        for j in range(0, len(groups[k]), batch):
            sh = groups[k][j:j + batch]
            with torch.set_grad_enabled(want_grad):
                d = forward(grid, vv, wavelet, sh, ck=ck if want_grad else None, store=store)
                do = torch.stack([dobs[i] for i in sh]).to(dev)
                loss = 0.5 * ((d - do) ** 2).sum() / norm
                if want_grad:
                    loss.backward()
            tot += float(loss.item())
        res[k] = (tot, vv.grad.detach() if want_grad else None)

    ths = [threading.Thread(target=work, args=(k,)) for k in range(len(devices))]
    [t.start() for t in ths]; [t.join() for t in ths]
    loss = sum(r[0] for r in res)
    g = None
    if want_grad:
        g = sum(r[1].to(v.device) for r in res)
    return loss, g


def make_obs(grid, v, wavelet, batch=2, devices=None):
    """Observed data, shot by shot, no gradient. Returns {shot: traces on CPU}."""
    devices = devices or [v.device]
    ns = len(grid.src); out = {}
    groups = [list(range(i, ns, len(devices))) for i in range(len(devices))]
    def work(k):
        dev = devices[k]; vv = v.detach().to(dev)
        for j in range(0, len(groups[k]), batch):
            sh = groups[k][j:j + batch]
            with torch.no_grad():
                d = forward(grid, vv, wavelet, sh, ck=None)
            for n, i in enumerate(sh):
                out[i] = d[n].cpu()
    ths = [threading.Thread(target=work, args=(k,)) for k in range(len(devices))]
    [t.start() for t in ths]; [t.join() for t in ths]
    return out
