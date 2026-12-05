# %% [markdown]
# # Exact velocity from the host's wavefield, and a faster preconditioned 3D FWI
#
# **What this notebook does (Run All reproduces every number in the writeup):**
#
# * **Part A, the competition data.** The two competition files are not a velocity model: they hold one complex
#   3D wavefield (401 x 401 x 93 samples, a point source at grid index (50, 50, 10)) computed with a convergent
#   Born series (CBS) Helmholtz solver in the SEG/EAGE Overthrust model. With the full wavefield known everywhere,
#   the Helmholtz equation can be solved for velocity cell by cell (algebraic Helmholtz inversion, a method from
#   MR elastography). We check the result against the public SEG/EAGE Overthrust model and measure how it breaks under noise.
# * **Part B, the realistic case.** Surface shot gathers only. 3D acoustic time-domain FWI in PyTorch on two T4 GPUs,
#   adjoint by automatic differentiation with time-chunk checkpointing. We compare two standard optimizers (steepest
#   descent with line search, L-BFGS) with ours: the same L-BFGS whose initial inverse Hessian is a fixed operator built
#   once per inversion from one extra forward pass: divide by the source illumination (damped diagonal pseudo-Hessian)
#   and smooth with a Gaussian of a quarter of the shortest wavelength. Ablations remove each part, and one adds the
#   coarse-grid low-frequency stage we tried first (it hurt). Observed data are simulated on a finer 50 m / 3 ms grid
#   to avoid the "inverse crime".
#
# **External data (disclosed per rule 2.6c):** SEG/EAGE 3D Overthrust velocity model and smoothed initial model
# (Aminzadeh et al., 1995; release by P. A. Witte, Zenodo record 4252588, CC-BY-4.0), resampled to 50 m in the
# public Kaggle dataset "toukoursin/seg-eage-overthrust-3d-50m" (the notebook falls back to downloading Zenodo).
#
# **Environment:** Kaggle notebook, 2 x NVIDIA T4, Python 3, PyTorch, NumPy, SciPy, scikit-image, matplotlib, h5py (fallback only).
# Set QUICK = True below for a short smoke run with fewer iterations.
#
# Licence: MIT. Built by Touko Ursin with AI agents (Claude).

# %%
import os, sys, json, time, glob, math, platform, threading
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
QUICK = False
SMOKE = False       # True: 1-2 iterations per run, only to test every cell end to end
OUT = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('out')
os.makedirs(OUT, exist_ok=True)
DEVS = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())] or [torch.device('cpu')]
print('python', platform.python_version(), '| torch', torch.__version__, '| numpy', np.__version__)
print('devices', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or 'CPU only')
torch.manual_seed(0); np.random.seed(0)
torch.backends.cudnn.benchmark = True
NUM = {}            # every number quoted in the writeup is written to numbers.json from here

def find(name):
    c = glob.glob('/kaggle/input/**/' + name, recursive=True)
    return c[0] if c else None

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

# %% [markdown]
# ## Load the competition wavefield and the public Overthrust model
# The competition page gives no grid size. 59,817,972 bytes per file = 14,954,493 float32 values = 401 x 401 x 93
# (= 3 x 31 x 401^2). Read in C order with the last axis as depth, the field is smooth and its largest amplitude sits at
# index (50, 50, 10): a point source. Real and imaginary files are the two parts of one monochromatic wavefield.

# %%
f_re, f_im = find('cbs_overthrust_real.bin'), find('cbs_overthrust_imag.bin')
U = (np.fromfile(f_re, np.float32) + 1j * np.fromfile(f_im, np.float32)).reshape(401, 401, 93)
src = np.unravel_index(np.argmax(np.abs(U)), U.shape)
print('wavefield', U.shape, U.dtype, '| peak |u| at', src, '| mean', np.mean(U))

def load_models():
    pt, pi = find('v_true_50m.npy'), find('v_init_50m.npy')
    if pt and pi:
        return np.load(pt), np.load(pi)
    import h5py, urllib.request                       # fallback: original Zenodo files (2 x 531 MB)
    out = []
    for fn, key in (('overthrust_3D_true_model.h5', 'm'), ('overthrust_3D_initial_model.h5', 'm0')):
        p = os.path.join(OUT, fn)
        if not os.path.exists(p):
            urllib.request.urlretrieve(f'https://zenodo.org/api/records/4252588/files/{fn}/content', p)
        m = h5py.File(p, 'r')[key][()]                # (z, y, x) squared slowness s^2/km^2, 25 m, 20-cell water layer on top
        out.append(np.ascontiguousarray(np.transpose(1 / np.sqrt(m[20::2, ::2, ::2]), (2, 1, 0)).astype(np.float32) * 1000))
    return out

VT50, VI50 = load_models()            # (401, 401, 94) m/s, 50 m grid, x-y-z
print('true', VT50.shape, VT50.min(), VT50.max(), '| published initial model MAE vs true %.1f m/s' % np.abs(VI50 - VT50).mean())

# %% [markdown]
# ## Part A: algebraic Helmholtz inversion (AHI) of the competition wavefield
# Away from the source, (Lap + k(x)^2) u = 0, so k^2 = -Re(conj(u) Lap u) / |u|^2 and v = omega / k.
# We use an 8th-order finite-difference Laplacian. Two physical constants are needed: grid spacing and frequency.
# We take dx = 50 m (the Overthrust model is 20 km x 20 km x 4.65 km, so 401 and 93 samples mean 50 m) and f = 10 Hz.
# Check printed below: the median of v_true * k over the volume is omega*dx = 1000*pi m/s, i.e. exactly 10 Hz at 50 m.
# No parameter is fitted to the truth.

# %%

# ---------------------------------------------------------------------------
# Algebraic Helmholtz inversion (AHI) of a monochromatic 3D wavefield.
# (Lap + k(x)^2) u = 0 away from the source  =>  k^2 = -Re(conj(u) Lap u) / |u|^2,
# v = omega / k. Borrowed from MR elastography ("algebraic Helmholtz inversion").
# ---------------------------------------------------------------------------
import numpy as np
from scipy.ndimage import gaussian_filter

C8 = (-205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560)   # 8th-order 2nd-derivative stencil


def lap8(u):
    """8th-order 3D Laplacian in grid units (multiply by 1/dx^2 for physical units)."""
    L = np.zeros_like(u)
    for a in range(u.ndim):
        L += C8[0] * u
        for k in range(1, 5):
            L += C8[k] * (np.roll(u, k, a) + np.roll(u, -k, a))
    return L


def kball_project(u, kmax, pad=16):
    """Keep only spatial wavenumbers |k| <= kmax (rad/sample): a field at angular frequency
    omega cannot oscillate faster than omega/v_min, so everything outside the ball is noise."""
    up = np.pad(u, pad, mode="reflect")
    U = np.fft.fftn(up)
    ks = [2 * np.pi * np.fft.fftfreq(n) for n in up.shape]
    KX, KY, KZ = np.meshgrid(*ks, indexing="ij", sparse=True)
    U *= (KX ** 2 + KY ** 2 + KZ ** 2) <= kmax ** 2
    out = np.fft.ifftn(U)
    sl = tuple(slice(pad, pad + n) for n in u.shape)
    return out[sl].astype(u.dtype)


def ahi(u, f_hz, dx, sigma=0.0, kmax=None, pre=0.0, vclip=(1400.0, 7000.0)):
    """Velocity (m/s) from a complex monochromatic wavefield u on a grid of spacing dx (m).
    sigma > 0: amplitude-weighted local least squares (Gaussian window, in cells).
    kmax: optional wavenumber-ball projection before differentiation (rad/sample).
    pre > 0: isotropic Gaussian pre-filter of u (cells). Any filter that depends only on |k|
    scales every plane-wave component of a locally homogeneous field by the same factor, so
    -Lap(u)/u is unchanged there while white noise (mostly at high |k|) is removed."""
    u = u.astype(np.complex128)
    if pre > 0:
        u = gaussian_filter(u.real, pre) + 1j * gaussian_filter(u.imag, pre)
    if kmax is not None:
        u = kball_project(u, kmax)
    L = lap8(u)
    num = -np.real(np.conj(u) * L)
    den = np.abs(u) ** 2
    if sigma > 0:
        num = gaussian_filter(num, sigma); den = gaussian_filter(den, sigma)
    k2 = num / np.maximum(den, 1e-30)                     # (rad/sample)^2
    k = np.sqrt(np.clip(k2, 1e-6, None))
    v = 2 * np.pi * f_hz * dx / k
    return np.clip(v, *vclip).astype(np.float32)


# %%
VT_A = VT50[:, :, :93]                 # the wavefield has 93 depth samples; truth has 94 (last one unused)
B = 8                                  # ignore 8 cells at the edges (stencil + boundary)
I3 = (slice(B, -B),) * 3
X, Y, Z = np.meshgrid(np.arange(401), np.arange(401), np.arange(93), indexing='ij', sparse=True)
FAR = (((X - src[0]) ** 2 + (Y - src[1]) ** 2 + (Z - src[2]) ** 2) > 36)
INNER = np.zeros(U.shape, bool); INNER[I3] = True

def scoreA(v):
    m = metrics(v[I3], VT_A[I3]); e = np.abs(v - VT_A)[INNER & FAR]
    m['mae_excl_source'] = float(e.mean()); m['p99_abs_err'] = float(np.percentile(e, 99))
    return m

t = time.time(); V_AHI = ahi(U, 10.0, 50.0); tA = time.time() - t
L8 = lap8(U.astype(np.complex128)); k2 = -np.real(np.conj(U) * L8) / np.abs(U) ** 2
scale = float(np.median((VT_A * np.sqrt(np.clip(k2, 1e-6, None)))[I3])); del L8, k2
mA = scoreA(V_AHI)
NUM['A_clean'] = dict(mA, seconds_cpu=tA, implied_omega_dx=scale, implied_f_hz=scale / (2 * np.pi * 50.0))
NUM['A_init_model'] = metrics(VI50[:, :, :93][I3], VT_A[I3])
print(json.dumps(NUM['A_clean'], indent=1)); print('published initial model:', NUM['A_init_model'])

# %%
def show_slices(vols, titles, fname, zs=40, ys=200, cmap='viridis', vmin=2200, vmax=6000, dx=50.0):
    n = len(vols)
    fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 7.2), constrained_layout=True)
    ax = np.atleast_2d(ax).reshape(2, n)
    for j, (v, t) in enumerate(zip(vols, titles)):
        nx, ny, nz = v.shape
        im = ax[0, j].imshow(v[:, :, min(zs, nz - 1)].T, cmap=cmap, vmin=vmin, vmax=vmax, origin='upper',
                             extent=[0, nx * dx / 1000, ny * dx / 1000, 0])
        ax[0, j].set_title(t + f'\ndepth {min(zs, nz - 1) * dx / 1000:.2f} km', fontsize=11); ax[0, j].set_xlabel('x (km)'); ax[0, j].set_ylabel('y (km)')
        ax[1, j].imshow(v[:, min(ys, ny - 1), :].T, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto',
                        extent=[0, nx * dx / 1000, nz * dx / 1000, 0])
        ax[1, j].set_title(f'section y = {min(ys, ny - 1) * dx / 1000:.1f} km', fontsize=11); ax[1, j].set_xlabel('x (km)'); ax[1, j].set_ylabel('depth (km)')
    cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.set_label('P velocity (m/s)')
    fig.savefig(os.path.join(OUT, fname), dpi=110); plt.show()

show_slices([VT_A, V_AHI, np.abs(V_AHI - VT_A)], ['SEG/EAGE truth', 'AHI from competition wavefield', '|error|'], 'A_ahi_slices.png')

# %% [markdown]
# ### Part A robustness: how fast does the exact inversion break under noise?
# We add complex white Gaussian noise at a given SNR (relative to the mean wavefield power) and compare the
# plain pointwise inversion with two noise-aware variants: an isotropic Gaussian pre-filter of u (any filter that depends
# only on |k| scales all plane-wave parts of a locally homogeneous field equally, so -Lap(u)/u is unchanged there while
# white noise, which lives mostly at high |k|, is removed) and the same plus amplitude-weighted local least squares.

# %%
rng = np.random.default_rng(0)
Pw = np.mean(np.abs(U[INNER & FAR]) ** 2)
rowsA = []
for snr in ([None, 30] if (os.environ.get('FWI_TINY') == '1' or SMOKE) else [None, 40, 30, 20] if QUICK else [None, 40, 30, 20, 10]):
    Un = U if snr is None else U + np.sqrt(Pw / 10 ** (snr / 10) / 2) * (rng.standard_normal(U.shape) + 1j * rng.standard_normal(U.shape)).astype(np.complex64)
    for name, kw in (('pointwise', {}), ('prefilter 1.0', dict(pre=1.0)), ('prefilter 1.5 + LS 1', dict(pre=1.5, sigma=1.0))):
        t = time.time(); v = ahi(Un, 10.0, 50.0, **kw)
        r = dict(snr_db=snr if snr is not None else 'clean', method=name, sec=round(time.time() - t, 1), **{k: round(x, 4) for k, x in scoreA(v).items()})
        rowsA.append(r); print(r, flush=True)
NUM['A_noise'] = rowsA
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for name in ('pointwise', 'prefilter 1.0', 'prefilter 1.5 + LS 1'):
    rr = [r for r in rowsA if r['method'] == name]; xs = [60 if r['snr_db'] == 'clean' else r['snr_db'] for r in rr]
    ax[0].plot(xs, [r['mae'] for r in rr], 'o-', label=name); ax[1].plot(xs, [r['ssim'] for r in rr], 'o-', label=name)
for a_, lab in ((ax[0], 'MAE (m/s), log scale'), (ax[1], 'SSIM')):
    a_.set_xlabel('SNR (dB); 60 = noise-free'); a_.set_ylabel(lab); a_.invert_xaxis(); a_.grid(alpha=.3)
ax[0].axhline(NUM['A_init_model']['mae'], color='k', ls='--', lw=1, label='published initial model'); ax[0].set_yscale('log'); ax[0].legend()
fig.suptitle('Part A: exact on clean data, fragile under noise'); fig.savefig(os.path.join(OUT, 'A_noise.png'), dpi=110); plt.show()

# %% [markdown]
# ## Part B: 3D FWI from surface shot gathers
# ### B1. Wave-equation engine
# Second-order acoustic wave equation, 4th-order finite differences in space, 2nd-order in time, quadratic damping
# layers on all six faces, point sources, receivers on a full surface grid. The gradient with respect to velocity comes from
# PyTorch autograd (this is the adjoint-state method, done by the framework). To keep memory flat we checkpoint the time loop:
# only the two wavefield states at the start of each chunk of 32 steps are stored, and each chunk is recomputed during the
# backward pass (memory O(Nt/32) wavefields instead of O(Nt)).

# %%

# ---------------------------------------------------------------------------
# fwi3d: 3D acoustic time-domain FWI in PyTorch (GPU), adjoint by autograd with
# time-chunk checkpointing. Written for the Kaggle hackathon
# "Three-Dimensional Full Waveform Inversion Optimization". MIT licence.
# ---------------------------------------------------------------------------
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


# %% [markdown]
# ### B2. Survey, grids, optimizers
# * Model: 10 km x 10 km x 4.6 km crops of the Overthrust model (crop A = x 0-10 km, y 0-10 km; B = x 10-20, y 10-20; C = x 10-20, y 0-10).
# * 16 sources (4 x 4, 2.4-2.6 km apart) and 10,201 receivers (every 100 m) at 200 m depth; Ricker wavelet, 2 Hz peak; 4.5 s.
# * Observed data: simulated on a 50 m / 3 ms grid with the true model. Inversion: 100 m / 6 ms (and 200 m / 12 ms).
#   Different grids, so the inversion cannot simply replay the operator that made the data.
# * Baselines: (1) steepest descent with backtracking line search (15 iterations; trial points cost a forward run only);
#   (2) L-BFGS, history 5, Armijo backtracking with quadratic interpolation, first step 100 m/s, at most 300 m/s change
#   per iteration, 20 misfit+gradient evaluations. (A first version used torch.optim.LBFGS with strong-Wolfe line search;
#   its trial steps jumped to MAE 1,800 m/s, so we wrote the standard two-loop version.) All methods use the full band on
#   the 100 m grid, the same misfit, data, mute above the receiver depth and velocity bounds [1500, 6500] m/s.
# * Ours: the same L-BFGS (same budget, same line search) with a fixed preconditioner as initial inverse Hessian:
#   P(g) = G_sigma[ g / (I/max(I) + 0.1) ], where I = sum_s sum_t u_s(x,t)^2 is the source illumination from one forward
#   pass in the starting model (diagonal pseudo-Hessian, damped by 10% of its maximum) and G_sigma is a Gaussian of a
#   quarter of the shortest wavelength (2179 m/s / 5 Hz / 4 = 109 m, about 1.1 cells). The 1/(I + eps) factor balances
#   deep and shallow updates; the smoothing removes the source and receiver footprint that L-BFGS otherwise amplifies.
# * Model error is reported over the whole crop and over the "zone" 0.3-2.5 km deep, the part a 4.5 s, 2 Hz surface survey
#   can resolve. Robustness runs use 12 evaluations each.

# %%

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


ZONE = slice(3, 26)   # depth 0.3-2.5 km on the 100 m grid: the part a 4.5 s surface survey at 2 Hz can resolve


class Recorder:
    def __init__(self, name, vt_eval, eval_fn, grads=None):
        self.name, self.vt, self.f, self.grads = name, vt_eval, eval_fn, grads
        self.t0 = time.time(); self.hist = []

    def log(self, v, loss, it, stage=""):
        vv = self.f(v)
        m = metrics(vv, self.vt)
        mz = metrics(vv[:, :, ZONE], self.vt[:, :, ZONE])
        m.update(mae_zone=mz['mae'], ssim_zone=mz.get('ssim'), rmse_zone=mz['rmse'])
        m.update(t=time.time() - self.t0, loss=float(loss), it=int(it), stage=stage, grads=int(self.grads()) if self.grads else None)
        self.hist.append(m)
        print(f"[{self.name}] {stage} it {it:3d} t {m['t']:7.1f}s loss {loss:.4e} MAE {m['mae']:6.1f} SSIM {m.get('ssim', 0):.4f} | zone MAE {m['mae_zone']:6.1f} SSIM {m.get('ssim_zone') or 0:.4f}", flush=True)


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


def lbfgs_direction(g, S, Y, precond=None):
    """Two-loop recursion. precond(q) is an optional fixed preconditioner used as the initial inverse Hessian."""
    q = g.clone(); hist = []
    for s_, y_ in zip(reversed(S), reversed(Y)):
        rho = 1.0 / float((y_ * s_).sum()); a = rho * float((s_ * q).sum())
        q = q - a * y_; hist.append((a, rho))
    r = precond(q) if precond is not None else q.clone()
    if S:
        s_, y_ = S[-1], Y[-1]
        Hy = precond(y_) if precond is not None else y_
        r = r * (float((s_ * y_).sum()) / float((y_ * Hy).sum()))
    for (s_, y_), (a, rho) in zip(zip(S, Y), reversed(hist)):
        b = rho * float((y_ * r).sum()); r = r + s_ * (a - b)
    return -r


def run_lbfgs(prob, v0, max_grads, rec, precond=None, first_step=100.0, max_step=300.0, m=5, tag="LBFGS", it0=0):
    """L-BFGS (history m) with Armijo backtracking (quadratic interpolation), bound projection and a cap on the
    largest velocity change per iteration. Every trial point costs one misfit+gradient evaluation (counted).
    With precond=None this is the standard baseline; with a preconditioner it is our inner optimizer."""
    v = v0.clone(); used = 0
    l, g = prob.loss_grad(v); used += 1
    rec.log(v, l, it0, tag)
    S, Y = [], []; k = it0
    while used < max_grads:
        d = lbfgs_direction(g, S, Y, precond) * prob.mask
        gd = float((g * d).sum())
        if gd >= 0 or not S:                              # first step / safeguard: (preconditioned) steepest descent
            if gd >= 0: S, Y = [], []
            d = -(precond(g) if precond is not None else g) * prob.mask
            d = d * (first_step / (d.abs().max() + 1e-30)); gd = float((g * d).sum())
        dm = float(d.abs().max())
        if dm > max_step: d = d * (max_step / dm); gd *= max_step / dm
        a = 1.0; ok = False
        while used < max_grads:
            vt = (v + a * d).clamp(VMIN, VMAX)
            lt, gt = prob.loss_grad(vt); used += 1
            if lt <= l + 1e-4 * a * gd:
                ok = True; break
            a = min(0.5 * a, max(0.1 * a, -gd * a * a / (2.0 * (lt - l - gd * a))))
        if not ok:
            break
        s_, y_ = vt - v, gt - g
        if float((s_ * y_).sum()) > 1e-12:
            S.append(s_); Y.append(y_)
            if len(S) > m: S.pop(0); Y.pop(0)
        v, l, g = vt, lt, gt; k += 1
        rec.log(v, l, k, tag)
    return v, k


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


def run_ours(stages, v0_100, rec, precond=True, smooth=True, eps=0.1):
    """Ours: frequency-matched multigrid continuation + illumination-preconditioned L-BFGS.
    stages: list of dict(prob, grads, fpeak, coarse(bool)). A coarse stage works on the 200 m grid with data low-passed
    so that the grid still has >= 4.5 points per shortest wavelength; its update is interpolated onto the 100 m model.
    Preconditioner (fixed per stage): divide by the source illumination sum_s sum_t u_s^2 plus eps * its maximum
    (diagonal pseudo-Hessian, Shin et al. 2001), then smooth with a Gaussian of a quarter of the stage's shortest wavelength."""
    v100 = v0_100.clone(); it = 0
    for si, st in enumerate(stages):
        prob = st["prob"]; coarse = st["coarse"]
        vbase = to200(v100) if coarse else v100
        lam = 2179.0 / st["fpeak"]
        sigma = (0.25 * lam / prob.g.dx) if smooth else 0.0
        Pd = None
        if precond:
            ill = prob.illumination(vbase); ill = ill / ill.max()
            Pd = 1.0 / (ill + eps); Pd = Pd / Pd.max()
        def Pop(q, Pd=Pd, sigma=sigma, mask=prob.mask):
            r = q * Pd if Pd is not None else q
            return gauss_smooth(r, sigma) * mask
        use = Pop if (precond or smooth) else None
        if coarse:
            r0 = rec.f; rec.f = lambda w, vb=vbase, v1=v100: r0((v1 + to100(w - vb, v1.shape)).clamp(VMIN, VMAX))
        v, it = run_lbfgs(prob, vbase, st["grads"], rec, precond=use, tag=f"S{si}", it0=it)
        if coarse:
            rec.f = r0
            v100 = (v100 + to100(v - vbase, v100.shape)).clamp(VMIN, VMAX)
        else:
            v100 = v
    return v100


# %%
CROPS = {'A': (0, 0), 'B': (100, 100), 'C': (100, 0)}     # offsets in 100 m cells
TINY = os.environ.get('FWI_TINY') == '1'                  # local CPU logic test only
if TINY:
    T_REC = 1.2; SRC_XY = (6, 18)
G50, G100, G200 = build_grids(*((25, 25, 12) if TINY else (101, 101, 47)))
FC1 = 1.2                                                 # stage-0 low-pass corner (Hz)

def crop_models(c):
    x0, y0 = CROPS[c]; n, _, nz = G100.shape; m = 2 * n - 1
    v50 = np.ascontiguousarray(VT50[2 * x0:2 * x0 + m, 2 * y0:2 * y0 + m, :2 * nz])
    return v50, np.ascontiguousarray(v50[::2, ::2, ::2]), np.ascontiguousarray(VI50[2 * x0:2 * x0 + m:2, 2 * y0:2 * y0 + m:2, :2 * nz:2])

# choose the faster Laplacian on this device (both give the same numbers to rounding)
def _bench(fn, n=20):
    u = torch.randn(4, *(n + 2 * G100.P for n in G100.shape), device=DEVS[0]); fn(u); torch.cuda.synchronize() if DEVS[0].type == 'cuda' else None
    t = time.time()
    for _ in range(n): fn(u)
    if DEVS[0].type == 'cuda': torch.cuda.synchronize()
    return (time.time() - t) / n
_u = torch.randn(1, 30, 30, 30, device=DEVS[0]); assert torch.allclose(lap4(_u), lap4_conv(_u), atol=1e-4)
tb = {'slice': _bench(lap4), 'conv3d': _bench(lap4_conv)}
LAP['fn'] = lap4_conv if tb['conv3d'] < tb['slice'] else lap4
NUM['laplacian_ms'] = {k: 1000 * v for k, v in tb.items()}; print('Laplacian ms (batch 4, 100 m grid):', NUM['laplacian_ms'])

OBS = {}
def get_obs(c):
    if c not in OBS:
        v50, _, _ = crop_models(c)
        t = time.time()
        d = make_obs(G50, torch.tensor(v50).to(DEVS[0]), wavelet(G50), batch=2, devices=DEVS)
        OBS[c] = {k: x[:, :, :G100.nrec_t()].contiguous() for k, x in d.items()}
        NUM.setdefault('obs_seconds', {})[c] = time.time() - t
        print(f'observed data crop {c}: {len(d)} shots, {time.time() - t:.0f} s', flush=True)
    return OBS[c]

def add_noise(dobs, snr_db, seed=0):
    """Band-limited (<= 6 Hz, i.e. in the signal band) Gaussian noise at a given SNR over the whole data set."""
    g = torch.Generator().manual_seed(seed)
    ps = np.mean([float((x ** 2).mean()) for x in dobs.values()])
    out = {}
    nz = {k: lowpass(torch.randn(x.shape, generator=g), 0.012, 6.0) for k, x in dobs.items()}
    pn = np.mean([float((x ** 2).mean()) for x in nz.values()])
    s = math.sqrt(ps / pn / 10 ** (snr_db / 10))
    return {k: dobs[k] + s * nz[k] for k in dobs}

def problems(dobs, vt100):
    p100 = Problem(G100, dobs, wavelet(G100), vt100, DEVS, batch=8, ck=32)
    d200 = {k: lowpass(x[::2, ::2, :], G200.dt, FC1).contiguous() for k, x in dobs.items()}
    p200 = Problem(G200, d200, wavelet(G200, FC1), vt100, DEVS, batch=8, ck=32)
    d100l = {k: lowpass(x, 0.012, FC1).contiguous() for k, x in dobs.items()}
    p100l = Problem(G100, d100l, wavelet(G100, FC1), vt100, DEVS, batch=8, ck=32)
    return p100, p200, p100l

IT = dict(sd=2, lb=3, s0=3, s1=2, rb=2) if (TINY or SMOKE) else dict(sd=6, lb=8, s0=6, s1=8, rb=6) if QUICK else dict(sd=15, lb=20, s0=12, s1=20, rb=12)
RES = {}
def save():
    json.dump({k: v for k, v in RES.items()}, open(os.path.join(OUT, 'histories.json'), 'w'))

def run(name, crop='A', init='published', snr=None, method='ours', **kw):
    if name in RES:
        return
    _, vt100, vi100 = crop_models(crop)
    if init == '1d':
        vi100 = np.broadcast_to(vi100.mean(axis=(0, 1), keepdims=True), vi100.shape).copy()
    dobs = get_obs(crop) if snr is None else add_noise(get_obs(crop), snr)
    p100, p200, p100l = problems(dobs, vt100)
    v0 = torch.tensor(vi100).to(DEVS[0])
    rec = Recorder(name, vt100, lambda v: v.detach().cpu().numpy(), grads=lambda: p100.n_grad + p100l.n_grad)
    for d in DEVS: torch.cuda.reset_peak_memory_stats(d) if d.type == 'cuda' else None
    t = time.time()
    try:
        if 'budget' in kw:
            IT_SAVE = dict(IT); IT['lb'] = IT['s1'] = kw['budget']
        if method == 'sd':
            v = run_sd(p100, v0, IT['sd'], rec)
        elif method == 'lbfgs':
            v, _ = run_lbfgs(p100, v0, IT['lb'], rec)
        else:
            mg = kw.get('multigrid', True); fc = kw.get('freq', False)
            st = []
            if fc:
                st.append(dict(prob=p200 if mg else p100l, grads=IT['s0'], fpeak=FC1, coarse=mg))
            st.append(dict(prob=p100, grads=IT['s1'] if fc else IT['lb'], fpeak=F0 * 2.5, coarse=False))
            v = run_ours(st, v0, rec, precond=kw.get('precond', True), smooth=kw.get('smooth', True), eps=kw.get('eps', 0.1))
    except Exception as e:
        print('FAILED', name, repr(e)); RES[name] = dict(error=repr(e)); save(); return
    finally:
        if 'budget' in kw:
            IT.update(IT_SAVE)
    vf = v.detach().cpu().numpy()
    RES[name] = dict(crop=crop, init=init, snr=snr, method=method, kw=kw, seconds=time.time() - t,
                     final=metrics(vf, vt100), start=metrics(vi100, vt100), hist=rec.hist,
                     n_grad100=p100.n_grad, n_fwd100=p100.n_fwd, n_grad200=p200.n_grad, n_grad100_lowpass=p100l.n_grad,
                     peak_mem_gb=max(torch.cuda.max_memory_allocated(d) / 2 ** 30 for d in DEVS) if DEVS[0].type == 'cuda' else None)
    np.save(os.path.join(OUT, f'model_{name}.npy'), vf.astype(np.float32))
    print(name, 'final', RES[name]['final'], f"{RES[name]['seconds']:.0f} s", flush=True)
    save()

# %% [markdown]
# ### B3. Main comparison and ablations (crop A, published smooth initial model, clean data)

# %%
run('SD', method='sd')
run('LBFGS', method='lbfgs')
run('Ours', method='ours')
run('Ours-no-illumination', method='ours', precond=False)        # smoothing only
run('Ours-no-smoothing', method='ours', smooth=False)           # illumination only
run('Ours+200m-low-freq-stage', method='ours', freq=True)       # the coarse low-frequency stage we tried first (negative result)

# %% [markdown]
# ### B4. Robustness: other parts of the model, noisy data, a 1D starting model

# %%
for nm, kw in (('B', dict(crop='B')), ('noise10dB', dict(snr=10)), ('init1D', dict(init='1d'))):
    run(f'Ours-{nm}', method='ours', budget=IT['rb'], **kw)
    run(f'LBFGS-{nm}', method='lbfgs', budget=IT['rb'], **kw)

# %% [markdown]
# ### B5. Memory and scalability of the gradient
# Peak GPU memory and time for one shot's gradient, storing the whole time history ("store-all") versus checkpointing
# every 32 steps, with fp32 or bfloat16 checkpoint states, on the 100 m crop (125 x 125 x 71 cells with damping layers,
# 750 steps) and on the full 20 km x 20 km model at 100 m (225 x 225 x 71 cells). bf16 accuracy is checked as the cosine between gradients.

# %%
def grad_cost(grid, v, ck, store):
    d = DEVS[0]; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(d)
    vv = v.clone().requires_grad_(True); t = time.time()
    try:
        out = forward(grid, vv, wavelet(grid), [5], ck=ck, store=store); out.square().sum().backward(); torch.cuda.synchronize()
        return dict(seconds=time.time() - t, peak_gb=torch.cuda.max_memory_allocated(d) / 2 ** 30), vv.grad.detach()
    except torch.OutOfMemoryError:
        return dict(seconds=None, peak_gb='OOM'), None
MEM = {}
if DEVS[0].type == 'cuda' and not TINY:
    _, vt100, vi100 = crop_models('A')
    gfull = Grid((201, 201, 47), 100.0, 0.006, G100.nt, 12, [(100, 100, 2)] * 6, rec_k=2)
    vfull = torch.tensor(np.ascontiguousarray(VI50[::2, ::2, :94:2])).to(DEVS[0])
    for gname, grid, v in (('crop 10 km', G100, torch.tensor(vi100).to(DEVS[0])), ('full 20 km', gfull, vfull)):
        ref = None
        for cname, ck, st in (('store-all', None, torch.float32), ('checkpoint32 fp32', 32, torch.float32), ('checkpoint32 bf16', 32, torch.bfloat16)):
            r, g = grad_cost(grid, v, ck, st)
            if g is not None and ref is None and st == torch.float32: ref = g
            if g is not None and ref is not None: r['grad_cosine_vs_fp32'] = float((g * ref).sum() / (g.norm() * ref.norm()))
            MEM[f'{gname} | {cname}'] = r; print(gname, cname, r, flush=True)
NUM['memory'] = MEM

# %% [markdown]
# ## Results: figures, tables and numbers.json

# %%
COL = {'SD': '#9aa0a6', 'LBFGS': '#5f6368', 'Ours': '#1a73e8', 'Ours-no-illumination': '#7baaf7', 'Ours-no-smoothing': '#a142f4', 'Ours+200m-low-freq-stage': '#e8710a'}
_, VT100A, VI100A = crop_models('A')
names = [n for n in ('SD', 'LBFGS', 'Ours') if n in RES and 'final' in RES[n]]
show_slices([VT100A, VI100A] + [np.load(os.path.join(OUT, f'model_{n}.npy')) for n in names],
            ['truth', 'initial (published)'] + [n for n in names], 'B_slices.png', zs=20, ys=50, dx=100.0)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
for n, c in COL.items():
    if n in RES and 'hist' in RES[n]:
        h = RES[n]['hist']
        ax[0].plot([r['t'] / 60 for r in h], [r['mae'] for r in h], color=c, label=n, lw=2 if n in ('Ours', 'LBFGS', 'SD') else 1.2)
        ax[1].plot([r['t'] / 60 for r in h], [r['ssim'] for r in h], color=c, label=n, lw=2 if n in ('Ours', 'LBFGS', 'SD') else 1.2)
ax[0].set_ylabel('model MAE (m/s)'); ax[1].set_ylabel('model SSIM')
for a_ in ax: a_.set_xlabel('wall-clock time on 2 x T4 (min)'); a_.grid(alpha=.3)
ax[1].legend(fontsize=9); fig.suptitle('Crop A: model error against time, same data and starting model')
fig.savefig(os.path.join(OUT, 'B_convergence.png'), dpi=110); plt.show()

rows = []
for n, r in RES.items():
    if 'final' in r:
        rows.append(dict(run=n, crop=r['crop'], init=r['init'], snr_db=r['snr'], minutes=round(r['seconds'] / 60, 2),
                         grads100=r['n_grad100'] + r['n_grad100_lowpass'], fwd100=r['n_fwd100'], grads200=r['n_grad200'],
                         mae_start=round(r['start']['mae'], 1), mae=round(r['final']['mae'], 1), rmse=round(r['final']['rmse'], 1),
                         ssim_start=round(r['start']['ssim'], 4), ssim=round(r['final']['ssim'], 4),
                         mae_zone_start=round(r['hist'][0]['mae_zone'], 1), mae_zone=round(r['hist'][-1]['mae_zone'], 1),
                         ssim_zone_start=round(r['hist'][0]['ssim_zone'], 4), ssim_zone=round(r['hist'][-1]['ssim_zone'], 4),
                         peak_gb=round(r['peak_mem_gb'] or 0, 2)))
import pandas as pd
TAB = pd.DataFrame(rows); print(TAB.to_string(index=False)); TAB.to_csv(os.path.join(OUT, 'results_table.csv'), index=False)
NUM['B_table'] = rows

conds = ['', '-B', '-noise10dB', '-init1D']
lab = ['A clean (20 grads)', 'crop B (12)', 'A, SNR 10 dB (12)', 'A, 1D start (12)']
fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
xs = np.arange(len(conds)); w = 0.38
for k, (m, c) in enumerate((('LBFGS', '#5f6368'), ('Ours', '#1a73e8'))):
    red = []; ss = []
    for s in conds:
        r = RES.get(m + s, {})
        red.append(100 * (1 - r['final']['mae'] / r['start']['mae']) if 'final' in r else np.nan)
        ss.append(r['final']['ssim'] - r['start']['ssim'] if 'final' in r else np.nan)
    ax[0].bar(xs + (k - .5) * w, red, w, color=c, label=m); ax[1].bar(xs + (k - .5) * w, ss, w, color=c, label=m)
for a_, t in ((ax[0], 'MAE reduction from the start model (%)'), (ax[1], 'SSIM gain over the start model')):
    a_.set_xticks(xs); a_.set_xticklabels(lab, rotation=20); a_.set_ylabel(t); a_.grid(axis='y', alpha=.3); a_.axhline(0, color='k', lw=.8)
ax[0].legend(); fig.suptitle('Robustness: same budget per run'); fig.savefig(os.path.join(OUT, 'B_robustness.png'), dpi=110); plt.show()

# headline: time and gradients for Ours to reach the final L-BFGS error
def first_reach(h, target):
    for r in h:
        if r['mae'] <= target: return r['t']
    return None
if all(n in RES and 'final' in RES[n] for n in ('LBFGS', 'Ours', 'SD')):
    HL = {}
    for b in ('SD', 'LBFGS'):
        for key in ('mae', 'mae_zone'):
            tgt = RES[b]['hist'][-1][key]
            tr = next((r['t'] for r in RES['Ours']['hist'] if r[key] <= tgt), None)
            HL[f'{b}_{key}_final'] = tgt
            HL[f'ours_seconds_to_{b}_{key}'] = tr
            HL[f'speedup_vs_{b}_{key}'] = None if tr is None else RES[b]['seconds'] / tr
    for n in ('SD', 'LBFGS', 'Ours'):
        HL[n] = dict(seconds=RES[n]['seconds'], grads100=RES[n]['n_grad100'], fwd100=RES[n]['n_fwd100'], start=RES[n]['start'], final=RES[n]['final'],
                     zone_start=dict(mae=RES[n]['hist'][0]['mae_zone'], ssim=RES[n]['hist'][0]['ssim_zone']), zone_final=dict(mae=RES[n]['hist'][-1]['mae_zone'], ssim=RES[n]['hist'][-1]['ssim_zone']),
                     loss_start=RES[n]['hist'][0]['loss'], loss_final=RES[n]['hist'][-1]['loss'])
    NUM['headline'] = HL
    print(json.dumps(HL, indent=1, default=str))
# cover image for the writeup (560 x 280 px): truth vs velocity recovered from the competition wavefield, depth 2 km
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.8), dpi=100)
fig.subplots_adjust(0, 0, 1, 1, wspace=0.02)
for a_, v, t in ((ax[0], VT_A, 'SEG/EAGE truth'), (ax[1], V_AHI, 'recovered from the wavefield')):
    a_.imshow(v[:, :, 40].T, cmap='viridis', vmin=2200, vmax=6000, origin='upper'); a_.set_axis_off()
    a_.text(8, 30, t, color='white', fontsize=10, weight='bold')
fig.savefig(os.path.join(OUT, 'cover.png'), dpi=100); plt.close(fig)
json.dump(NUM, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1, default=str)
print('wrote', os.path.join(OUT, 'numbers.json'))

# %% [markdown]
# ## Reproduce
# Kaggle: attach the competition data and the dataset "toukoursin/seg-eage-overthrust-3d-50m", select GPU T4 x2, Run All.
# Every number in the writeup is in numbers.json and results_table.csv; figures are the PNG files in the output.
