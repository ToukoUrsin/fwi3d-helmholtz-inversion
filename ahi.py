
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
