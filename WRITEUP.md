**What this is.** Two results. Both come from one public Kaggle notebook, and Run All reproduces every number in it: https://www.kaggle.com/code/toukoursin/3d-fwi-helmholtz-inversion-and-multigrid-fwi

1. **Part A: the competition data.** The two .bin files are not a velocity model. They hold one complex 10 Hz wavefield computed in the SEG/EAGE Overthrust model. We solve the Helmholtz equation for velocity, one cell at a time. This recovers the 401 x 401 x 93 model in 5.6 s on a CPU, with **MAE 14.1 m/s and SSIM 0.994** against the public Overthrust model. On the same cells, the published smooth starting model scores MAE 311.7 m/s and SSIM 0.313. There are no iterations and no forward solves.
2. **Part B: the realistic case.** We use surface shot gathers only (16 shots, 10,201 receivers, 2 Hz) and run 3D acoustic time-domain FWI in PyTorch on 2 x T4. Our optimizer is L-BFGS whose initial inverse Hessian is a fixed illumination-plus-smoothing operator. On crop A it reaches the final model error of steepest descent **2.1x sooner** (255 s vs 536 s) and that of L-BFGS **2.6x sooner** (183 s vs 481 s). With the same budget it also beats L-BFGS on a second crop, on 10 dB noisy data and from a 1D starting model: MAE falls 3.3-4.6% from the start, against 0.9-1.4% for L-BFGS. Checkpointing the time loop cuts gradient memory 11.8x, so the full 20 x 20 km model fits on one T4.

Video (3 min): https://youtu.be/R0ANucvadlU. Code (MIT): https://github.com/ToukoUrsin/fwi3d-helmholtz-multigrid. Built by AI agents (Claude) run by Touko Ursin. Track 1: Optimization Algorithm Innovation.

## 1. What the competition data is

The page describes "a complex-valued 3D Overthrust model" in two raw files and gives no grid size. Each file is 59,817,972 bytes, which is 14,954,493 float32 values = 401 x 401 x 93. Read in C order with depth last, the volume is smooth, oscillates around zero and has one sharp peak at index (50, 50, 10). It is not a velocity model. It is one monochromatic wavefield from a point source, stored as real and imaginary parts. This is the kind of field a convergent Born series (CBS) Helmholtz solver produces. No shot gathers, starting model or baseline optimizer are attached, so we built both cases ourselves from public data.

Two physical constants make the field usable:
- **Grid spacing.** The SEG/EAGE Overthrust model is 20 km x 20 km x 4.65 km, so 401 and 93 samples mean 50 m spacing.
- **Frequency.** The median of v_true * k over the volume is omega * dx = 3141.55 m/s, which gives f = 9.9999 Hz at 50 m.

Nothing else is fitted to the truth.

**External data (rule 2.6c).** We use the public SEG/EAGE 3D Overthrust model and its published smooth starting model (Aminzadeh et al. 1995; release by P. A. Witte, Zenodo record 4252588, CC-BY-4.0). They are resampled to 50 m in the public Kaggle dataset toukoursin/seg-eage-overthrust-3d-50m, and the notebook falls back to downloading from Zenodo. The competition files are read from the competition mount and never copied.

## 2. Part A: algebraic Helmholtz inversion (AHI)

Away from the source, (Lap + k(x)^2) u = 0. So k^2 = -Re(conj(u) Lap u) / |u|^2 and v = omega / k.
- We use an 8th-order finite-difference Laplacian and clip to [1400, 7000] m/s.
- Metrics cover the volume minus an 8-cell border (the stencil and the boundary).

The idea comes from MR elastography, where the same algebraic inversion turns a measured shear wavefield into tissue stiffness. We have not seen it applied to a competition wavefield of this kind.

| Model (401 x 401 x 93, 50 m) | MAE m/s | RMSE m/s | SSIM | 99th pct abs error | time |
|---|---|---|---|---|---|
| Published smooth starting model | 311.7 | 367.2 | 0.313 | - | - |
| **AHI from the competition wavefield** | **14.1** | 27.1 | **0.994** | 83 m/s | 5.6 s CPU |

Errors more than 6 cells from the source: MAE 14.1 m/s. The remaining errors sit at sharp layer contacts and at the top and bottom faces, where the stencil runs out (gallery: "Part A slices"; the error panel shares the velocity colour scale, so it looks almost black).

**How it breaks.** The inversion divides by the wavefield. It is exact on clean synthetic data and fragile on noisy data. We add complex white noise at a given SNR (relative to the mean wavefield power) and compare three variants:
- **Pointwise:** the plain inversion above.
- **Pre-filter:** an isotropic Gaussian pre-filter (sigma in cells). Any filter that depends only on |k| scales every plane-wave part of a locally homogeneous field equally, so -Lap(u)/u is unchanged there, while white noise, which sits mostly at high |k|, is removed.
- **Pre-filter + LS:** the same plus amplitude-weighted local least squares.

| SNR | pointwise MAE | pre-filter 1.0 | pre-filter 1.5 + LS 1 |
|---|---|---|---|
| clean | 14 | 110 | 185 |
| 40 dB | 811 | 144 | 187 |
| 30 dB | 1439 | 222 | 192 |
| 20 dB | 2102 | 428 | 212 |
| 10 dB | 2619 | 848 | 291 |

The starting model scores 312. At 40 dB the plain inversion is already worse than the starting model. The pre-filter + LS variant stays better than the starting model down to 10 dB, but its clean-data error is 185 m/s instead of 14. A k-ball projection (keeping only wavenumbers near the expected band) was also tried and did worse (clean MAE 343-350), so it is not in the notebook.

**Why this is not the end.** AHI needs the wavefield at every point inside the earth, and field data give it only at the surface. Part A answers the question the data literally poses. Part B is the realistic question.

## 3. Part B: surface-data 3D FWI

### Setup
- **Engine.** Second-order acoustic wave equation: 4th-order finite differences in space (a conv3d Laplacian, faster than slicing on T4), 2nd order in time, damping layers on all six faces.
- **Gradient.** PyTorch autograd, which is the adjoint-state method done by the framework. The time loop is checkpointed every 32 steps: only the two wavefield states at the start of each chunk are stored, and each chunk is recomputed in the backward pass. Shots are split over 2 x T4 with threads.
- **Model.** 10 km x 10 km x 4.6 km crops of the Overthrust model on a 100 m grid (101 x 101 x 47 cells). Crop A is x 0-10 km, y 0-10 km; crop B is x 10-20 km, y 10-20 km.
- **Survey.** 16 sources (a 4 x 4 grid) and 10,201 receivers every 100 m, all at 200 m depth. Ricker wavelet with a 2 Hz peak; 4.5 s record.
- **No inverse crime.** Observed data are simulated on a 50 m / 3 ms grid with the true model. The inversion runs on 100 m / 6 ms, so it cannot simply replay the operator that made the data.
- **Same for every method:** L2 misfit, data, mute above the receiver depth, velocity bounds [1500, 6500] m/s, starting model (the published smooth model unless stated) and budget of misfit+gradient evaluations (20 on crop A, 12 in the robustness runs). One gradient over 16 shots takes about 24 s.
- **Error zones.** Error is reported over the whole crop and over the "zone" 0.3-2.5 km deep, the part a 4.5 s, 2 Hz surface survey can see.

### Baselines and ours
- **SD:** steepest descent with backtracking line search, 15 iterations (16 gradients and 19 extra forward runs).
- **L-BFGS:** the standard two-loop recursion, history 5. Armijo backtracking with quadratic interpolation; first step 100 m/s; at most 300 m/s change per iteration. We tried torch.optim.LBFGS with a strong-Wolfe line search first, but its trial steps jumped to MAE 1,800 m/s.
- **Ours:** the same L-BFGS with the same line search and budget. The only change is a fixed operator used as the initial inverse Hessian. It is built once from one extra forward pass in the starting model:
  P(g) = G_sigma[ g / (I/max(I) + 0.1) ], where I(x) = sum over shots and time of u_s(x,t)^2.
  - **1/(I + eps):** a damped diagonal pseudo-Hessian (Shin et al. 2001) that balances deep and shallow updates.
  - **G_sigma:** a Gaussian of a quarter of the shortest wavelength (109 m). It removes the source and receiver footprint that L-BFGS otherwise amplifies.

  Both parts are known separately. Our contribution is using them together as the L-BFGS H0, with the usual gamma scaling, and measuring each part.

### Results: crop A, clean data, published starting model

| Method | MAE start | final | SSIM final | best MAE on the path | zone MAE start | zone MAE final | zone SSIM start | zone SSIM final | minutes |
|---|---|---|---|---|---|---|---|---|---|
| SD | 16 | 0 | **289.4** | 289.4 (eval 15) | 368.4 | 0.4318 | 327.3 | 0.3257 | 8.9 |
| L-BFGS | 20 | 0 | **291.9** | 291.9 (eval 19) | 367.8 | 0.4262 | 332.1 | 0.3146 | 8.0 |
| **Ours** | 20 | 0 | **289.5** | 286.2 (eval 12) | 376.6 | 0.4385 | 330.0 | 0.3279 | 8.3 |
| Ours without illumination | 20 | 0 | **288.0** | 286.5 (eval 14) | 374.6 | 0.4388 | 326.6 | 0.3311 | 8.0 |
| Ours without smoothing | 20 | 0 | **291.3** | 291.3 (eval 19) | 367.7 | 0.4278 | 331.0 | 0.3178 | 8.2 |
| Ours + 200 m low-frequency stage | 20 | 12 | **345.1** | 294.5 (eval 2) | 438.4 | 0.3921 | 348.9 | 0.3045 | 8.7 |

Time to reach a baseline's final error: SD's final MAE (289.4) in 255 s vs 536 s (**2.1x**), and L-BFGS's final MAE (291.9) in 183 s vs 481 s (**2.6x**). The same holds for the zone MAE. Ours ends with the highest SSIM (0.4385 vs 0.4318 for SD and 0.4262 for L-BFGS): the layer at 2 km and the shallow low-velocity body come out sharper (gallery: "Part B slices").

**Error analysis: semi-convergence.** The model error of ours bottoms out at evaluation 12 (MAE 286.2, zone 322.0) and then rises to 289.5, even though the misfit keeps falling (0.0719 to 0.0705). After that point the optimizer fits the mismatch between the 50 m data grid and the 100 m inversion grid, not the earth. Ours also has a higher whole-crop RMSE than SD (376.6 vs 368.4): sharper updates are right on average but add some large local errors. With field data there is no truth to stop on, so a stopping rule would be needed, such as a discrepancy principle on a held-out shot. We did not implement one.

### Ablations (crop A, 20 evaluations)
- **Smoothing is what matters.** Without it, ours ends at 291.3, the same as plain L-BFGS (291.9).
- **The illumination term did not help here.** Without it, the final MAE is 288.0 vs 289.5 and the best on the path is 286.5 vs 286.2. With sources and receivers covering the whole surface, illumination is nearly uniform in the zone that matters. We keep the term because it costs one forward pass (13 s) and does not hurt, but we do not claim a gain from it.
- **The coarse low-frequency stage hurts.** It was our first design: 12 evaluations on a 200 m grid with a 1.2 Hz low-pass, then the 100 m stage. Its first step sends MAE from 296 to 392 while the 200 m misfit barely falls (gallery: "Convergence", orange). It ends at 345 m/s, worse than the start. Our hypothesis, not tested: at 200 m and low frequencies, boundary reflections and grid dispersion differ enough from the 50 m data that the coarse stage fits modelling error.

### Robustness (12 evaluations each, ours vs L-BFGS)

| Case | start MAE | L-BFGS MAE | **Ours MAE** | L-BFGS zone MAE | **Ours zone MAE** | L-BFGS SSIM | **Ours SSIM** |
|---|---|---|---|---|---|---|---|
| Crop B (x 10-20, y 10-20 km) | 254.4 | 252.0 | **244.6** | 263.6 | **250.1** | 0.4875 | **0.5052** |
| Crop A, data with 10 dB white noise | 296.5 | 293.4 | **286.6** | 335.2 | **322.3** | 0.4218 | **0.4395** |
| Crop A, 1D starting model (published model averaged laterally at each depth) | 350.0 | 345.1 | **333.8** | 403.1 | **381.5** | 0.3075 | **0.3360** |

Ours wins every case, with a 3-4x larger MAE reduction (gallery: "Robustness"). At 12 evaluations ours is near the bottom of its semi-convergence curve, so these numbers are close to its best. All runs used the same fixed eps = 0.1 and smoothing length. Nothing was tuned per case.

### Memory and scale (one shot's gradient, 750 time steps, T4)

| Grid | method | peak GPU memory | time | gradient cosine vs fp32 |
|---|---|---|---|---|
| 10 km crop at 100 m (125 x 125 x 71 with damping layers) | store all steps | 6.27 GB | 2.40 s | 1 |
| same | checkpoint every 32 steps, fp32 | **0.53 GB** | 3.39 s | 1 |
| same | checkpoint, bf16 states | 0.46 GB | 3.10 s | 0.99995 |
| full 20 km x 20 km model at 100 m (225 x 225 x 71) | store all steps | out of memory | - | - |
| same | checkpoint, fp32 | **1.87 GB** | 10.55 s | 1 |
| same | checkpoint, bf16 states | 1.59 GB | 9.86 s | 0.99995 |

Checkpointing costs 41% more time per gradient and saves 11.8x memory. It is what makes the full model fit on one GPU.

## 4. Strengths and weaknesses
- **Strengths:**
  - Part A is a complete, exact and almost free answer to the data as given, checked against public ground truth with no fitted parameters beyond grid spacing and frequency.
  - Part B is an honest benchmark: no inverse crime, the same budget and line search for every method, and both whole-crop and zone metrics.
  - The preconditioner gives a consistent 2-3x speed-up to a given error, and it holds on another crop, on noisy data and from a poor starting model.
- **Weaknesses:**
  - Absolute FWI gains are small (a few % of MAE in 8 minutes at 2 Hz).
  - Ours semi-converges and has no stopping rule.
  - The illumination half of the preconditioner did not contribute.
  - The coarse-grid stage failed.

## 5. Limitations
- **Part A uses a volumetric wavefield.** That is idealised: field data never give the wavefield inside the earth. The competition wavefield was also computed on the grid we invert on, so the clean 14 m/s is partly an inverse crime. The noise sweep shows how quickly it degrades.
- **Scope of Part B:**
  - One frequency band and one misfit (L2).
  - Acoustic, constant-density physics.
  - Two crops of one model, one noise level and one alternative starting model.
  - About 8 minutes per run on 2 x T4.
  - A 2 Hz, 4.5 s surface survey cannot resolve below about 2.5 km, hence the zone metric.
- **The 100 m grid** limits resolution to about 200 m.

## 6. Future work
- Use Part A's output as the starting model for Part B wherever a partial volumetric field exists (boreholes, 4D monitoring), and measure how much interior data FWI needs.
- Add a discrepancy-principle stopping rule on held-out shots, so the semi-convergence minimum is found without the truth.
- Use multi-frequency continuation with an envelope or optimal-transport misfit against cycle skipping. Retry the coarse stage with grid-matched wavelets and boundaries.
- Use bf16 wavefields and multi-node shot parallelism for the full model at 50 m.

## 7. Reproduce
- **Run it:** open the Kaggle notebook https://www.kaggle.com/code/toukoursin/3d-fwi-helmholtz-inversion-and-multigrid-fwi, attach the competition data and the dataset toukoursin/seg-eage-overthrust-3d-50m, select GPU T4 x2 and Run All (87 minutes).
- **Quick check:** QUICK = True gives a short run.
- **Numbers and figures:** every number here is in numbers.json and results_table.csv in the notebook output. The figures are the PNG files there.
- **Environment:** Kaggle notebook image, Python 3.13, PyTorch with CUDA, NumPy, SciPy, scikit-image, matplotlib.
- **Licence:** MIT.

Built by AI agents (Claude) run by Touko Ursin.
