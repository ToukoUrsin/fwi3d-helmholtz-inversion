**What this is.** Two results. Both come from one public Kaggle notebook, and Run All reproduces every number in it (timings vary a little from run to run): https://www.kaggle.com/code/toukoursin/3d-fwi-helmholtz-inversion-and-multigrid-fwi

1. **Part A: the competition data.** The two .bin files are not a velocity model. They hold one complex 10 Hz wavefield computed in the SEG/EAGE Overthrust model. We solve the Helmholtz equation for velocity, one cell at a time. This recovers the 401 x 401 x 93 model in 5.6 s on a CPU, with **MAE 14.1 m/s and SSIM 0.994** against the public Overthrust model. On the same cells, the published smooth starting model scores MAE 311.7 m/s and SSIM 0.313 (over the whole volume, including the 8-cell border, it scores 276.6; the log prints both). There are no iterations and no forward solves.
2. **Part B: the realistic case.** We use surface shot gathers only (16 shots, 10,201 receivers, 2 Hz) and run 3D acoustic time-domain FWI in PyTorch on 2 x T4. Our optimizer is L-BFGS whose initial inverse Hessian is a fixed illumination-plus-smoothing operator. On crop A it reaches the final model error of steepest descent **2.1x sooner** (255 s vs 536 s) and that of L-BFGS **2.6x sooner** (183 s vs 481 s). At the full 20-evaluation budget it only ties steepest descent (MAE 289.5 vs 289.4), because its error turns back up after evaluation 12 (section 3). With 12 evaluations it beats L-BFGS on a second crop and from a 1D starting model: MAE falls 3.9-4.6% from the start, against 0.9-1.4% for L-BFGS. The absolute gains are small (2-5% of MAE at 2 Hz). Checkpointing the time loop cuts gradient memory 11.8x, so one shot's gradient on the full 20 x 20 km model fits in 1.9 GB on a T4.

Video (2:44): https://youtu.be/R0ANucvadlU. Three spoken lines in the video say more than the data support; the writeup is the reference: (1) "no inverse crime" should be "a weak form of avoiding the inverse crime" (finer data grid, same physics); (2) the "noisy data" case is not a separate win, because the noise run repeats the clean run (section 3, Robustness); (3) "the full model fits on one GPU" means one shot's gradient fits, and no full-model inversion was run. The notebook's opening heading says "Exact velocity"; the result is MAE 14.1 m/s, not exact. Code (MIT): https://github.com/ToukoUrsin/fwi3d-helmholtz-inversion. Built by AI agents (Claude) run by Touko Ursin. Track 1: Optimization Algorithm Innovation.

## 1. What the competition data is

The page describes "a complex-valued 3D Overthrust model" in two raw files and gives no grid size. Each file is 59,817,972 bytes, which is 14,954,493 float32 values = 401 x 401 x 93. Read in C order with depth last, the volume is smooth, oscillates around zero and has one sharp peak at index (50, 50, 10). It is not a velocity model. It is one monochromatic wavefield from a point source, stored as real and imaginary parts. This is the kind of field a convergent Born series (CBS) Helmholtz solver produces. No shot gathers, starting model or baseline optimizer are attached, so we built both cases ourselves from public data.

Two physical constants make the field usable:
- **Grid spacing.** The SEG/EAGE Overthrust model is 20 km x 20 km x 4.65 km, so 401 and 93 samples mean 50 m spacing.
- **Frequency.** The median of v_true * k over the volume is omega * dx = 3141.55 m/s, which gives f = 9.9999 Hz at 50 m.

The notebook uses the round values f = 10 Hz and dx = 50 m. The true model is used only to confirm f (the median above) and to score the result; nothing is fitted to it.

**External data (rule 2.6c).** We use the public SEG/EAGE 3D Overthrust model and its published smooth starting model (Aminzadeh et al. 1995; release by P. A. Witte, Zenodo record 4252588, CC-BY-4.0). They are resampled to 50 m in the public Kaggle dataset toukoursin/seg-eage-overthrust-3d-50m, and the notebook falls back to downloading from Zenodo. The competition files are read from the competition mount and never copied.

## 2. Part A: algebraic Helmholtz inversion (AHI)

Away from the source, (Lap + k(x)^2) u = 0. So k^2 = -Re(conj(u) Lap u) / |u|^2 and v = omega / k.
- We use an 8th-order finite-difference Laplacian and clip to [1400, 7000] m/s.
- Metrics cover the volume minus an 8-cell border (the stencil and the boundary).

This is not new mathematics. MR elastography uses the same algebraic inversion to turn a measured shear wavefield into tissue stiffness, and the pointwise model update of wavefield-reconstruction inversion (WRI; van Leeuwen and Herrmann 2013) solves the same equation for the model once a wavefield is known. What is new here is the reading of the competition files: they already hold the full interior wavefield, so one such step answers the problem as posed.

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

The starting model scores 312. At 40 dB the plain inversion is already worse than the starting model. The pre-filter + LS variant stays better than the starting model down to 10 dB, but its clean-data error is 185 m/s instead of 14.

**Why this is not the end.** AHI needs the wavefield at every point inside the earth, and field data give it only at the surface. Part A answers the question the data literally poses. Part B is the realistic question.

## 3. Part B: surface-data 3D FWI

### Setup
- **Engine.** Second-order acoustic wave equation: 4th-order finite differences in space (a conv3d Laplacian, faster than slicing on T4), 2nd order in time, damping layers on all six faces.
- **Gradient.** PyTorch autograd, which is the adjoint-state method done by the framework. The time loop is checkpointed every 32 steps: only the two wavefield states at the start of each chunk are stored, and each chunk is recomputed in the backward pass. Shots are split over 2 x T4 with threads.
- **Model.** 10 km x 10 km x 4.6 km crops of the Overthrust model on a 100 m grid (101 x 101 x 47 cells). Crop A is x 0-10 km, y 0-10 km; crop B is x 10-20 km, y 10-20 km.
- **Survey.** 16 sources (a 4 x 4 grid) and 10,201 receivers every 100 m, all at 200 m depth. Ricker wavelet with a 2 Hz peak; 4.5 s record.
- **Avoiding the simplest inverse crime.** Observed data are simulated on a 50 m / 3 ms grid with the true model. The inversion runs on 100 m / 6 ms, so it cannot replay the operator that made the data. The physics, wavelet and damping are the same, so this is a weak form of avoiding it.
- **Same for every method:** L2 misfit, data, mute above the receiver depth, velocity bounds [1500, 6500] m/s, starting model (the published smooth model unless stated) and budget of misfit+gradient evaluations (20 on crop A, 12 in the robustness runs). One gradient over 16 shots takes about 24 s.
- **Error zones.** Error is reported over the whole crop and over the "zone" 0.3-2.5 km deep, the part a 4.5 s, 2 Hz surface survey can see.

### Baselines and ours
- **SD:** steepest descent with backtracking line search, 15 iterations (16 gradients and 19 extra forward runs).
- **L-BFGS:** the standard two-loop recursion, history 5. Armijo backtracking with quadratic interpolation; first step 100 m/s; at most 300 m/s change per iteration. In the log the unit step passes Armijo at every iteration, so L-BFGS uses exactly one evaluation per iteration and is held back by the step cap. It ends worse than SD. A better-tuned L-BFGS (strong-Wolfe, expanding first step) might close part of the gap to ours; we did not test that.
- **Ours:** the same L-BFGS with the same line search and budget. The only change is a fixed operator used as the initial inverse Hessian. It is built once from one extra forward pass in the starting model:
  P(g) = G_sigma[ g / (I/max(I) + 0.1) ], where I(x) = sum over shots and time of u_s(x,t)^2.
  - **1/(I + eps):** a damped diagonal pseudo-Hessian (Shin et al. 2001) that balances deep and shallow updates.
  - **G_sigma:** a Gaussian of a quarter of the shortest wavelength (109 m). It removes the source and receiver footprint that L-BFGS otherwise amplifies.

  Both parts are standard FWI practice: pseudo-Hessian scaling and gradient smoothing are both used inside preconditioned l-BFGS (for example in the SEISCOPE optimization toolbox; Métivier and Brossier 2016). Our contribution is small: this specific operator as the L-BFGS H0, with the usual gamma scaling, an equal-budget benchmark against SD and L-BFGS, and an ablation of each part. Note that P = G D is not symmetric, so strictly it is not a valid symmetric positive-definite H0; D^1/2 G D^1/2 would be the clean form (future work). Part of the gain may simply be that smoothing changes the effective step length under the max-norm step cap; the ablations cannot separate that from a curvature effect.

### Results: crop A, clean data, published starting model

| Method | evaluations | final MAE | best MAE on the path | final RMSE | final SSIM | final zone MAE | final zone SSIM | minutes |
|---|---|---|---|---|---|---|---|---|
| Start (published smooth model) | - | 296.5 | - | 368.1 | 0.412 | 341.3 | 0.284 | - |
| SD | 16 gradients + 19 forward | **289.4** | 289.4 (eval 15) | 368.4 | 0.4318 | 327.3 | 0.3257 | 8.9 |
| L-BFGS | 20 | 291.9 | 291.9 (eval 19) | 367.8 | 0.4262 | 332.1 | 0.3146 | 8.0 |
| **Ours** | 20 | 289.5 | **286.2 (eval 12)** | 376.6 | 0.4385 | 330.0 | 0.3279 | 8.3 |
| Ours without illumination | 20 | **288.0** | 286.5 (eval 14) | 374.6 | **0.4388** | **326.6** | **0.3311** | 8.0 |
| Ours without smoothing | 20 | 291.3 | 291.3 (eval 19) | 367.7 | 0.4278 | 331.0 | 0.3178 | 8.2 |
| Ours + 200 m low-frequency stage | 12 at 200 m + 20 | 345.1 | 294.5 (eval 2) | 438.4 | 0.3921 | 348.9 | 0.3045 | 8.7 |

Time to reach a baseline's final error: SD's final MAE (289.4) in 255 s vs 536 s (**2.1x**), and L-BFGS's final MAE (291.9) in 183 s vs 481 s (**2.6x**). These are times to reach each baseline's error at a fixed 20-evaluation budget, from one deterministic run each, and ours reaches them on the way down to its minimum. At the full budget ours only ties SD on MAE and is worse on RMSE. Of the three methods ours ends with the highest SSIM (0.4385 vs 0.4318 and 0.4262); the no-illumination ablation is marginally higher still (0.4388).

**Error analysis: semi-convergence.** The model error of ours bottoms out at evaluation 12 (MAE 286.2, zone 322.0) and then rises to 289.5, even though the misfit keeps falling (0.0719 to 0.0705). Our hypothesis, not tested: after that point the optimizer fits the modelling mismatch between the 50 m data grid and the 100 m inversion grid, not the earth. Ours also ends with a higher whole-crop RMSE than SD (376.6 vs 368.4) and than the starting model (368.1); its RMSE rises from evaluation 4 on. Sharper updates lower the mean error but add some large local errors, and MSE is one of the official metrics. With field data there is no truth to stop on, so a stopping rule would be needed, such as a discrepancy principle on a held-out shot. We did not implement one.

### Ablations (crop A, 20 evaluations)
- **Smoothing is what matters.** Without it, ours ends at 291.3, the same as plain L-BFGS (291.9).
- **The illumination term did not help here.** Without it, the final MAE is 288.0 vs 289.5 and the best on the path is 286.5 vs 286.2. With sources and receivers covering the whole surface, illumination is nearly uniform in the zone that matters. We keep the term because it costs one forward pass (13 s) and does not hurt, but we do not claim a gain from it.
- **The coarse low-frequency stage hurts.** It was our first design: 12 evaluations on a 200 m grid with a 1.2 Hz low-pass, then the 100 m stage. Over its 12 evaluations MAE rises from 296 to 392 while the 200 m misfit barely falls (gallery: "Convergence", orange). It ends at 345 m/s, worse than the start. Our hypothesis, not tested: at 200 m and low frequencies, boundary reflections and grid dispersion differ enough from the 50 m data that the coarse stage fits modelling error.

### Robustness (12 evaluations each, ours vs L-BFGS)

| Case | start MAE | L-BFGS MAE | **Ours MAE** | L-BFGS zone MAE | **Ours zone MAE** | L-BFGS SSIM | **Ours SSIM** | start RMSE | L-BFGS RMSE | Ours RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| Crop B (x 10-20, y 10-20 km) | 254.4 | 252.0 | **244.6** | 263.6 | **250.1** | 0.4875 | **0.5052** | 313.8 | **312.6** | 313.9 |
| Crop A, 1D starting model (published model averaged laterally at each depth) | 350.0 | 345.1 | **333.8** | 403.1 | **381.5** | 0.3075 | **0.3360** | 455.6 | 449.2 | **434.1** |
| Crop A, data with 10 dB band-limited (<= 6 Hz) Gaussian noise | 296.5 | 293.4 | **286.6** | 335.2 | **322.3** | 0.4218 | **0.4395** | 368.1 | **367.4** | 369.7 |

On crop B and from the 1D start, ours has the lower MAE and zone MAE and the higher SSIM, with a 3-4x larger MAE reduction (gallery: "Robustness"). On RMSE it is better from the 1D start but slightly worse on crop B. **The noise row tests nothing:** the 10 dB noise is incoherent across 10,201 receivers and 16 shots and stacks out of the gradient, so both trajectories match their clean runs to within 0.03 m/s at every evaluation. It shows insensitivity to this kind of noise, not a separate win. The 12-evaluation budget was chosen because ours is near the bottom of its crop-A semi-convergence curve there, which was found with the true model, so these numbers flatter ours. All runs used the same fixed eps = 0.1 and smoothing length; nothing was tuned per case.

### Memory and scale (one shot's gradient, 750 time steps, T4)

| Grid | method | peak GPU memory | time | gradient cosine vs fp32 |
|---|---|---|---|---|
| 10 km crop at 100 m (125 x 125 x 71 with damping layers) | store all steps | 6.27 GB | 2.40 s | 1 |
| same | checkpoint every 32 steps, fp32 | **0.53 GB** | 3.39 s | 1 |
| same | checkpoint, bf16 states | 0.46 GB | 3.10 s | 0.99995 |
| full 20 km x 20 km model at 100 m (225 x 225 x 71) | store all steps | out of memory | - | - |
| same | checkpoint, fp32 | **1.87 GB** | 10.55 s | 1 |
| same | checkpoint, bf16 states | 1.59 GB | 9.86 s | 0.99995 |

Checkpointing costs 41% more time per gradient and saves 11.8x memory. This measures one shot's gradient only; we did not run an inversion on the full model.

## 4. Strengths and weaknesses
- **Strengths:**
  - Part A is a complete, exact and almost free answer to the data as given, checked against public ground truth with no fitted parameters beyond grid spacing and frequency.
  - Part B is an honest benchmark: data from a finer grid, the same budget and line search for every method, whole-crop and zone metrics, and the negative results reported.
  - On crop A the preconditioner reaches the baselines' final errors 2-2.6x sooner, and at 12 evaluations it beats L-BFGS on a second crop and from a poor starting model.
- **Weaknesses:**
  - Absolute FWI gains are small (a few % of MAE in 8 minutes at 2 Hz), from one run per setting with no seeds, on one velocity model.
  - The L-BFGS baseline is not tuned (no strong-Wolfe search, capped step) and ends worse than SD.
  - At equal budget ours ties SD on MAE and loses on RMSE.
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
- **Names.** The notebook slug says "multigrid" from our first design, the coarse low-frequency stage, which failed and is kept only as an ablation. Unused helper code from development (a k-ball projection, a crop C) is still in the notebook.

Built by AI agents (Claude) run by Touko Ursin.
