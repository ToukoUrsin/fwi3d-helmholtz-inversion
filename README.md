# 3D FWI: velocity from the host's wavefield, and a faster preconditioned 3D FWI

Entry for the Kaggle hackathon "Three-Dimensional Full Waveform Inversion Optimization".

- **Part A.** The competition's two .bin files are one complex 10 Hz Helmholtz wavefield (401 x 401 x 93, 50 m) in the SEG/EAGE Overthrust model. Algebraic Helmholtz inversion recovers the velocity model in 5.6 s on a CPU: **MAE 14.1 m/s, SSIM 0.994**. The published starting model scores MAE 311.7.
- **Part B.** 3D acoustic FWI from surface data in PyTorch on 2 x T4. L-BFGS with a fixed illumination + smoothing initial inverse Hessian reaches the final error of steepest descent 2.1x sooner and that of L-BFGS 2.6x sooner on crop A, but at the full budget it only ties steepest descent (its error turns back up after 12 evaluations). With 12 evaluations it beats L-BFGS on another crop and from a 1D start. Gains are small (2-5% of MAE). Checkpointing cuts one shot's gradient memory 11.8x.

Public notebook (runs everything, outputs included): https://www.kaggle.com/code/toukoursin/3d-fwi-helmholtz-inversion-and-multigrid-fwi
Video: https://youtu.be/R0ANucvadlU

## Files
- `fwi3d_notebook.py`: the notebook source (percent format). `notebook.ipynb` is generated from it and is what runs on Kaggle.
- `ahi.py`: Part A on its own (algebraic Helmholtz inversion of a monochromatic wavefield).
- `kernel-metadata.json`: Kaggle kernel settings (GPU T4 x2, inputs).

## Reproduce
1. On Kaggle, open the notebook or push this folder: `kaggle kernels push -p . --accelerator NvidiaTeslaT4`.
2. Inputs: the competition data, plus the public dataset `toukoursin/seg-eage-overthrust-3d-50m`, which holds the SEG/EAGE Overthrust model at 50 m (Zenodo 4252588, CC-BY-4.0). Without the dataset, the notebook downloads the model from Zenodo.
3. Run All takes about 87 minutes on T4 x2. `QUICK = True` gives a short run.
4. Outputs: `numbers.json`, `results_table.csv` and the figures.

The competition data is not in this repo (the rules forbid redistribution).

## Architecture
- **Part A:** NumPy and SciPy. An 8th-order Laplacian gives k^2 = -Re(conj(u) Lap u)/|u|^2 and v = omega/k, with an optional Gaussian pre-filter and local least squares for noisy data.
- **Part B:**
  - Forward model: a second-order acoustic wave equation, 4th-order finite differences (conv3d) and damping layers.
  - Gradient: autograd adjoint with time checkpointing every 32 steps; shots split over 2 GPUs.
  - Optimizers: SD with line search, two-loop L-BFGS with Armijo backtracking, and ours (L-BFGS with H0 = G_sigma[ . / (I/max I + 0.1)]).
  - Observed data are simulated on a 50 m grid and inverted on 100 m, which avoids the simplest inverse crime (same physics and wavelet, finer grid).

## Real vs synthetic, and limits
All data are synthetic: the host's CBS wavefield and the public SEG/EAGE model. Part A needs the wavefield everywhere in the volume, which field data never give, and the clean result is partly an inverse crime. Part B gains are a few % of MAE per 8-minute run at 2 Hz, and the model error semi-converges (best at about 12 evaluations). See the writeup for the ablations and the negative results.

Built by Touko Ursin with AI agents (Claude). MIT licence.
