# SH2150 homework: ML architectures tried (HW1-HW4)

Context file for Claude. Read this first, then open a light notebook only when you need the code.
It records what was built and measured. "Reported" marks explanations and conclusions taken from our four homework reports, not added by Claude.

| File | Source | Status |
|---|---|---|
| `HW1_light.md` | `Assignment_1_Final.ipynb`, kept outside the repo | Complete. `HW_1/Assignment_1.ipynb` in the repo is only the empty template |
| `HW2_light.md` | `HW_2/Assignment_2.ipynb` | Complete |
| `HW3_light.md` | `HW_3/Assignment_3.ipynb` (U-Net scaffolding is in `HW_3/assignment3_utils.py`) | Complete |
| `HW4_light.md` | `HW_4/Assignment_4_merged.ipynb` | Complete. A few comments differ from the P1-P5 notebooks |

Figures were removed. Everything is PyTorch and trained with Adam.

## Overview

| Model | HW | Task | Main result |
|---|---|---|---|
| Logistic regression | 1 | Binary classification, 2 inputs | 97.5% train, 100% validation (20 points) |
| Tanh MLP, [4, 2] and [32, 16] | 1 | same | 100% train and validation |
| Cubic regression, MSE or Gaussian NLL | 1 | Two photon energies | 1.5-1.8% error, about 1% when weighted |
| K-means on 5 features | 2 | 3-class galaxy images | about 47% test accuracy |
| MLP on 5 features | 2 | same | about 64% |
| 2D CNN | 2 | same | about 75% |
| Flow matching, MLP | 3 | 2D Gaussian mixture | All 5 modes recovered with 20 Euler steps |
| Flow matching, U-Net | 3 | 32x32 RGB galaxy images | Samples judged by eye only |
| Score network + SDE sampling, U-Net | 3 | same | Samples judged by eye only |
| 1D CNN | 4.1 | V(x) to 5 energy levels | RMS 22-83 meV |
| Two-head 1D CNN | 4.1 | V(x) to ground state and E0 | E0 RMS 37 meV |
| MLP with physics loss | 4.2 | Two-point toy model | Max E error 1.59 d to 0.026 d |
| Physics-informed CNN | 4.3 | Few or noisy labels | E0 RMS 217 to 101 meV at N=20 |
| PINN with trainable energy | 4.4 | One potential, no data | E0 error 2.2e-3 eV |
| Variational network (deep Ritz) | 4.4 | same | E0 error 3.0e-4 eV |
| Two-network inverse PINN | 4.4 | Noisy ground state to V(x) | 0.08-0.16 eV where psi0 is large |
| MLP regression | 4.5 | 4 levels to V(x) | Fails: averages mirror images |
| Conditional flow matching, MLP | 4.5 | 4 levels to samples of V(x) | Level errors 23-37 meV |

## HW1: classification and regression (Compton scattering)
Data: (theta, E) points, 100 labelled (classes A and B) and 869 unlabelled after cleaning. The labelled set was split 80/20, stratified by class.

| Classifier | Setup | Parameters | Final train loss | Accuracy train / validation |
|---|---|---|---|---|
| Logistic regression | lr 1e-2, 10000 epochs | 3 | 0.188 | 97.5% / 100% |
| MLP [32, 16] | tanh, sigmoid output, lr 1e-3, 7500 epochs | 641 | 3.4e-5 | 100% / 100% |
| **MLP [4, 2]** (chosen) | same | 25 | 1.8e-3 | 100% / 100% |

- All use binary cross-entropy, full batch.
- **Input scaling mattered:** with raw inputs (E up to 650 keV, theta below 1) the MLP trained badly for some seeds. Dividing E by 100 made the runs consistent.
- The two MLPs disagree on 1 of 869 unlabelled points, so the smaller one was used.
- Reported: the logistic model is limited by its straight boundary at small angles, and 20 validation points are too few to separate the classifiers.

**Regression:** per predicted class, a cubic in t = 1 - cos(theta) without bias, Adam with lr 1e3, 25000 epochs. The incident energy comes from the linear coefficient.

| Loss | E0 class A [keV] | E0 class B [keV] |
|---|---|---|
| MSE | 1155.5 | 1308.4 |
| Gaussian NLL, variance linear-fitted against t | 1161.1 | 1318.4 |
| True values (Co-60) | 1173.2 | 1332.5 |

- The noise grows with t, which is why the weighted loss was tried.
- Results move by a few keV with the seed, comparable to the effect of the weighting.
- Reported: the remaining underestimate is mainly due to truncating the Taylor series.

## HW2: galaxy image classification
Data: `galaxies`, 128x128 RGB, classes disturbed / merging / spiral, 2100 train, 450 validation, 450 test (balanced).

**Hand-crafted features.** Eight were computed and standardized. `mean_intensity` was dropped for correlation (0.89 with std), then `ellipticity` and `edge_density` for low class separation. Kept: std intensity, asymmetry, colour ratio, concentration, radius.
The largest class separation came from asymmetry (1.13), colour ratio (0.94) and radius (0.93).

| Model | Setup | Recall: disturbed / merging / spiral | Mean |
|---|---|---|---|
| K-means | k=3, n_init=50, clusters mapped to majority class | 0 / 0.57 / 0.83 | 0.47 |
| MLP | 5-25-15-3, ReLU then tanh, full batch, lr 1e-3, 300 epochs | 0.67 / 0.61 / 0.63 | 0.64 |
| CNN | below | 0.82 / 0.70 / 0.72 | 0.75 |

Recalls are from the test confusion matrices. K-means never predicts "disturbed", while the MLP and CNN over-predict it. The MLP has 588 parameters.

**CNN:** 4 x (Conv2d 3x3 + ReLU + MaxPool2) with channels 3-4-8-16-32, then 2048-64-3. Cross-entropy, lr 1e-3, batch 32, 30 epochs, random horizontal and vertical flips. Final losses: train 0.35, validation 0.61 (MLP: about 0.75 and 0.87). 137547 parameters, 95% of them in the first linear layer.

Reported:
- The MLP is limited by the features, not by its capacity.
- In the CNN, t-SNE shows the classes separating only from block 4 onwards.
- Longer CNN runs overfit. Untried next steps: dropout or weight decay, random rotations, keeping the epoch with the best validation loss.

## HW3: generative models (flow matching and diffusion)
- **Path:** x_t = alpha_t z + beta_t eps, with noise at t=0 and data at t=1. Linear schedulers alpha = t, beta = 1 - t. Non-linear ones also tried: alpha = 2t - t^2, beta = 1 - t^2.
- **Training:** the network regresses the conditional vector field. Gradient norm clipped at 1, lr 1e-3.
- **Sampling:** Euler steps for the ODE, Euler-Maruyama for the SDE.

**2D toy:** 5-mode Gaussian mixture. MLP with input (x, t), 4 hidden layers of 64, SiLU. 1000 steps, batch 1000. Final loss about 9.
- Reported: 20 Euler steps look the same as 1000 because the paths are nearly straight, while 2 steps fail.
- Reported: the loss has a non-zero floor, because the same (x_t, t) can come from different data points.

**U-Net on 32x32 galaxies (2100 images):**
- Channels [32, 64, 128], 2 residual layers per stage, 40-dimensional Fourier time embedding.
- Residual layer: (SiLU, BatchNorm, Conv 3x3), add time embedding, (SiLU, BatchNorm, Conv 3x3), add input.
- Strided-conv downsampling, bilinear upsampling, additive skip connections.
- 5000 steps, batch 250, about 8 min on a GPU, 100 sampling steps.
- Final-batch loss: 216 linear, 604 non-linear in the notebook (257 and 609 in the report, from a different run). The targets differ and the loss is noisy, so these are not a quality comparison.
- Reported: samples look like galaxies but lack fine detail such as spiral arms. The non-linear schedulers seem to add some finer detail.

**Diffusion:** a second U-Net of the same shape learns the conditional score, with t in [0, 0.99] because the target diverges at t=1. SDE sampling used sigma = 0, 0.25, 0.5, 1 with 1000 steps.
- Final score loss is of order 1e5, dominated by the 1/beta_t^2 factor near t=1.
- Reported: little change up to sigma = 0.25, colour specks from 0.5, worse at 1. This is attributed to an inaccurate score near t=1, beyond the trained range.

No quantitative sample metric was computed.

## HW4: physics-aware ML (1D quantum dot)
Task: 1D Schrodinger equation, infinite well of 5 nm, V(x) on 99 grid points. 5000 training and 500 validation potentials (random Fourier series), plus 10 out-of-distribution (OOD).

### Problem 1: supervised CNN surrogate
**EnergyCNN:** 2 x (Conv1d 3 + ReLU + MaxPool2) with channels 1-16-32, AdaptiveAvgPool to 32, then 1024-128-5. MSE on normalized energies, full batch, lr 1e-3, 150 epochs.
- Validation RMS for E0-E4: 60, 83, 74, 43, 22 meV (4-14% of the spread of each level).
- OOD errors are 4-9 times larger, even for a constant +3 eV offset.
- Speed on CPU: 13.4x faster than `eigh` and 7.8x faster than the tridiagonal solver in a batch of 500. One at a time: 1.4x and 0.82x.
- Break-even needs more than 1e5 evaluations (training took 38 s).

**WavefunctionCNN:** same trunk, two linear heads: psi0 (99 values) and E0. Loss weights 2:1, lr 3e-3 with cosine annealing, 300 epochs.
- E0 RMS 37 meV; psi0 relative L2 error: mean 0.095, median 0.069, max 0.55. Predicted psi0 is noisy from point to point.
- The sign of psi0 has to be fixed, otherwise MSE targets are ambiguous.

### Problem 2: toy model with a physics loss
MLP 2-10-10-3 with tanh, (V0, dV) to (E, psi1, psi2). 3 labelled points, 189 collocation points, lr 5e-3, 1000 steps. Loss = data + eigenvalue residual + normalization.
- Ground state, max E error: 1.59 d (data only) to 0.026 d (with physics).
- Excited state: physics terms alone fail (5.4 d), because any eigenpair satisfies them. Adding branch and sign penalties gives 0.062 d.
- Measured energies shifted by 0.5 d: a trainable correction c*I in the Hamiltonian recovers c = 0.507 d.

### Problem 3: physics-informed CNN
WavefunctionCNN with data + Schrodinger residual + normalization losses, lr 3e-3 cosine, 300 epochs. "Physics all" evaluates the physics terms on all 5000 potentials, labelled or not.

| N = 20 labels | E0 RMS [meV] | psi0 rel. L2 |
|---|---|---|
| Data only | 217 | 0.26 |
| Physics all, plain residual (weight 3e-4) | 269 | 0.40 |
| Physics labelled, preconditioned | 203 | 0.26 |
| **Physics all, preconditioned** | **101** | **0.15** |

- Preconditioning multiplies the residual by the inverse kinetic matrix T^-1. Reported: without it, rapidly oscillating errors dominate the residual.
- The gain shrinks with more labels: E0 RMS 339 to 123 meV at N=10, 52 to 47 meV at N=500.
- Label noise 0.2: physics all is the most robust (N=50: 87 against 289 meV for data only).

### Problem 4: PINNs for a single potential
Network: 3 x 32 tanh MLP, multiplied by (x + L/2)(L/2 - x) so the boundary conditions hold exactly. lr 3e-3 to 3e-5 cosine.

| Method | Loss | Steps | E0 error | Time |
|---|---|---|---|---|
| PINN, trainable E | Residual at 199 points + normalization | 8000 | 2.2e-3 eV | 10.0 s |
| Variational | Rayleigh quotient, first derivatives only | 3000 | 3.0e-4 eV | 1.9 s |

- The PINN result depends on the starting energy: it found E0 or E2, never E1, and collapsed to psi = 0 from 6 eV.
- The variational method gets the first excited state by projecting out the ground state (error 1.4e-5 eV).
- **Inverse problem:** two networks, psi(x) and V(x), 20000 steps, from a noisy psi0. RMS error of V is 0.08-0.16 eV where psi0 is large and 0.33-0.65 eV elsewhere. The direct formula is exact without noise but fails with it (5.5 eV or more).

### Problem 5: inverse design
Input: the four lowest levels. Output: V(x) on 99 points.

**Direct regression:** MLP 4-256-256-256-99, SiLU, MSE, batch 128, lr 1e-3, early stopping (epoch 13). Validation MSE 0.77 eV^2 against a variance of 1.25. V(x) and V(-x) have identical spectra, so the network predicts roughly their average, and its levels are off by 80-403 meV.

**Conditional flow matching:** MLP with 4 x 512 SiLU layers. Input: noisy potential, 32 time features, 4 energies (with 0.02 eV noise). 20000 steps, batch 256, lr 1e-3 cosine, about 50 s. Sampled with 100 Heun steps.
- Mean level errors 23-37 meV. 42% of samples have all four levels within 40 meV, against 1 in 500 for regression.
- Samples include both mirror images.
- For design, 593 of 1000 candidates met the target within 40 meV. Screening with EnergyCNN instead of the solver missed 433 of these, since its errors exceed the tolerance.

## Reported conclusions (HW4)
- A surrogate pays off only with many evaluations or an expensive solver, and only if its error is well below the required tolerance.
- Physics terms help most when labels are scarce or noisy, and only if well formulated (preconditioning, branch and sign constraints).
- Where an inverse problem has several solutions, a conditional generative model works and MSE regression does not.

## Final project and AI rules (course memo, version of 2026-11-15)
- **Project (PRO1):** solve a physics problem with ML, alone or in pairs. The topic needs approval from the course responsible. Pass/fail, with a written report and an oral presentation. Seminars: 2027-01-11 and 2027-04-02.
- **Software:** PyTorch and NumPy are the course tools. Others are allowed if you can help the teachers run the code.
- **AI allowed for:** information searching, small code snippets (a few lines), discussion, and spelling and grammar checks.
- **AI not allowed for:** solving a whole exercise, designing the overall program structure, or writing report text.
- You must understand all code handed in, and include a short AI disclosure for any use beyond information searching.
