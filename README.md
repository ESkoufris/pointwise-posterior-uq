# Pointwise Posterior Sampling for Neural Network Uncertainty Quantification

Numerical experiments repository for the NeurIPS paper accompanying *Gaussian Process Posterior Sampling and Reproducing Kernel Hilbert Spaces* (Emmanuel Skoufris).

This repository implements and benchmarks **pointwise-posterior GP sampling** via (stochastic) gradient descent for linearized neural networks (empirical NTK), and reproduces the experimental suite of **NUQLS** (*Uncertainty Quantification with the Empirical Neural Tangent Kernel*, Wilson et al., NeurIPS 2025) to compare against NUQLS, its noisy extensions, and prior Bayesian deep learning baselines.

---

## Method Overview

Given a trained network $f(\mathbf{x}; \hat{\boldsymbol{\theta}})$ with finite-feature empirical NTK representation $\phi(\mathbf{x}) = J_{\hat{\boldsymbol{\theta}}}(\mathbf{x})$ and training feature matrix $\Phi_{\mathbf{X}}$, pointwise-posterior sampling (Section 3.3 of the RKHS manuscript) solves, for each test point $\mathbf{x}^*$, the Euclidean least-squares / ridge objective:

$$
L_{\mathbf{x}^*}(\boldsymbol{\beta}) = \left\| \phi(\mathbf{x}^*)^\top - \Phi_{\mathbf{X}}^\top \boldsymbol{\beta} \right\|^2 + \tau^2 \|\boldsymbol{\beta}\|^2, \qquad \tau \ge 0.
$$

Key properties evaluated in this repository:
- **Direct posterior mean & covariance:** Avoids Monte Carlo ensemble variance error at test points (unlike NUQLS).
- **Conservative finite-iteration variance estimates:** Any approximate iterate $\mathbf{B}_k$ satisfies $\mathbf{R}_k \succeq \mathbf{R}$, guaranteeing non-underestimation of posterior covariance prior to convergence.
- **Noiseless ($\tau = 0$) and noisy ($\tau > 0$) regimes:** Solved via GD or mini-batch SGD using Jacobian / JVP / VJP primitives.

---

## Planned Repository Structure

```text
pointwise-posterior-uq/
├── configs/                          # Reproducible YAML configs (datasets, models, hyperparams, seeds)
│   ├── convergence/                  # NTK-GP convergence experiment configs
│   ├── toy/                          # 1D toy regression & linearization geometry configs
│   ├── uci/                          # 9 UCI regression dataset configs
│   └── vision/                       # Image classification & OOD configs
├── src/
│   └── pointwise_uq/                 # Core Python package (PyTorch)
│       ├── samplers/                 # Pointwise sampler (GD/SGD), NUQLS, randomized-ridge noisy NUQLS
│       ├── baselines/                # Exact NTK-GP, DE, LLA/KFAC/VaLLA, SWAG, MC-Dropout, etc.
│       ├── models/                   # NTK-MLPs, UCI MLPs, LeNet5, ResNet9/20/32/50, WRN
│       ├── data/                     # Synthetic, UCI (70/15/15 splits), Vision & OOD loaders
│       ├── kernels/                  # Empirical NTK Jacobian, JVP, and VJP utilities
│       └── metrics/                  # SEV, RMSE, NLL, ECE, VMSP (median/skew), AUC-ROC, OOD-AUC, CI
├── experiments/                      # Experiment entrypoints (aligned with paper Section 5)
│   ├── 01_empirical_convergence/     # NUQLS Sec 4.1: SEV vs epochs/realizations & conservativeness check
│   ├── 02_toy_regression/            # NUQLS Sec 4.2 (y = x^3 + eps) & RKHS Sec 4.2.1 (b + x a^2)
│   ├── 03_uci_regression/            # NUQLS Sec 4.3 & App H.5: Energy, Concrete, Kin8nm, Naval, CCPP, Wine, Yacht, Protein, Song
│   └── 04_image_classification/      # NUQLS Sec 4.4 & App G/H: MNIST, FMNIST, CIFAR-10/100, SVHN, ImageNet (VMSP & predictive)
├── slurm/                            # UQ Bunya HPC Slurm batch scripts (--account=a_smp)
├── scripts/                          # Figure & LaTeX table generation scripts for NeurIPS
├── tests/                            # Verification tests (exact GP agreement, R_k >= R conservativeness)
├── data/                             # Local dataset cache (gitignored)
└── results/                          # Experiment logs, checkpoints, figures, tables (gitignored)
```

---

## Benchmark Roadmap (Mirrored from NUQLS, NeurIPS 2025)

| Experiment | Tasks / Datasets | Core Metrics | Target Comparisons |
| :--- | :--- | :--- | :--- |
| **01. Empirical Convergence** | Normalized Gaussian inputs, NTK-scaled MLPs (1-2 layers, width 20-100, Tanh/ReLU) | SEV vs exact NTK-GP, finite-iteration upper bound ($L_{\mathbf{x}^*}(\boldsymbol{\beta}_k) \ge K_{\mathcal{D}}(\mathbf{x}^*,\mathbf{x}^*)$), wall-clock time | Pointwise (GD/SGD) vs NUQLS vs Exact NTK-GP |
| **02. Toy Regression & Geometry** | $y = x^3 + \epsilon$ on $[-4,-2]\cup[2,4]$; quadratic manifold $f(x;\boldsymbol{\theta}) = b + xa^2$ | Qualitative uncertainty bands, exact vs linearized posterior density | Pointwise, NUQLS, DE, LLA, LA, SWAG, VI |
| **03. UCI Regression** | Energy, Concrete, Kin8nm, Naval, CCPP, Wine, Yacht, Protein, Song (70/15/15 splits) | RMSE, Gaussian NLL, ECE, wall-clock time | Pointwise (noiseless & noisy), NUQLS, Noisy NUQLS, DE, LLA/LLA-K/LLA-D, SWAG |
| **04. Image Classification** | LeNet5 / ResNet9 / ResNet50 / WRN-34-1 on MNIST, FMNIST, CIFAR-10/100, SVHN, ImageNet | VMSP violin plots (median & skew for IDC / IDIC / OOD), NLL, ACC, ECE, AUC-ROC, OOD-AUC, time | Pointwise, NUQLS, DE, SWAG, MC-Dropout, LLA*, VaLLA, BASE |

---

## HPC Workflow (UQ Bunya)

Heavy experiments (UCI & Vision) will be executed on UQ's Bunya cluster under `/scratch/user/uqeskou1` with Slurm account `a_smp`:

```bash
# On Bunya
cd /scratch/user/uqeskou1
git clone <github-repo-url>
cd pointwise-posterior-uq
```

> **Note on OneDrive:** Keep raw datasets, virtual environments, checkpoints, and large outputs out of this directory (all ignored by `.gitignore`) and mark this folder as **Always Keep on This Device** in Finder.
