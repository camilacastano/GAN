# Small DCGAN

This repo trains a small DCGAN on MNIST and compares four discriminator objectives:

- the vanilla non-saturating GAN loss
- the hinge loss
- each of the two above with **R1 gradient-penalty regularization** added

Every objective is trained with 3 seeds and in 2 initialization regimes, for 24 runs in total.



## Contents

1. [Repository layout](#repository-layout)
2. [Quick start](#quick-start)
3. [Experimental setup](#experimental-setup)
4. [Objectives](#objectives)
5. [Evaluation metrics](#evaluation-metrics)
6. [Results](#results)
7. [Figures](#figures)
8. [Discussion](#discussion)
9. [Limitations and next steps](#limitations-and-next-steps)
10. [Reproducibility notes](#reproducibility-notes)
11. [References](#references)

---

## Repository layout

```
.
├── gan.py                    # Networks, NS / hinge losses, R1, training loop, logging
├── metrics.py                # MNIST feature network, Fréchet distance, precision/recall, class coverage
├── analyze.py                # All figures + summary tables from runs/*/history.json
├── config.yaml               # Shared hyperparameters + 8 named runs (4 objectives × 2 regimes)
├── run_all.sh                # Runs every objective × 3 seeds, 2 jobs in parallel
├── gan_stabilization.ipynb   # Same pipeline, cell by cell (download → train → plot)
├── featnet.pt                # Trained MNIST classifier used as the metric feature extractor
├── real_floor.json           # Real-vs-real metric values (the best a perfect generator could score)
├── figures/                  # All plots + summary.md / summary.csv tables
├── runs/<run>_s<seed>/       # Per run: config.json, history.json, samples/epNNN.png
├── INSTABILITY_NOTE.md       # One-page note on instability and regularization
└── data/mnist.npz            # (not committed) created by the notebook or the download step
```

## Quick start

```bash
pip install torch torchvision pyyaml scipy matplotlib

# 1. Get MNIST (the notebook's first cell does this too)
mkdir -p data && cd data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -sSfLO https://raw.githubusercontent.com/fgnt/mnist/master/$f.gz
done
python - <<'EOF'
import gzip, numpy as np
rd = lambda f, o: np.frombuffer(gzip.open(f).read(), np.uint8, offset=o)
np.savez_compressed('mnist.npz',
    x=rd('train-images-idx3-ubyte.gz', 16).reshape(-1, 28, 28), y=rd('train-labels-idx1-ubyte.gz', 8),
    xt=rd('t10k-images-idx3-ubyte.gz', 16).reshape(-1, 28, 28), yt=rd('t10k-labels-idx1-ubyte.gz', 8))
EOF
cd ..

# 2. Feature network for the metrics + real-vs-real floor (~1.5 min on CPU)
python metrics.py

# 3. One run
python gan.py --run hinge_r1 --seed 0

# 4. All 24 runs (~2.5 h on 2 CPU cores; much faster on a GPU)
./run_all.sh            # standard regime
./run_all.sh stress     # stress regime

# 5. Figures and summary tables
python analyze.py
```

Available run names: `ns`, `hinge`, `hinge_r1`, `ns_r1`, plus the same four with the `_stress` suffix.


## Objectives

Here D(x) is the discriminator's raw logit and softplus(t) = log(1 + eᵗ).

| Objective | Discriminator loss | Generator loss | R1 γ |
|---|---|---|---|
| Vanilla NS | softplus(−D(x)) + softplus(D(G(z))) | softplus(−D(G(z))) | 0 |
| Hinge | max(0, 1 − D(x)) + max(0, 1 + D(G(z))) | −D(G(z)) | 0 |
| Hinge + R1 | hinge + R1 | −D(G(z)) | 10 |
| NS + R1 | vanilla + R1 | softplus(−D(G(z))) | 10 |

The four objectives form a 2 × 2 design (loss × R1), so the effect of the loss and the effect of R1 can be read separately.

## Evaluation metrics

Inception-based FID was not feasible because the Inception weights could not be downloaded in the training environment. In its place, a small MNIST CNN (3 conv layers + FC, **99.0% test accuracy**) plays Inception's role. Its 128-d penultimate features are computed for **2,000 generated vs 2,000 real test images** after every epoch.

| Metric | Meaning | Real-vs-real floor |
|---|---|---|
| **FD** ↓ | The FID formula (Fréchet distance between Gaussians fitted to the features), in classifier space. Not comparable to published FID numbers | 21.2 |
| **Precision** ↑ | Share of fakes that fall inside the real-data manifold (k-NN balls, k = 3; Kynkäänniemi et al., 2019). Roughly, sample quality | 0.86 |
| **Recall** ↑ | Share of reals that fall inside the fake manifold. Roughly, diversity | 0.87 |
| **Classes** ↑ | How many of the 10 digits the generator produces (≥ 2% of samples classified as that digit) | 10 |
| **Collapsed epochs** ↓ | Epochs with ≤ 5 classes | 0 |
| **FD jitter** ↓ | Mean \|Δ log FD\| between consecutive epochs over the last 5 epochs, i.e. late-training wobble | – |
| **‖∇D‖ late** | Mean ‖∇ₓD(x_real)‖ over the last 1,000 iterations | – |

The real-vs-real floor is the value obtained by comparing 2,000 real training images with 2,000 real test images. It is the best score a perfect generator could reach at this sample size.

## Results

All values are mean ± std over 3 seeds, at epoch 20 unless the column says otherwise.

### Standard regime (default init)

| Objective | FD final ↓ | FD best ↓ | Precision ↑ | Recall ↑ | Classes ↑ | Collapsed epochs ↓ | FD @ ep 8 ↓ | FD jitter ↓ | ‖∇D‖ late |
|---|---|---|---|---|---|---|---|---|---|
| Vanilla NS | 36.4 ± 2.1 | 35.9 ± 2.7 | 0.641 ± 0.013 | 0.887 ± 0.009 | 10 | 3.0 ± 1.4 | 157 ± 47 | 0.157 ± 0.070 | 1.28 ± 0.15 |
| Hinge | **31.8 ± 4.6** | **30.5 ± 2.8** | **0.675 ± 0.013** | 0.887 ± 0.013 | 10 | 1.7 ± 1.2 | **95 ± 13** | **0.140 ± 0.045** | 1.58 ± 0.13 |
| Hinge + R1 | 63.2 ± 16.2 | 48.1 ± 4.8 | 0.593 ± 0.020 | 0.855 ± 0.035 | 10 | 0.7 ± 0.5 | 132 ± 14 | 0.301 ± 0.067 | 0.06 ± 0.00 |
| NS + R1 | 40.9 ± 4.2 | 40.2 ± 4.3 | 0.621 ± 0.009 | 0.885 ± 0.004 | 10 | **0.3 ± 0.5** | 125 ± 8 | 0.164 ± 0.087 | 0.03 ± 0.00 |

### Stress regime (DCGAN init)

| Objective | FD final ↓ | FD best ↓ | Precision ↑ | Recall ↑ | Classes ↑ | Collapsed epochs ↓ | FD @ ep 8 ↓ | FD jitter ↓ | ‖∇D‖ late |
|---|---|---|---|---|---|---|---|---|---|
| Vanilla NS | 77.6 ± 3.2 | 76.8 ± 2.2 | 0.546 ± 0.032 | 0.821 ± 0.013 | 10 | 9.3 ± 0.9 | 1431 ± 226 | 0.215 ± 0.003 | 0.87 ± 0.09 |
| Hinge | **55.3 ± 7.8** | **53.9 ± 5.8** | **0.592 ± 0.035** | 0.857 ± 0.006 | 10 | 7.7 ± 0.5 | 741 ± 162 | **0.180 ± 0.010** | 0.98 ± 0.21 |
| Hinge + R1 | 122.0 ± 14.1 | 116.4 ± 9.3 | 0.527 ± 0.007 | 0.770 ± 0.038 | 10 | 5.3 ± 0.5 | 562 ± 34 | 0.208 ± 0.048 | 0.07 ± 0.00 |
| NS + R1 | 71.1 ± **0.4** | 65.6 ± 7.6 | 0.578 ± 0.027 | **0.869 ± 0.033** | 10 | **2.0 ± 1.4** | **382 ± 89** | 0.187 ± 0.059 | 0.03 ± 0.00 |

## Figures

### Standard regime

**Metrics vs epoch** (mean ± 1 std band; thin lines are individual seeds)

![Standard regime metrics](figures/metrics_vs_epoch.png)

**Training curves, seed 0** (D loss, G loss, D(real) − D(fake), ‖∇ₓD(x_real)‖)

![Standard regime loss curves](figures/loss_curves_seed0.png)

**Discriminator gradient norm at real images, all seeds**

![Standard regime gradient norm](figures/grad_norm_all_seeds.png)

**Samples over training** (seed 0, the same fixed noise in every panel)

![Standard regime samples over training](figures/samples_over_training_seed0.png)

**Final samples, every seed**

![Standard regime final grids](figures/final_grids_all_seeds.png)

### Stress regime

![Stress regime metrics](figures/metrics_vs_epoch_stress.png)

![Stress regime loss curves](figures/loss_curves_seed0_stress.png)

![Stress regime gradient norm](figures/grad_norm_all_seeds_stress.png)

![Stress regime samples over training](figures/samples_over_training_seed0_stress.png)

![Stress regime final grids](figures/final_grids_all_seeds_stress.png)



## References

- Goodfellow et al. (2014). *Generative Adversarial Nets.* NeurIPS. (Non-saturating loss.)
- Radford, Metz & Chintala (2016). *Unsupervised Representation Learning with Deep Convolutional GANs.* ICLR. (DCGAN.)
- Lim & Ye (2017). *Geometric GAN.* arXiv:1705.02894. (Hinge loss.)
- Miyato et al. (2018). *Spectral Normalization for Generative Adversarial Networks.* ICLR. (Hinge loss in practice.)
- Mescheder, Geiger & Nowozin (2018). *Which Training Methods for GANs do actually Converge?* ICML. (R1 regularization.)
- Karras et al. (2020). *Analyzing and Improving the Image Quality of StyleGAN.* CVPR. (Lazy regularization.)
- Heusel et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS. (FID.)
- Kynkäänniemi et al. (2019). *Improved Precision and Recall Metric for Assessing Generative Models.* NeurIPS.
