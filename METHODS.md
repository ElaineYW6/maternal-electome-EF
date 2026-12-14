# Methods

How the eight Electome Factors (EFs) in `models/` were made. Every setting below was fixed before the models were
trained; the code that implements each step is named in brackets. Values are mean ± SEM over mice.

## 1. Mice and recordings

- **Mice.** 10 control mice (C1ELS32, C2ELS18, C5ELS20, C5ELS40, C6ELS42, C7ELS11, C7ELS22, C7ELS45, ECL2ELS51,
  ECL2ELS52) and 6 early-life-stress (ELS) mice (E1ELS33, E2ELS3, E3ELS37, E4ELS39, E5ELS41, E6ELS44). The EFs are
  trained on control mice only; ELS mice are scored once, after everything else was fixed, and are never used for a
  choice.
- **Recordings** (`data/recordings.json`): home-cage LFP at 1000 Hz from wires in 8 regions (BLA, CeA, IL, MeA, NAc,
  PrL, VHipp, VTA), at pre-conception (Pre), gestation day 17 (E17), and postpartum days 1, 3, 4 (home cage),
  8, 14 and 20. On-nest bouts were scored at P1, P3, P8 and P14; licking/grooming of pups, nursing and self-grooming
  at P3. Not every mouse has every recording (`data/recordings.json` lists those that exist).
- **Not used.** E3ELS37 at P1 (76 % of the samples are flat on every channel), and any recording with a window of
  zero power (no recording of the EFs' periods has one). No other recording, window or mouse is removed, except by
  the inclusion rule (section 3).

## 2. Features  [`electome/features.py`]

- **Channels.** Wires marked inactive in the recording's CHANS file are dropped; the remaining wires of each region are
  averaged into one signal per region.
- **Windows.** Anti-aliased downsampling (`scipy.signal.resample_poly`) to 100 Hz for the guided bands and 200 Hz for
  the 1-Hz bins; non-overlapping 3-s windows from t = 0, each demeaned.
- **Spectra.** Multitaper, DPSS with time-half-bandwidth NW = 3 and K = 5 tapers (frequency resolution ±1 Hz).
- **Power**: the power spectral density integrated over each band (Simpson's rule; trapezoid for bands with ≤ 2
  frequency bins). **Coherence**: magnitude-squared coherence averaged over the band's frequency bins, for the 28
  region pairs.
- **Bands.** Guided bands 2-7, 8-12 and 14-23 Hz (inclusive): 36 × 3 = 108 features. 1-Hz bins [i, i + 1) for
  i = 2…55: 36 × 54 = 1944 features (432 power, 1512 coherence).
- **Behaviour.** For each window, the fraction of its 3 s covered by each scored behaviour.

## 3. Model input, labels and datasets  [`electome/data.py`]

- **Input.** log10 power and coherence. Per recording, all power columns together and all coherence columns
  together are min-max scaled over all windows of the recording (+ 1e-7). Then the first part of the recording is
  kept: P1 4 h, P3 3 h, P8 2 h, P4 home cage 20 min, pre-conception 10 min.
- **On-nest EF**: P1 and P3 windows; positive = at least half of the window inside an on-nest bout. P8 is scored as a
  held-out period, never trained on.
- **Maternal stage EF**: positive = every window of P1, P3 and the P4 home-cage recording; negative = every window of
  the pre-conception home-cage recording.
- **Licking EF**: P3 windows more than half on the nest; positive = more than half of the window inside a licking
  bout, negative = the other on-nest windows.
- **Licking vs self-grooming EF**: P3 windows more than half on the nest and more than half licking or self-grooming;
  positive = licking (a window that is both counts as licking).
- **Inclusion.** A mouse enters an EF (training or ELS scoring) only with at least 7 windows (20 s) of each class in
  the EF's periods. Mice per EF: on-nest, stage and licking 10 controls and 6 ELS mice; licking vs self-grooming 8
  controls (not C7ELS11, C7ELS45) and 4 ELS mice (not E2ELS3, E5ELS41).

## 4. Model  [`electome/model.py`]

A supervised non-negative matrix factorisation in the form of dCSFA-NMF (Talbot et al. 2023):

- X ≈ s W, with 10 networks W ≥ 0 (softplus of free parameters) and scores s = softplus(encoder(X)) ≥ 0.
- P(positive class) = sigmoid(φ s₀ + β), with φ > 0 and one intercept β shared by every mouse. Row 0 of W is the
  supervised network, the **EF**; s₀ is the **EF score**.
- **Loss** = reconstruction / its do-nothing value + μ × prediction / its do-nothing value, with μ = 1.
  - Reconstruction: squared error with every mouse weighted equally, divided by the same-weighted error of the
    training feature means. This equals 1 − R².
  - Prediction: cross-entropy with every mouse × class cell weighted equally, divided by ln 2 (the best constant
    guess under those weights).
  - With both terms on the same scale (1 = the do-nothing model), μ = 1 weighs explaining the signal and predicting
    the behaviour equally. With the mouse × class weights, a mouse's identity alone cannot lower the loss.
- **Encoder.** Linear, or one hidden layer (LeakyReLU) of 32 units, or a wide layer (64 units for the guided bands,
  128 for 1 Hz).

## 5. Training  [`electome/model.py`, `scripts/nmf_start.py`, `scripts/fit.py`]

1. **Start.** scikit-learn NMF with 10 components on the training windows (init `'random'` from the run seed, up to
   20000 iterations). The component with the best mean within-mouse AUC becomes row 0.
2. **Encoder pretraining.** W is held fixed. The encoder first fits the NMF scores, then minimises the reconstruction
   error, each phase until it stops improving (Adam; learning rate 3e-3 for the guided bands, 1e-3 for 1 Hz).
3. **Joint training.** Encoder, W, φ and β are trained together with Adam, learning rate 1e-3, for 12000 steps, with
   checkpoints every 50 steps (step 0 = the pretrained start). The encoder weight decay is an L2 penalty on the
   encoder weights only.
4. **Batches.** The on-nest, stage and licking EFs have 20-80× more training windows than the lick-groom EF, so they
   train on mini-batches of 2048 windows. Each batch draws the same number of windows from every mouse × class cell,
   and each window is weighted by (its full-data weight) / (its probability of being drawn), so both loss terms are
   unbiased estimates of the full-batch losses. Their NMF start is computed once per training set and seed. The
   lick-groom EF trains on the full batch.
5. **Seeds.** Each run seed sets the NMF start, the encoder initialisation and the batches: seeds 2025-2029 for the
   selection, 2025-2044 for the final model.

## 6. Model selection: nested leave-one-mouse-out  [`scripts/select_model.py`, `electome/selection.py`]

- **Choices from data.** Only the configuration and the training length are chosen from data. The configuration is
  the encoder (linear, 32, wide) × the encoder weight decay (guided bands 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1; 1 Hz 1e-4,
  1e-3, 1e-2, 3e-2, 1e-1, 3e-1): 18 configurations.
- **Fixed.** μ = 1, the shared intercept and K = 10 are not chosen.
- **Rule**, for each held-out control M, on its inner folds (train on the controls minus M and V, validate on V; for
  each validation mouse the curve is the 5-seed mean):
  1. The configuration whose mean within-mouse validation AUC curve has the highest peak (exact ties: the simpler
     encoder, then the larger weight decay).
  2. The training length: the earliest checkpoint (step 0 included) whose mean paired AUC deficit to that peak is at
     most one SE (SD / √n) of the paired deficits over the validation mice.
  3. M is scored at that choice (5-seed mean of its held-out curve). The mean over held-out controls is the **nested
     leave-one-mouse-out AUC**.
- **Final configuration.** The same rule, on the held-out curves of all controls.
- Reconstruction R² and the losses take no part in the choice.

## 7. Final model  [`scripts/finalize.py`]

- **20 fits.** The final configuration is trained on all controls with seeds 2025-2044, to the chosen step.
- **EF of record.** The medoid: the fit whose unit-length EF loadings have the highest mean correlation with the other
  19. Its elements, figures and scores are reported. The per-element shares of the 20 fits and of the
  leave-one-out models are reported (`models/*.json`), not used to remove elements.
- **Calibration** (nested Platt scaling). Pass 2 reruns the chosen configurations keeping the logits; it reproduces
  pass 1 exactly. P = sigmoid(a × logit + b), fitted with every mouse × class cell weighted equally. For the nested
  estimate, each outer fold uses its validation mice's logits; the final model uses the held-out logits of all
  controls.

## 8. Elements  [`electome/elements.py`]

- **Absolute strength**: the EF's loading, with the loading vector scaled to unit length.
- **Elements (70 % Threshold)**: the features with the largest squared loadings that together make up at most 70 %
  of the total.
- **Relative specificity**: an element's loading in the EF divided by its summed loading over the 10 networks (each
  network scaled to unit length).
- **Gold elements**: elements with relative specificity > 0.3.

## 9. Evaluation

- **Within-mouse AUC.** For each mouse, the AUC of the EF score for its two classes; the mean over mice is tested
  against 0.5 with a one-sided Wilcoxon signed-rank test.
- **ELS mice**: per-mouse AUC of the medoid EF, with a circular-shift test: the labels are shifted against the scores
  in time order, which keeps bouts intact, and every shift is used. There is no circular-shift test for the stage EF,
  whose classes are separate recordings.
- **On-nest by period** [`scripts/onnest_periods.py`]: controls at P8 (never trained on), and ELS mice with P1, P3 and
  P8 pooled.
- **Stage EF across timepoints** [`scripts/stage_trajectory.py`], descriptive.
  - Every recording of every mouse is scored over its first 10 min (Pre, E17, P20), 4 h (P1), 3 h (P3), 20 min (P4
    home cage), 2 h (P8) or 1 h (P14).
  - Shown: the mean score per recording, and its percent change from the mouse's pre-conception mean.
  - Control scores at Pre, P1, P3 and P4 home cage are in-sample.

## 10. Results

| EF | Band | Configuration (step, seed) | Controls: nested LOO AUC | ELS mice: AUC | Elements (gold) |
| --- | --- | --- | --- | --- | --- |
| On-nest | guided bands | mlp64, wd 1e-2 (5700, 2025) | 0.82 ± 0.02 (n = 10) | 0.74 ± 0.08 (n = 6) | 14 (6) |
| On-nest | 1 Hz | mlp128, wd 1e-2 (5400, 2029) | 0.83 ± 0.02 (10) | 0.76 ± 0.07 (6) | 499 (0) |
| Maternal stage | guided bands | mlp64, wd 1e-3 (2500, 2029) | 0.91 ± 0.03 (10) | 0.85 ± 0.08 (6) | 20 (4) |
| Maternal stage | 1 Hz | mlp32, wd 1e-1 (10350, 2025) | 0.90 ± 0.03 (10) | 0.86 ± 0.10 (6) | 332 (147) |
| Licking | guided bands | linear, wd 1e-2 (8550, 2042) | 0.85 ± 0.04 (10) | 0.82 ± 0.05 (6) | 10 (7) |
| Licking | 1 Hz | mlp32, wd 1e-1 (1000, 2041) | 0.86 ± 0.03 (10) | 0.79 ± 0.06 (6) | 331 (65) |
| Licking vs self-grooming | guided bands | mlp32, wd 1e-2 (2100, 2039) | 0.80 ± 0.02 (8) | 0.79 ± 0.06 (4) | 19 (10) |
| Licking vs self-grooming | 1 Hz | linear, wd 1e-3 (550, 2026) | 0.78 ± 0.03 (8) | 0.75 ± 0.08 (4) | 313 (69) |

On-nest ELS AUC: P1 + P3. On-nest by period:

| On-nest EF | Controls, P8 | ELS mice, P1 + P3 + P8 |
| --- | --- | --- |
| Guided bands | 0.81 ± 0.05 (n = 10) | 0.79 ± 0.06 (n = 6) |
| 1 Hz | 0.85 ± 0.04 (10) | 0.81 ± 0.05 (6) |

Per-mouse AUCs, circular-shift p values and the element lists are in `models/{ef}_{band}.json`.

## 11. Software

Python with NumPy, SciPy, scikit-learn and PyTorch (CPU, one thread per fit). The fits behind the models were run with
the code in this repository; a fit is deterministic given its seed on the same software versions.
