# Trained Electome Factors

Eight models: four EFs × two frequency resolutions (`3band` = guided bands 2-7, 8-12, 14-23 Hz; `1hz` = 1-Hz bins
2-56 Hz). Each was trained on the control mice with the protocol in [`METHODS.md`](../METHODS.md); each file is the
medoid of 20 fits at the chosen configuration and step.

| File | EF | Encoder, weight decay | Step | Seed | Controls: nested LOO AUC | ELS mice: AUC | Elements (gold) | Mean r of the 20 fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `onnest_3band` | On-nest | mlp64, 1e-2 | 5700 | 2025 | 0.82 ± 0.02 (n = 10) | 0.74 ± 0.08 (n = 6) | 14 (6) | 0.99 |
| `onnest_1hz` | On-nest | mlp128, 1e-2 | 5400 | 2029 | 0.83 ± 0.02 (10) | 0.76 ± 0.07 (6) | 499 (0) | 0.97 |
| `stage_3band` | Maternal stage | mlp64, 1e-3 | 2500 | 2029 | 0.91 ± 0.03 (10) | 0.85 ± 0.08 (6) | 20 (4) | 0.91 |
| `stage_1hz` | Maternal stage | mlp32, 1e-1 | 10350 | 2025 | 0.90 ± 0.03 (10) | 0.86 ± 0.10 (6) | 332 (147) | 0.98 |
| `licking_3band` | Licking | linear, 1e-2 | 8550 | 2042 | 0.85 ± 0.04 (10) | 0.82 ± 0.05 (6) | 10 (7) | 0.91 |
| `licking_1hz` | Licking | mlp32, 1e-1 | 1000 | 2041 | 0.86 ± 0.03 (10) | 0.79 ± 0.06 (6) | 331 (65) | 1.00 |
| `lickgroom_3band` | Licking vs self-grooming | mlp32, 1e-2 | 2100 | 2039 | 0.80 ± 0.02 (8) | 0.79 ± 0.06 (4) | 19 (10) | 0.63 |
| `lickgroom_1hz` | Licking vs self-grooming | linear, 1e-3 | 550 | 2026 | 0.78 ± 0.03 (8) | 0.75 ± 0.08 (4) | 313 (69) | 0.94 |

Mean ± SEM over mice. The last column is the mean correlation of the EF loadings between the 20 fits (seeds 2025-2044).

Classes:

- **On-nest**: on nest vs off nest, P1 and P3.
- **Maternal stage**: P1, P3 and P4 home cage vs pre-conception home cage.
- **Licking**: licking vs the other on-nest windows, P3.
- **Licking vs self-grooming**: licking vs self-grooming on the nest, P3.

## Files

**`{ef}_{band}.pt`**: a plain dictionary (no pickled classes; `torch.load(..., weights_only=True)`):

| Key | |
| --- | --- |
| `format` | `'electome-ef-1'` |
| `ef`, `band`, `encoder`, `weight_decay`, `mu`, `k`, `step`, `seed` | the model's settings |
| `platt` | `{'a', 'b'}`: calibrated probability = sigmoid(a × logit + b) |
| `train_mice`, `n_train_mice` | the control mice it was trained on |
| `feature_names` | the input columns, in order |
| `state` | the weights |

Load it with the package:

```python
from electome.scoring import load_ef
ef = load_ef('onnest', '3band')
ef.scores(X)          # EF score (s0) per window
ef.probability(X)     # calibrated probability of the positive class
ef.elements()         # (36 × frequency) True for the elements (70 % Threshold)
```

**`{ef}_{band}.json`**: the record of the model:

- the choice: configuration, step, peak step, seed, Platt parameters;
- `nested_loo_auc`: per held-out control;
- `els_auc`: per ELS mouse, with its circular-shift p;
- `p8_auc` (on-nest only): controls and ELS mice at P8;
- `elements`, with for each element:
  - its share of the squared loadings;
  - its relative specificity, and whether it is gold;
  - the share of the 20 fits and of the leave-one-mouse-out models that have it as an element.

**`figures/{ef}_{band}.png`**: the EF's elements (70 % Threshold). Line width = absolute strength; gold = relative
specificity > 0.3. **`figures/{ef}_{band}_scree.png`**: the squared loadings in order, with the 70 % Threshold.
Remake them with `python scripts/figures.py`.

| | Guided bands | 1 Hz |
| --- | --- | --- |
| On-nest | ![](figures/onnest_3band.png) | ![](figures/onnest_1hz.png) |
| Maternal stage | ![](figures/stage_3band.png) | ![](figures/stage_1hz.png) |
| Licking | ![](figures/licking_3band.png) | ![](figures/licking_1hz.png) |
| Licking vs self-grooming | ![](figures/lickgroom_3band.png) | ![](figures/lickgroom_1hz.png) |
