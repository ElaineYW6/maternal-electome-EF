# Maternal Electome Factors

Code and trained models for **Electome Factors (EFs) of maternal behaviour** in mice. An EF is a supervised network of
LFP power and coherence across 8 regions (BLA, CeA, IL, MeA, NAc, PrL, VHipp, VTA) whose activity separates two
behavioural or physiological states.

There are four EFs, each in two frequency resolutions (guided bands 2-7, 8-12, 14-23 Hz; 1-Hz bins 2-56 Hz), so eight
trained models in [`models/`](models/):

| EF | Positive vs negative class | Controls: nested leave-one-mouse-out AUC, guided bands / 1 Hz | ELS mice: AUC, guided bands / 1 Hz |
| --- | --- | --- | --- |
| On-nest | on nest vs off nest (P1, P3) | 0.82 ± 0.02 / 0.83 ± 0.02 (n = 10) | 0.74 ± 0.08 / 0.76 ± 0.07 (n = 6) |
| Maternal stage | P1, P3, P4 home cage vs pre-conception home cage | 0.91 ± 0.03 / 0.90 ± 0.03 (10) | 0.85 ± 0.08 / 0.86 ± 0.10 (6) |
| Licking | licking vs other on-nest windows (P3) | 0.85 ± 0.04 / 0.86 ± 0.03 (10) | 0.82 ± 0.05 / 0.79 ± 0.06 (6) |
| Licking vs self-grooming | licking vs self-grooming on the nest (P3) | 0.80 ± 0.02 / 0.78 ± 0.03 (8) | 0.79 ± 0.06 / 0.75 ± 0.08 (4) |

Mean ± SEM over mice; AUC within each mouse, 0.5 = chance. The EFs are trained on control mice only, and early-life-stress
(ELS) mice are scored once, as an independent test. [`METHODS.md`](METHODS.md) describes every step, and
[`models/README.md`](models/README.md) describes each model, with figures of its elements.

## Contents

| Path | What |
| --- | --- |
| `src/electome/` | the package: features, model input, model and training, selection, elements, scoring, figures |
| `models/` | the eight trained EFs (`{ef}_{band}.pt`), their records (`.json`: choice, AUCs, elements) and figures |
| `examples/tutorial.ipynb` | raw recordings → EF scores, on two example recordings in `examples/demo_data/` |
| `scripts/` | the pipeline that trained the models, step by step (features → datasets → fits → selection → final EF) |
| `data/recordings.json` | the recordings of the 16 mice (file paths relative to the data folder) |
| `METHODS.md` | methods and results |

## Install

```bash
git clone https://github.com/ElaineYilinW/maternal-electome-EF.git
```

```bash
cd maternal-electome-EF
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -e .
```

```bash
python -m ipykernel install --user --name electome --display-name "Python (electome)"
```

On Windows, activate with `.venv\Scripts\Activate.ps1` (PowerShell) and use `python` instead of `python3`.
Python 3.8-3.14; PyTorch ≥ 2.3 (CPU is enough).

## Tutorial

[`examples/tutorial.ipynb`](examples/tutorial.ipynb) extracts the features of two example recordings (7-min P8
excerpts of one control and one ELS mouse, with on-nest bouts scored), scores every 3-s window with the eight EFs,
computes the on-nest AUC and draws the figures. Open it in Jupyter (`jupyter notebook examples/tutorial.ipynb`, then
Run All), or run it from the terminal:

```bash
jupyter nbconvert --to notebook --execute examples/tutorial.ipynb --output tutorial_run.ipynb
```

It writes `examples/results/`; a copy of one run is in [`examples/example_output/`](examples/example_output/).

## Scoring your own recordings

```python
from electome import data, features
from electome.scoring import load_ef

z = features.extract('rec_LFP.mat', 'rec_CHANS.mat', scoring={'on_nest': 'rec_onnest.xlsx'})  # scoring optional
X = data.model_input(z, '3band')            # or '1hz'
ef = load_ef('onnest', '3band')             # onnest, stage, licking, lickgroom
score = ef.scores(X)                        # EF score per 3-s window (window start: z['t_start_s'])
p = ef.probability(X)                       # calibrated probability of the positive class
```

Requirements:

- **Recordings**: 1000 Hz, with one `_LFP.mat` variable per wire (e.g. `PrL_01`) and a `_CHANS.mat` file (`CHANNAMES`,
  `CHANACTIVE`) per recording. All 8 regions must have at least one active wire.
- **Behaviour files**: bouts as start / stop seconds in the first two columns of an `.xlsx`, `.xls` or `.csv` file.
- **Scaling**: the model input is scaled within each recording over all of its windows, as in training, so score
  whole recordings and choose time ranges afterwards.

## Reproducing the training

The models were trained with the pipeline in `scripts/` (raw recordings are not in this repository;
`data/recordings.json` lists them). Each command writes under one work folder, `WORK`:

```bash
python scripts/extract_features.py --data DATA_FOLDER --work WORK      # 1. features of every recording
python scripts/build_datasets.py --work WORK                           # 2. datasets of the four EFs
python scripts/make_tasks.py nmf onnest 3band --work WORK              # 3. task lists: NMF starts (not lick-groom),
python scripts/make_tasks.py grid onnest 3band --work WORK             #    then the nested leave-one-mouse-out grid
python scripts/select_model.py --work WORK --ef onnest --band 3band    # 4. configuration and training length
python scripts/make_tasks.py pass2 onnest 3band --work WORK            # 5. chosen configurations + 20 final fits
python scripts/finalize.py --work WORK --ef onnest --band 3band        # 6. medoid EF, calibration, ELS scoring
```

- **Running the task lists.** Steps 3 and 5 write task lists to `WORK/tasks/`, one shell command per line. Run every
  line, in any order, on any scheduler (a cluster array job, GNU parallel, or `xargs -P`). A task whose result exists
  returns at once, so an interrupted list can simply be run again.
- **Compute.** Each fit runs on one CPU core. With 10 controls, the selection grid of one EF and band is 18
  configurations × 100 leave-one-mouse-out folds (10 outer + 90 inner) × 5 seeds = 9,000 fits, so it is meant for a
  compute cluster.
- **After training.** `scripts/onnest_periods.py` (on-nest AUC at P8 and pooled over periods),
  `scripts/stage_trajectory.py` (stage EF across all timepoints) and `scripts/figures.py` (figures of the EFs) use
  the trained models.

## Troubleshooting

- **`Could not find a version that satisfies the requirement torch>=2.3`** (Intel Mac): install PyTorch from
  conda-forge first (`conda install -c conda-forge "pytorch>=2.3"`), then `pip install -e . --no-deps`.
- **Jupyter cannot find `electome`**: run the `ipykernel install` line above, then choose the kernel
  `Python (electome)`.

## Citation

If you use this code, please cite this repository and the method it builds on:

- Talbot, A., Carson, D., et al. (2023). *Supervised autoencoders learn robust joint factor models of neural activity.*
  PMID: 37662555.
- dCSFA-NMF, Carlson Lab, Duke University: https://github.com/carlson-lab/dCSFA-NMF

## License

MIT (see `LICENSE`).
