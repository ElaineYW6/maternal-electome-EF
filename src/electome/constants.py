"""Fixed settings of the analysis: regions, frequencies, mice, recordings, the four EFs and the training protocol.

Everything here was fixed before the models were trained (see METHODS.md); the scripts read it from here so that
one value is never written twice.
"""
import itertools

# ---------------------------------------------------------------- recordings and features
FS_RAW = 1000                       # Hz, every recording
WIN_S = 3.0                         # s, non-overlapping windows from t = 0
NW, K_TAPERS = 3.0, 5               # multitaper: DPSS time-half-bandwidth 3 (W = NW / 3 s = 1 Hz), 5 tapers
REGIONS = ('BLA', 'CeA', 'IL', 'MeA', 'NAc', 'PrL', 'VHipp', 'VTA')
PAIRS = tuple(itertools.combinations(range(len(REGIONS)), 2))                 # 28 region pairs
PAIR_NAMES = tuple(f'{REGIONS[i]}-{REGIONS[j]}' for i, j in PAIRS)
ROWS = REGIONS + PAIR_NAMES                                                    # 8 power rows, then 28 coherence rows
BANDS = ('3band', '1hz')
# band: (analysis rate after anti-aliased downsampling, frequency bands, upper edge inclusive)
FREQS = {'3band': (100, ((2, 7), (8, 12), (14, 23)), True),                   # guided bands, inclusive at both ends
         '1hz': (200, tuple((i, i + 1) for i in range(2, 56)), False)}        # 1-Hz bins [i, i + 1), 2-56 Hz
BAND_LABEL = {'3band': 'guided bands', '1hz': '1 Hz'}
BEHAVIOURS = ('on_nest', 'nursing', 'licking', 'selfgroom')


def feature_names(band):
    """'<power|msc> <region or pair> <lo>-<hi>', in the column order of the model input"""
    edges = FREQS[band][1]
    return [f'{t} {r} {a}-{b}' for t, rows in (('power', REGIONS), ('msc', PAIR_NAMES)) for r in rows for a, b in edges]


def n_features(band):
    return len(ROWS) * len(FREQS[band][1])


# ---------------------------------------------------------------- mice
# Training controls (all eight regions confirmed by histology except ECL2ELS51 / ECL2ELS52, see METHODS.md) and
# early-life-stress (ELS) mice, which are never used for training or for any choice.
CONTROLS = ('C1ELS32', 'C2ELS18', 'C5ELS20', 'C5ELS40', 'C6ELS42', 'C7ELS11', 'C7ELS22', 'C7ELS45',
            'ECL2ELS51', 'ECL2ELS52')
ELS = ('E1ELS33', 'E2ELS3', 'E3ELS37', 'E4ELS39', 'E5ELS41', 'E6ELS44')
STAGES = ('Pre', 'E17', 'P1', 'P3', 'P4home', 'P8', 'P14', 'P20')
NOT_USED = {'E3ELS37_P1': '76 % of the samples are flat on every channel'}
MIN_WIN = 7                         # a mouse enters an EF only with >= 7 windows (20 s) of each class

# First part of each recording that is used (s), as in the manuscript
TRIM_S = {'Pre': 600, 'E17': 600, 'P1': 4 * 3600, 'P3': 3 * 3600, 'P4home': 1200, 'P8': 2 * 3600, 'P14': 3600,
          'P20': 600}

# ---------------------------------------------------------------- the four EFs
# periods: training windows of the controls (and ELS scoring); extra: scored as a held-out period, never trained on
EFS = {
    'onnest': dict(label='On-nest', periods=('P1', 'P3'), extra=('P8',), pos='on nest', neg='off nest',
                   minibatch=True),
    'stage': dict(label='Maternal stage', periods=('Pre', 'P1', 'P3', 'P4home'), extra=(),
                  pos='P1, P3, P4 home cage', neg='pre-conception home cage', minibatch=True),
    'licking': dict(label='Licking', periods=('P3',), extra=(), pos='licking', neg='other on-nest windows',
                    minibatch=True),
    'lickgroom': dict(label='Licking vs self-grooming', periods=('P3',), extra=(), pos='licking',
                      neg='self-grooming', minibatch=False),
}

# ---------------------------------------------------------------- training protocol
K_NETWORKS = 10                     # networks (NMF components); row 0 = the supervised network, the EF
MU = 1.0                            # weight of the prediction loss (both losses normalised, see model.py)
STEPS, EVERY = 12000, 50            # Adam steps; checkpoints every 50 steps
LR = 1e-3                           # joint training
PRETRAIN_LR = {'3band': 3e-3, '1hz': 1e-3}
BATCH = 2048                        # windows per step (mini-batch EFs), the same number per mouse x class cell
NMF_MAX_ITER = 20000
SEEDS = (2025, 2026, 2027, 2028, 2029)                # model selection (nested leave-one-mouse-out)
FINAL_SEEDS = tuple(range(2025, 2045))               # the 20 fits of the final configuration
ENCODERS = {'3band': ('linear', 'mlp32', 'mlp64'), '1hz': ('linear', 'mlp32', 'mlp128')}
WEIGHT_DECAYS = {'3band': ('1e-5', '1e-4', '1e-3', '1e-2', '1e-1', '1'),
                 '1hz': ('1e-4', '1e-3', '1e-2', '3e-2', '1e-1', '3e-1')}
CONFIGS = {b: [(e, w) for e in ENCODERS[b] for w in WEIGHT_DECAYS[b]] for b in BANDS}    # 18 per band
ENCODER_RANK = {'linear': 0, 'mlp32': 1, 'mlp64': 2, 'mlp128': 2}                     # ties: the simpler encoder
THRESHOLD = 0.7                     # elements: largest squared loadings adding up to 70 % of the total
GOLD_REL = 0.3                      # gold elements: relative specificity > 0.3
