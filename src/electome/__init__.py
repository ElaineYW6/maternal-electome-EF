"""electome: Electome Factors (EFs) of maternal behaviour from multi-region LFP recordings in mice.

    from electome import features, data, scoring, viz
    z = features.extract('rec_LFP.mat', 'rec_CHANS.mat', scoring={'on_nest': 'rec_onnest.xlsx'})
    X = data.model_input(z, '3band')                 # log10 power + MSC, min-max within the recording
    ef = scoring.load_ef('onnest', '3band')          # one of the eight trained EFs in models/
    s = ef.scores(X)                                 # EF score of every 3-s window

Modules: constants (fixed settings), io (raw files), features (multitaper power and coherence), data (model input,
datasets), model (supervised NMF and its training), selection (nested leave-one-mouse-out rule, Platt scaling),
elements (70 % Threshold, relative specificity, medoid), scoring (trained EFs, AUC), viz (figures).
The pipeline that trained the EFs is in scripts/ (see README.md and METHODS.md).
"""
__version__ = '2.0.0'
