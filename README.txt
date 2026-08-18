===============================================================================
EEG-PD-Connectivity
Analysis pipeline for EEG functional connectivity in Parkinson's disease
===============================================================================

0. PACKAGE STRUCTURE
===============================================================================

All scripts use RELATIVE paths (root = 'EEG'), so the whole package is
portable: just keep the folder layout below and run scripts from the
folder where they are located.

./
│
├── 01EEG_code.py                          # Preprocessing (requires raw EEG)
├── 02EEG_epoch.py                         # Epoching (requires markers.xlsx)
├── 03EEG_dwPLI.py                         # dwPLI connectivity features (.npz)
├── 04Edge-wise group comparisons.py       # Edge-wise t-tests HC vs PD
├── 05Diagnosis single-state.py            # Single-state classification
├── 05Diagnosis four states.py             # Combined four-state classification
├── 06Prediction of Non-Motor Symptom Severity.py   # Regression on clinical scales
├── requirements.txt
├── README.txt
├── Scale Summary.xlsx                     # Clinical scores (anonymized codes)
│
└── EEG/                                   # Data root (relative path)
    ├── HC/                                # Healthy controls (H001-H014)
    │   ├── ec/       H001-epo.fif  H001_features.npz ...
    │   ├── eo/       ...
    │   ├── happy/    ...
    │   └── sad/      ...
    └── PD/                                # Parkinson's disease (P001-P014)
        ├── ec/       P001-epo.fif  P001_features.npz ...
        ├── eo/       ...
        ├── happy/    ...
        └── sad/      ...

IMPORTANT:
- Run every script FROM this folder. Do not move the EEG/ folder away.
- Participant names are ANONYMIZED: PD = P001-P014, HC = H001-H014.
- Each participant has 2 files per condition:
    *-epo.fif     Epoched EEG (input of step 03)
    *_features.npz dwPLI features, array shape (6, 210) = 6 bands x 210 edges
- Scale Summary.xlsx uses the same codes (one row per participant;
  columns: GROUP, NAME, ..., PSQI, HAMD, HAMA).


1. EXECUTION ORDER
===============================================================================

Steps 1-2 operate on RAW recordings and are NOT part of the shared data:

  python 01EEG_code.py     # Preprocessing: raw .EEG -> *_preprocessed_rawref.fif
  python 02EEG_epoch.py    # Epoching: .fif -> {ec,eo,happy,sad}/*-epo.fif
                           #   edit `data_type = 'HC'` / `'PD'` and run TWICE;
                           #   markers.xlsx must use the same codes as filenames

Steps 3-6 only need the shared EEG/ folder and can be run directly:

  python 03EEG_dwPLI.py                        # -epo.fif -> *_features.npz
  python "04Edge-wise group comparisons.py"    # edge-wise t-tests
  python "05Diagnosis single-state.py"         # single-state classification
  python "05Diagnosis four states.py"          # combined four-state classification
  python "06Prediction of Non-Motor Symptom Severity.py"
                                               # regression; edit target_group
                                               # = 'HC' or 'PD' before running

NOTE: Scripts 01-03 must be run sequentially. Scripts 04-06 can be run
independently after 03 is completed.


2. INSTALLATION
===============================================================================

  pip install -r requirements.txt


3. INPUT FILES
===============================================================================

EEG/{HC,PD}/{ec,eo,happy,sad}/*-epo.fif   Epoched EEG (included in package)
Scale Summary.xlsx   - Clinical scores (PSQI, HAMD, HAMA), codes match filenames
markers.xlsx         - Time markers; only needed to re-run step 02 (not included)


4. OUTPUT FILES
===============================================================================

*_features.npz                        # dwPLI features (6 bands x 210 edges)
diagnostic_accuracy_heatmap.png       # Accuracy heatmap (band x state)
diagnostic_accuracy_summary.csv       # Accuracy summary (single-state)
diagnostic_balanced_accuracy_summary.csv
diagnostic_combined_states_with_permutation.csv
permutation_result_singlestate.txt    # Permutation test (single-state)
permutation_result.txt                # Permutation test (four states)
regression_*_top3_with_CI.csv         # Regression results with 95% CI


5. KEY PARAMETERS
===============================================================================

Connectivity metric     : dwPLI (debiased weighted phase lag index)
Classifier              : Logistic Regression (L1, C=1.0)
Regressor               : Ridge (alpha=10)
Cross-validation        : LOSO-CV (leave-one-subject-out)
Permutations            : 1000
Bootstrap               : 1000
Random seed             : 42
Frequency bands         : delta 1-4, theta 4-8, alpha 8-13,
                          beta 13-30, gamma 30-50, all 1-50 Hz
Channels                : 21 standard 10-20 (Fp1,Fp2,F3,F4,C3,C4,P3,P4,
                          O1,O2,F7,F8,T3,T4,T5,T6,Fz,Cz,Pz,A1,A2)


6. REPRODUCIBILITY
===============================================================================

- All random processes fixed with seed=42
- LOSO-CV ensures participant-level separation (no data leakage)
- Drop logs saved for artifact rejection quality control


7. CONTACT
===============================================================================

Fanzun Meng: mengfanzun20@163.com

===============================================================================
