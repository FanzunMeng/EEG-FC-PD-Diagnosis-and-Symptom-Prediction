import os
import numpy as np
import pandas as pd
import mne
from mne_connectivity import spectral_connectivity_epochs
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")

# ==================== Configuration ====================
root = r'EEG'
groups = ['HC', 'PD']
states = ['ec', 'eo', 'happy', 'sad']

STANDARD_EEG_CHANNELS = [
    'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
    'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
    'Fz', 'Cz', 'Pz', 'A1', 'A2'
]

# Frequency bands: 5 sub-bands + 1 full band (1-50 Hz)
freq_bands = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 50),
    'all': (1, 50)
}

# Metadata storage
metadata = []

for group in groups:
    base_dir = os.path.join(root, group)
    for state in states:
        state_dir = os.path.join(base_dir, state)
        if not os.path.exists(state_dir):
            continue
        files = [f for f in os.listdir(state_dir) if f.endswith('-epo.fif')]
        for fname in tqdm(files, desc=f"{group} {state}"):
            participant = fname.replace('-epo.fif', '')
            fpath = os.path.join(state_dir, fname)

            epochs = mne.read_epochs(fpath, verbose=False, preload=True)
            if len(epochs) == 0:
                continue

            # Keep only standard EEG channels
            available_eeg = [ch for ch in STANDARD_EEG_CHANNELS if ch in epochs.ch_names]
            if len(available_eeg) < 19:
                print(f"Warning: {participant} has insufficient standard EEG channels ({len(available_eeg)}), skipping")
                continue
            epochs.pick(available_eeg)

            n_channels = len(epochs.ch_names)
            n_epochs = len(epochs)

            # Storage for connectivity matrices across bands
            # Final shape: (6, 210)
            all_bands_features = []

            # Compute each frequency band sequentially
            band_names = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'all']
            for band_name in band_names:
                fmin, fmax = freq_bands[band_name]
                # Compute debiased weighted phase lag index (dwPLI)
                con = spectral_connectivity_epochs(
                    epochs,
                    method='wpli2_debiased',
                    fmin=[fmin],
                    fmax=[fmax],
                    tmin=None, tmax=None,
                    sfreq=epochs.info['sfreq'],
                    faverage=True,
                    verbose=False
                )

                con_data = con.get_data()
                n_epochs = con_data.shape[0]
                n_channels = int(np.sqrt(con_data.shape[0]))

                # Extract lower triangular indices (excluding diagonal)
                tril_idx = np.tril_indices(n_channels, k=-1)

                # Reshape each epoch and extract lower triangular values
                mat = con_data.reshape(n_channels, n_channels)
                tril_vals = mat[tril_idx]
                tril_vals = np.array(tril_vals)
                tril_vals = np.nan_to_num(tril_vals, nan=0.0, posinf=0.0, neginf=0.0)
                all_bands_features.append(tril_vals)

            all_bands_features = np.array(all_bands_features)

            # Save to file
            save_path = os.path.join(state_dir, f'{participant}_features.npz')
            np.savez(save_path, features=all_bands_features)
