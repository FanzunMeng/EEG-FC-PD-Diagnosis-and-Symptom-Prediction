import os
import re
import numpy as np
import mne
import matplotlib.pyplot as plt

# ========== Configuration ==========
DATA_PATH = r'F:\HC'
FREQ_LOW = 0.5
FREQ_HIGH = 50
NOTCH_FREQ = 50
ICA_N_COMP = 20
RANDOM_SEED = 42

# ========== Process each subject ==========
for name in os.listdir(DATA_PATH):
    # Construct file path
    eeg_dir = os.path.join(DATA_PATH, name, 'NKT', 'EEG2100')
    eeg_files = [f for f in os.listdir(eeg_dir) if f.endswith('.EEG')]
    if not eeg_files:
        continue
    raw = mne.io.read_raw_nihon(os.path.join(eeg_dir, eeg_files[0]))

    # Keep only EEG channels
    raw.pick_types(meg=False, eeg=True, eog=False, stim=False)

    # Set electrode montage
    raw.set_montage('standard_1020', on_missing='warn')

    # Load data and re-reference to A1/A2
    raw.load_data()
    raw.set_eeg_reference(ref_channels=['A1', 'A2'])

    # Band-pass filter (0.5-50 Hz) + notch filter (50 Hz)
    raw.filter(l_freq=FREQ_LOW, h_freq=FREQ_HIGH, method='fir',
               fir_window='hamming', phase='zero-double')
    raw.notch_filter(freqs=NOTCH_FREQ, method='fir', phase='zero-double')

    # ICA for artifact removal
    ica = mne.preprocessing.ICA(n_components=ICA_N_COMP,
                                method='fastica',
                                random_state=RANDOM_SEED)
    ica.fit(raw)

    # Automatic component rejection (EOG + muscle)
    eog_idx, _ = ica.find_bads_eog(raw, ch_name=['Fp1', 'Fp2'], threshold=3.0)

    # Identify muscle components by high 30-50 Hz power ratio
    ica_sources = ica.get_sources(raw).get_data()
    freqs = np.fft.rfftfreq(int(raw.info['sfreq']), 1.0 / raw.info['sfreq'])
    target_idx = np.where((freqs >= 30) & (freqs <= 50))[0]
    muscle_ratios = []
    for comp in range(ICA_N_COMP):
        fft_vals = np.abs(np.fft.rfft(ica_sources[comp])) ** 2
        total_power = np.sum(fft_vals)
        gamma_power = np.sum(fft_vals[target_idx])
        muscle_ratios.append(gamma_power / total_power if total_power > 0 else 0)
    threshold = np.mean(muscle_ratios) + 2 * np.std(muscle_ratios)
    muscle_idx = [i for i, r in enumerate(muscle_ratios) if r > threshold]

    # Exclude bad components
    ica.exclude = list(set(eog_idx + muscle_idx))
    raw_clean = ica.apply(raw.copy())

    # Save preprocessed data
    output_path = os.path.join(DATA_PATH, f'{name}_preprocessed_rawref.fif')
    raw_clean.save(output_path, overwrite=True)