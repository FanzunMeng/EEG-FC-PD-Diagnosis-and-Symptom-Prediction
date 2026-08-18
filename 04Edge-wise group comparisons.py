import os
import numpy as np
import pandas as pd
from scipy import stats

# ==================== Configuration ====================
root = r'EEG'
groups = ['HC', 'PD']
states = ['ec', 'eo', 'happy', 'sad']
freq_band_names = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'all']
suffix = '_features.npz'

# Electrode names (standard 10-20 system)
ch_names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz', 'A1', 'A2']
n_channels = len(ch_names)
tril_idx = np.tril_indices(n_channels, k=-1)
edge_pairs = [(ch_names[i], ch_names[j]) for i, j in zip(tril_idx[0], tril_idx[1])]


def load_data(state, band_idx):
    """Load connectivity features and labels for a given state and band."""
    X_list, y_list = [], []
    for group in groups:
        state_dir = os.path.join(root, group, state)
        if not os.path.exists(state_dir):
            continue
        for fname in os.listdir(state_dir):
            if not fname.endswith(suffix):
                continue
            fpath = os.path.join(state_dir, fname)
            data = np.load(fpath, allow_pickle=True)
            feat = data['features'][band_idx, :]
            X_list.append(feat)
            y_list.append(0 if group == 'HC' else 1)
    if not X_list:
        return None, None
    return np.vstack(X_list), np.array(y_list)


# ==================== Main loop ====================
summary = []

for band_idx, band_name in enumerate(freq_band_names):
    for state in states:
        X, y = load_data(state, band_idx)
        if X is None:
            continue

        hc_mask = (y == 0)
        pd_mask = (y == 1)
        hc_vals = X[hc_mask]
        pd_vals = X[pd_mask]

        edges_p05, edges_p01 = [], []
        for edge_idx in range(X.shape[1]):
            t, p = stats.ttest_ind(hc_vals[:, edge_idx], pd_vals[:, edge_idx], equal_var=False)
            if p < 0.05:
                mean_diff = np.mean(pd_vals[:, edge_idx]) - np.mean(hc_vals[:, edge_idx])
                direction = "PD>HC" if mean_diff > 0 else "PD<HC"
                edges_p05.append((edge_idx, t, p, mean_diff, direction))
                if p < 0.01:
                    edges_p01.append((edge_idx, t, p, mean_diff, direction))

        # Print results for the current combination
        print(f"\n{'='*70}")
        print(f"Band: {band_name} | State: {state}")
        print(f"HC n={len(hc_vals)}, PD n={len(pd_vals)}")
        print(f"p<0.05: {len(edges_p05)} edges, p<0.01: {len(edges_p01)} edges")

        if edges_p05:
            print("-" * 50)
            for e in sorted(edges_p05, key=lambda x: x[2]):
                idx, t, p, diff, direction = e
                ch1, ch2 = edge_pairs[idx]
                print(f"  {ch1}-{ch2}: t={t:.3f}, p={p:.4f}, diff={diff:.4f}, {direction}")
        else:
            print("  No significant edges (p<0.05)")

        summary.append({
            'band': band_name,
            'state': state,
            'n_p05': len(edges_p05),
            'n_p01': len(edges_p01)
        })

# ==================== Summary ====================
print("\n" + "=" * 70)
print("Summary: Number of nominally significant edges per band and state")
print("=" * 70)
df_summary = pd.DataFrame(summary)
pivot = df_summary.pivot(index='band', columns='state', values='n_p05')
print("\nUncorrected p<0.05 edge count:")
print(pivot)