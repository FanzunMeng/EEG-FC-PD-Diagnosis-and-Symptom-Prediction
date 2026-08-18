import os
import re
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ==================== Configuration ====================
root = r'EEG'
excel_path = r'Scale Summary.xlsx'

target_group = 'HC'   # 'HC' or 'PD'
suffix = '_features.npz'

state_names = ['ec', 'eo', 'happy', 'sad']
band_names = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'all']
scale_names = ['PSQI', 'HAMD', 'HAMA']

# ==================== Load clinical scores ====================
df_scores = pd.read_excel(excel_path, header=None, dtype=str)
df_scores = df_scores.fillna('NONE')

def extract_code(s):
    """Extract participant code (e.g. P006 / H001) from a string."""
    m = re.search(r'[PH]\d+', str(s))
    return m.group(0) if m else ''

score_dict = {}
for _, row in df_scores.iterrows():
    name_raw = str(row[3]) if row[3] != 'NONE' else ''
    if not name_raw or name_raw == 'nan':
        continue
    code = extract_code(name_raw)
    if not code:
        continue
    try:
        psqi = float(row[15]) if row[15] != 'NONE' else np.nan
        hamd = float(row[16]) if row[16] != 'NONE' else np.nan
        hama = float(row[17]) if row[17] != 'NONE' else np.nan
    except:
        psqi, hamd, hama = np.nan, np.nan, np.nan
    if not (np.isnan(psqi) and np.isnan(hamd) and np.isnan(hama)):
        score_dict[code] = {'PSQI': psqi, 'HAMD': hamd, 'HAMA': hama}

def extract_code_from_filename(fname):
    """Extract participant code (e.g. P001 / H001) from npz filename."""
    name = fname.replace(suffix, '').replace('-epo.fif', '')
    m = re.search(r'[PH]\d+', name)
    return m.group(0) if m else ''

# ==================== Bootstrap + Permutation test ====================
timing = {'fit': 0.0, 'predict': 0.0, 'n_fits': 0, 'n_preds': 0}

def bootstrap_r2_ci(y_true, y_pred, n_boot=1000):
    """Bootstrap resampling to compute 95% CI for R²"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    boot_r2s = []
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) > 1:
            boot_r2s.append(r2_score(y_true[idx], y_pred[idx]))
    if len(boot_r2s) == 0:
        return np.nan, np.nan
    return np.percentile(boot_r2s, 2.5), np.percentile(boot_r2s, 97.5)

def evaluate_regression_with_permutation(X, y, n_perm=1000, n_boot=1000):
    n = len(y)
    group_ids = np.arange(n)
    logo = LeaveOneGroupOut()

    # ---------- True R² ----------
    y_true, y_pred = [], []
    for train_idx, test_idx in logo.split(X, y, groups=group_ids):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler_X = StandardScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)
        scaler_y = StandardScaler()
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        model = Ridge(alpha=10, random_state=42)
        t0 = time.perf_counter()
        model.fit(X_train_scaled, y_train_scaled)
        timing['fit'] += time.perf_counter() - t0
        timing['n_fits'] += 1
        t0 = time.perf_counter()
        y_pred_scaled = model.predict(X_test_scaled)
        timing['predict'] += time.perf_counter() - t0
        timing['n_preds'] += len(y_test)
        y_pred.append(scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()[0])
        y_true.append(y_test[0])
    true_r2 = r2_score(y_true, y_pred)

    # ---------- Bootstrap CI ----------
    ci_lower, ci_upper = bootstrap_r2_ci(y_true, y_pred, n_boot)

    # ---------- Permutation test ----------
    perm_r2s = []
    for _ in range(n_perm):
        y_shuffled = np.random.permutation(y)
        y_true_perm, y_pred_perm = [], []
        for train_idx, test_idx in logo.split(X, y_shuffled, groups=group_ids):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y_shuffled[train_idx], y_shuffled[test_idx]
            scaler_X = StandardScaler()
            X_train_scaled = scaler_X.fit_transform(X_train)
            X_test_scaled = scaler_X.transform(X_test)
            scaler_y = StandardScaler()
            y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
            model = Ridge(alpha=10, random_state=42)
            model.fit(X_train_scaled, y_train_scaled)
            y_pred_scaled = model.predict(X_test_scaled)
            y_pred_perm.append(scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()[0])
            y_true_perm.append(y_test[0])
        perm_r2s.append(r2_score(y_true_perm, y_pred_perm))

    p_value = np.mean(np.array(perm_r2s) >= true_r2)
    return true_r2, p_value, ci_lower, ci_upper

# ==================== Main loop: compute all R² ====================
print("=" * 60)
print(f"Computing R² for all combinations ({target_group} group)...")
print("=" * 60)

all_results = []

for state_name in state_names:
    state_dir = os.path.join(root, target_group, state_name)
    if not os.path.exists(state_dir):
        print(f"Directory not found: {state_dir}")
        continue

    file_dict = {}
    for fname in os.listdir(state_dir):
        if not fname.endswith(suffix):
            continue
        code = extract_code_from_filename(fname)
        if code in score_dict:
            file_dict[code] = os.path.join(state_dir, fname)

    if not file_dict:
        print(f"  {state_name}: no valid data, skipping")
        continue

    for band_idx, band_name in enumerate(band_names):
        X_list = []
        y_dict = {scale: [] for scale in scale_names}
        for code, fpath in file_dict.items():
            data = np.load(fpath, allow_pickle=True)
            feat = data['features'][band_idx, :]
            X_list.append(feat)
            for scale in scale_names:
                y_dict[scale].append(score_dict[code][scale])
        X = np.vstack(X_list)

        for scale in scale_names:
            y = np.array(y_dict[scale])
            r2 = evaluate_regression_with_permutation(X, y, n_perm=10, n_boot=10)[0]
            all_results.append({
                'state': state_name,
                'band': band_name,
                'scale': scale,
                'R2': r2
            })
            print(f"{state_name:4s} | {band_name:6s} | {scale:4s} | R² = {r2:.4f}")

# ==================== Select top 3 ====================
df_all = pd.DataFrame(all_results)
df_sorted = df_all.sort_values('R2', ascending=False)
top3 = df_sorted.head(3)

print("\n" + "=" * 60)
print("Top 3 R² combinations:")
print(top3[['state', 'band', 'scale', 'R2']].to_string(index=False))

# ==================== Full permutation + Bootstrap for top 3 ====================
print("\n" + "=" * 60)
print("Running permutation (1000x) + Bootstrap (1000x) on top 3...")
print("=" * 60)

perm_results = []

for _, row in top3.iterrows():
    state = row['state']
    band = row['band']
    scale = row['scale']
    band_idx = band_names.index(band)

    state_dir = os.path.join(root, target_group, state)
    if not os.path.exists(state_dir):
        continue

    X_list, y_list = [], []
    for fname in os.listdir(state_dir):
        if not fname.endswith(suffix):
            continue
        code = extract_code_from_filename(fname)
        if code not in score_dict:
            continue
        fpath = os.path.join(state_dir, fname)
        data = np.load(fpath, allow_pickle=True)
        feat = data['features'][band_idx, :]
        X_list.append(feat)
        y_list.append(score_dict[code][scale])

    if not X_list:
        continue

    X = np.vstack(X_list)
    y = np.array(y_list)
    true_r2, p_val, ci_lower, ci_upper = evaluate_regression_with_permutation(
        X, y, n_perm=1000, n_boot=1000
    )

    perm_results.append({
        'state': state,
        'band': band,
        'scale': scale,
        'R2': true_r2,
        'p_value': p_val,
        'CI_lower': ci_lower,
        'CI_upper': ci_upper
    })

    print(f"\n{state} + {band} + {scale}:")
    print(f"  R² = {true_r2:.4f}")
    print(f"  95% CI = [{ci_lower:.4f}, {ci_upper:.4f}]")
    print(f"  p = {p_val:.4f}")
    print("  Significant" if p_val < 0.05 else "  Not significant")

# ==================== Summary ====================
df_perm = pd.DataFrame(perm_results)
print("\n" + "=" * 60)
print("Permutation + Bootstrap summary:")
print(df_perm.to_string(index=False))

save_path = os.path.join(root, f'regression_{target_group}_top3_with_CI.csv')
df_perm.to_csv(save_path, index=False)
print(f"\nSaved to: {save_path}")

# ==================== Computational cost (training / inference time) ====================
avg_fit = timing['fit'] / timing['n_fits']
avg_pred = timing['predict'] / timing['n_preds']

print("\n" + "=" * 60)
print("Computational cost (Ridge regression, LOSO-CV):")
print(f"  Feature dimension: 210 (single state, single band)")
print(f"  Avg training time per fold (n=13): {avg_fit * 1000:.3f} ms")
print(f"  Total training time per LOSO-CV (14 folds): {avg_fit * 14:.4f} s")
print(f"  Avg inference time per subject:    {avg_pred * 1000:.4f} ms")

with open(os.path.join(root, f'computation_time_regression_{target_group}.txt'), 'w') as f:
    f.write("Computational cost (Ridge regression, LOSO-CV):\n")
    f.write("Feature dimension: 210 (single state, single band)\n")
    f.write(f"Avg training time per fold: {avg_fit * 1000:.3f} ms\n")
    f.write(f"Total training time per LOSO-CV (14 folds): {avg_fit * 14:.4f} s\n")
    f.write(f"Avg inference time per subject: {avg_pred * 1000:.4f} ms\n")
print(f"Saved to {os.path.join(root, f'computation_time_regression_{target_group}.txt')}")