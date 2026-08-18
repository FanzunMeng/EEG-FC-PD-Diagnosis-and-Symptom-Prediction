import os
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


# ==================== Permutation test ====================
def permutation_test(X, y, group_ids, clf, n_perm=1000):
    logo = LeaveOneGroupOut()
    # True accuracy
    y_true, y_pred = [], []
    for train_idx, test_idx in logo.split(X, y, groups=group_ids):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        clf.fit(X_train_scaled, y_train)
        y_pred.extend(clf.predict(X_test_scaled))
        y_true.extend(y_test)
    true_acc = accuracy_score(y_true, y_pred)

    # Permutation
    perm_accs = []
    for _ in range(n_perm):
        y_shuffled = np.random.permutation(y)
        y_true_perm, y_pred_perm = [], []
        for train_idx, test_idx in logo.split(X, y_shuffled, groups=group_ids):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y_shuffled[train_idx], y_shuffled[test_idx]
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            clf.fit(X_train_scaled, y_train)
            y_pred_perm.extend(clf.predict(X_test_scaled))
            y_true_perm.extend(y_test)
        perm_accs.append(accuracy_score(y_true_perm, y_pred_perm))

    p_value = np.mean(np.array(perm_accs) >= true_acc)
    return true_acc, p_value


# ==================== Bootstrap confidence interval ====================
def bootstrap_ci(X, y, group_ids, clf, n_boot=1000):
    """
    Bootstrap resampling on LOSO-CV predictions to compute 95% CI for accuracy
    """
    logo = LeaveOneGroupOut()
    y_true_all, y_pred_all = [], []
    for train_idx, test_idx in logo.split(X, y, groups=group_ids):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        clf.fit(X_train_scaled, y_train)
        y_pred_all.extend(clf.predict(X_test_scaled))
        y_true_all.extend(y_test)

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    n = len(y_true_all)

    boot_accs = []
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        if len(np.unique(y_true_all[idx])) > 1:
            boot_accs.append(accuracy_score(y_true_all[idx], y_pred_all[idx]))

    ci_lower = np.percentile(boot_accs, 2.5)
    ci_upper = np.percentile(boot_accs, 97.5)
    return ci_lower, ci_upper


# ==================== Configuration ====================
root = r'EEG'
groups = ['HC', 'PD']
states = ['ec', 'eo', 'happy', 'sad']
freq_bands = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'all']
suffix = '_features.npz'  # ensure this matches your file suffix

# ==================== Get all participants ====================
sample_dir = os.path.join(root, 'HC', 'eo')
participants = [f.replace(suffix, '') for f in os.listdir(sample_dir) if f.endswith(suffix)]
pd_dir = os.path.join(root, 'PD', 'eo')
pd_participants = [f.replace(suffix, '') for f in os.listdir(pd_dir) if f.endswith(suffix)]
all_participants = list(set(participants + pd_participants))
print(f"Total participants: {len(all_participants)}")

# ==================== Main loop ====================
results = []
best_result = {'accuracy': 0, 'band': None}
timing = {'fit': 0.0, 'predict': 0.0, 'n_fits': 0, 'n_preds': 0}

for band_idx, band_name in enumerate(freq_bands):
    X_list, y_list = [], []

    for p in all_participants:
        group = None
        for g in groups:
            fpath = os.path.join(root, g, 'eo', f'{p}{suffix}')
            if os.path.exists(fpath):
                group = g
                break
        if group is None:
            continue

        feat_concat = []
        for state in states:
            fpath = os.path.join(root, group, state, f'{p}{suffix}')
            data = np.load(fpath, allow_pickle=True)
            feat = data['features'][band_idx, :]
            feat_concat.append(feat)
        combined = np.concatenate(feat_concat)
        X_list.append(combined)
        y_list.append(0 if group == 'HC' else 1)

    X = np.vstack(X_list)
    y = np.array(y_list)
    n = len(y)
    group_ids = np.arange(n)

    # LOSO-CV
    logo = LeaveOneGroupOut()
    y_true, y_pred = [], []
    for train_idx, test_idx in logo.split(X, y, groups=group_ids):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        clf = LogisticRegression(penalty='l1', C=1.0, solver='liblinear',
                                 max_iter=1000, random_state=42)
        t0 = time.perf_counter()
        clf.fit(X_train_scaled, y_train)
        timing['fit'] += time.perf_counter() - t0
        timing['n_fits'] += 1
        t0 = time.perf_counter()
        y_pred.extend(clf.predict(X_test_scaled))
        timing['predict'] += time.perf_counter() - t0
        timing['n_preds'] += len(y_test)
        y_true.extend(y_test)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='binary')

    if acc > best_result['accuracy']:
        best_result.update({'accuracy': acc, 'band': band_name,
                            'X': X, 'y': y, 'group_ids': group_ids, 'clf': clf})

    results.append({'band': band_name, 'accuracy': acc,
                    'balanced_accuracy': bal_acc, 'f1': f1})
    print(f"{band_name}: acc={acc:.4f}, bal_acc={bal_acc:.4f}, f1={f1:.4f}")

# ==================== Permutation test & Bootstrap on best ====================
print(f"\n{'=' * 60}")
print(f"Best band: {best_result['band']}, accuracy: {best_result['accuracy']:.4f}")

clf_best = LogisticRegression(penalty='l1', C=1.0, solver='liblinear',
                              max_iter=1000, random_state=42)

print("Running permutation test (1000 iterations)...")
true_acc, p_value = permutation_test(
    best_result['X'], best_result['y'], best_result['group_ids'], clf_best
)
print(f"Permutation test done: p = {p_value:.4f}")

print("\nComputing Bootstrap confidence interval (1000 iterations)...")
ci_lower, ci_upper = bootstrap_ci(
    best_result['X'], best_result['y'], best_result['group_ids'],
    clf_best, n_boot=1000
)
print(f"Bootstrap done: 95% CI = [{ci_lower:.4f}, {ci_upper:.4f}]")

# ==================== Summary ====================
df = pd.DataFrame(results)
print("\nCombined four-state diagnosis results (LOSO-CV):")
print(df.to_string(index=False))
df.to_csv(os.path.join(root, 'diagnostic_combined_states_with_permutation.csv'), index=False)

with open(os.path.join(root, 'permutation_result.txt'), 'w') as f:
    f.write(f"Best band: {best_result['band']}\n")
    f.write(f"Accuracy: {true_acc:.4f}\n")
    f.write(f"Permutation p-value: {p_value:.4f}\n")
    f.write(f"95% CI (Bootstrap): [{ci_lower:.4f}, {ci_upper:.4f}]\n")

print(f"\nResults saved to {os.path.join(root, 'permutation_result.txt')}")

# ==================== Computational cost (training / inference time) ====================
n_bands = len(freq_bands)
folds_per_model = timing['n_fits'] // n_bands   # folds per LOSO-CV run
avg_fit = timing['fit'] / timing['n_fits']
avg_pred = timing['predict'] / timing['n_preds']

print("\n" + "=" * 60)
print("Computational cost (L1-logistic regression, LOSO-CV):")
print(f"  Feature dimension: {X.shape[1]} (four states concatenated)")
print(f"  Avg training time per fold (n=27): {avg_fit * 1000:.3f} ms")
print(f"  Total training time per LOSO-CV ({folds_per_model} folds): {avg_fit * folds_per_model:.4f} s")
print(f"  Avg inference time per subject:    {avg_pred * 1000:.4f} ms")

with open(os.path.join(root, 'computation_time_classification.txt'), 'w') as f:
    f.write("Computational cost (L1-logistic regression, LOSO-CV):\n")
    f.write(f"Feature dimension: {X.shape[1]} (four states concatenated)\n")
    f.write(f"Avg training time per fold (n=27): {avg_fit * 1000:.3f} ms\n")
    f.write(f"Total training time per LOSO-CV ({folds_per_model} folds): {avg_fit * folds_per_model:.4f} s\n")
    f.write(f"Avg inference time per subject: {avg_pred * 1000:.4f} ms\n")
print(f"Saved to {os.path.join(root, 'computation_time_classification.txt')}")