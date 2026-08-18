import os
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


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
suffix = '_features.npz'

records = []
best_result = {'accuracy': 0, 'band': None, 'state': None,
               'X': None, 'y': None, 'group_ids': None, 'clf': None}
timing = {'fit': 0.0, 'predict': 0.0, 'n_fits': 0, 'n_preds': 0}

# ==================== Main loop ====================
for band_idx, band_name in enumerate(freq_bands):
    print(f"\n{'='*50}\nBand: {band_name}")

    for state in states:
        X_list, y_list = [], []

        for group in groups:
            state_dir = os.path.join(root, group, state)
            if not os.path.exists(state_dir):
                continue
            for fname in os.listdir(state_dir):
                if not fname.endswith(suffix):
                    continue
                data = np.load(os.path.join(state_dir, fname), allow_pickle=True)
                feat = data['features'][band_idx, :]  # (210,)
                X_list.append(feat)
                y_list.append(0 if group == 'HC' else 1)

        if not X_list:
            print(f"  State {state}: no data")
            continue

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

        records.append({'band': band_name, 'state': state,
                        'accuracy': acc, 'balanced_accuracy': bal_acc})
        print(f"  {state}: acc={acc:.4f}, bal_acc={bal_acc:.4f}")

        if acc > best_result['accuracy']:
            best_result.update({'accuracy': acc, 'band': band_name, 'state': state,
                                'X': X, 'y': y, 'group_ids': group_ids, 'clf': clf})

# ==================== Permutation test & Bootstrap for best ====================
print(f"\n{'='*60}")
print(f"Best single-state: {best_result['band']} + {best_result['state']} "
      f"(accuracy = {best_result['accuracy']:.4f})")

clf_best = LogisticRegression(penalty='l1', C=1.0, solver='liblinear',
                              max_iter=1000, random_state=42)

print("Running permutation test (1000 iterations)...")
true_acc, p_value = permutation_test(
    best_result['X'], best_result['y'], best_result['group_ids'],
    clf_best, n_perm=1000
)
print(f"Permutation test done: p = {p_value:.4f}")

print("Running Bootstrap (1000 iterations)...")
ci_lower, ci_upper = bootstrap_ci(
    best_result['X'], best_result['y'], best_result['group_ids'],
    clf_best, n_boot=1000
)
print(f"Bootstrap done: 95% CI = [{ci_lower:.4f}, {ci_upper:.4f}]")

# ==================== Summary ====================
df = pd.DataFrame(records)
summary = df.pivot(index='band', columns='state', values='accuracy')
summary_bal = df.pivot(index='band', columns='state', values='balanced_accuracy')

print("\n" + "="*60)
print("Accuracy summary (band × state):")
print(summary.round(4))

best_band, best_state = summary.stack().idxmax()
print(f"\nBest single-state: {best_band} + {best_state} = {summary.max().max():.4f}")
print(f"Permutation p = {p_value:.4f}")
print(f"95% CI = [{ci_lower:.4f}, {ci_upper:.4f}]")

# ==================== Heatmap ====================
summary = summary.reindex(index=freq_bands, columns=states)
plt.figure(figsize=(10, 6))
sns.heatmap(summary, annot=True, fmt='.3f', cmap='viridis',
            cbar_kws={'label': 'Accuracy'})
plt.title('PD vs HC classification accuracy (band × state)')
plt.tight_layout()
plt.savefig(os.path.join(root, 'diagnostic_accuracy_heatmap.png'), dpi=300)
plt.show()

# ==================== Save results ====================
summary.to_csv(os.path.join(root, 'diagnostic_accuracy_summary.csv'))
summary_bal.to_csv(os.path.join(root, 'diagnostic_balanced_accuracy_summary.csv'))

with open(os.path.join(root, 'permutation_result_singlestate.txt'), 'w') as f:
    f.write(f"Best combination: {best_band} + {best_state}\n")
    f.write(f"Accuracy: {summary.max().max():.4f}\n")
    f.write(f"Permutation p-value: {p_value:.4f}\n")
    f.write(f"95% CI (Bootstrap): [{ci_lower:.4f}, {ci_upper:.4f}]\n")

print(f"\nResults saved to {root}")

# ==================== Computational cost (training / inference time) ====================
n_models = len(freq_bands) * len(states)      # number of LOSO-CV runs (band x state)
folds_per_model = timing['n_fits'] // n_models
avg_fit = timing['fit'] / timing['n_fits']
avg_pred = timing['predict'] / timing['n_preds']

print("\n" + "=" * 60)
print("Computational cost (L1-logistic regression, LOSO-CV):")
print(f"  Feature dimension: 210 (single state, single band)")
print(f"  Avg training time per fold (n=27): {avg_fit * 1000:.3f} ms")
print(f"  Total training time per LOSO-CV ({folds_per_model} folds): {avg_fit * folds_per_model:.4f} s")
print(f"  Avg inference time per subject:    {avg_pred * 1000:.4f} ms")

with open(os.path.join(root, 'computation_time_classification_singlestate.txt'), 'w') as f:
    f.write("Computational cost (L1-logistic regression, LOSO-CV):\n")
    f.write("Feature dimension: 210 (single state, single band)\n")
    f.write(f"Avg training time per fold (n=27): {avg_fit * 1000:.3f} ms\n")
    f.write(f"Total training time per LOSO-CV ({folds_per_model} folds): {avg_fit * folds_per_model:.4f} s\n")
    f.write(f"Avg inference time per subject: {avg_pred * 1000:.4f} ms\n")
print(f"Saved to {os.path.join(root, 'computation_time_classification_singlestate.txt')}")