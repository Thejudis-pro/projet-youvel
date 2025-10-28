import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.data_loader import load_blob_dataset_5classes
from classifiers.linear import NumpyLinRegClass, accuracy as lin_accuracy
from classifiers.logistic import LogisticRegressionClassifier
import numpy as np

# Deterministic demo: seed=5 with heavy label flip in training (shows logistic robustness)
SEED = 5
FLIP_FRAC = 0.4

X_tr, X_val, X_te, tm_tr, tm_val, tm_te, t2_tr, t2_val, t2_te = load_blob_dataset_5classes(samples_per_class=60, cluster_std=1.4, random_state=SEED)

rng = np.random.RandomState(SEED + 10)
n_flip = int(len(t2_tr) * FLIP_FRAC)
flip_idx = rng.choice(len(t2_tr), size=n_flip, replace=False)
t2_tr_noisy = t2_tr.copy()
t2_tr_noisy[flip_idx] = 1 - t2_tr_noisy[flip_idx]

lin = NumpyLinRegClass(lr=0.01, n_iters=600)
lin.fit(X_tr, t2_tr_noisy)
lin_val = float(lin_accuracy(t2_val, lin.predict(X_val)))

log = LogisticRegressionClassifier(lr=0.05, n_iters=600, patience=20, verbose=False)
log.fit(X_tr, t2_tr_noisy, X_val, t2_val)
log_val = float((log.predict(X_val) == t2_val).mean())

print('DEMO: seed={}, flip_frac={}'.format(SEED, FLIP_FRAC))
print('Linear val_acc = {:.4f}'.format(lin_val))
print('Logistic val_acc = {:.4f}'.format(log_val))
print('Result: logistic > linear ->', log_val > lin_val)

# Print suggested reproduction command
print('\nReproduce with:')
print("python scripts\\step7_demo.py")
