import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.data_loader import load_blob_dataset_5classes
from classifiers.linear import NumpyLinRegClass, accuracy as lin_accuracy
from classifiers.logistic import LogisticRegressionClassifier
import numpy as np


def noisy_comparison():
    flip_fracs = [0.0, 0.1, 0.2, 0.3, 0.4]
    seeds = [2, 3, 4, 5]
    results = []
    for f in flip_fracs:
        for s in seeds:
            X_tr, X_val, X_te, tm_tr, tm_val, tm_te, t2_tr, t2_val, t2_te = load_blob_dataset_5classes(samples_per_class=60, cluster_std=1.4, random_state=s)
            rng = np.random.RandomState(s + 10)
            n_flip = int(len(t2_tr) * f)
            flip_idx = rng.choice(len(t2_tr), size=n_flip, replace=False) if n_flip > 0 else []
            t2_tr_noisy = t2_tr.copy()
            if n_flip > 0:
                t2_tr_noisy[flip_idx] = 1 - t2_tr_noisy[flip_idx]

            lin = NumpyLinRegClass(lr=0.01, n_iters=400)
            lin.fit(X_tr, t2_tr_noisy)
            lin_val = float(lin_accuracy(t2_val, lin.predict(X_val)))

            log = LogisticRegressionClassifier(lr=0.05, n_iters=400, patience=8, verbose=False)
            log.fit(X_tr, t2_tr_noisy, X_val, t2_val)
            log_val = float((log.predict(X_val) == t2_val).mean())

            results.append((f, s, lin_val, log_val, log_val > lin_val))

    # print table of cases where logistic>linear
    print('Cases where logistic > linear (flip_frac, seed, linear_val, logistic_val):')
    found = 0
    for r in results:
        if r[4]:
            print(r)
            found += 1
    if found == 0:
        print('None found in sweep. Summary (first 10 rows):')
        for r in results[:10]:
            print(r)

if __name__ == '__main__':
    noisy_comparison()
