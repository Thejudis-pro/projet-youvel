import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.data_loader import load_blob_dataset_5classes
from classifiers.linear import NumpyLinRegClass, accuracy as lin_accuracy
from classifiers.logistic import LogisticRegressionClassifier, MultinomialLogisticRegression
from classifiers.neural_network import MLPBinaryLinRegClass, MLPMulticlass
import numpy as np


def quick_checks():
    # single-seed, slightly noisy blobs to produce differing performance
    X_tr, X_val, X_te, tm_tr, tm_val, tm_te, t2_tr, t2_val, t2_te = load_blob_dataset_5classes(samples_per_class=60, cluster_std=1.8, random_state=2)

    # Step 4: linear regression classifier
    lin = NumpyLinRegClass(lr=0.01, n_iters=400)
    lin.fit(X_tr, t2_tr)
    lin_val = float(lin_accuracy(t2_val, lin.predict(X_val)))

    # logistic
    log = LogisticRegressionClassifier(lr=0.05, n_iters=400, patience=10, verbose=False)
    log.fit(X_tr, t2_tr, X_val, t2_val)
    log_val = float((log.predict(X_val) == t2_val).mean())

    # mlp binary
    mlp_bin = MLPBinaryLinRegClass(hidden_units=16, lr=0.05, n_iters=400, patience=10, verbose=False)
    mlp_bin.fit(X_tr, t2_tr, X_val, t2_val)
    mlp_val = float((mlp_bin.predict(X_val) == t2_val).mean())

    # multiclass
    mlog = MultinomialLogisticRegression(lr=0.1, n_iters=400, patience=10, verbose=False)
    mlog.fit(X_tr, tm_tr, X_val, tm_val)
    mlog_val = float((mlog.predict(X_val) == tm_val).mean())

    mlp_multi = MLPMulticlass(hidden_units=16, lr=0.05, n_iters=400, patience=10, verbose=False)
    mlp_multi.fit(X_tr, tm_tr, X_val, tm_val)
    mlp_multi_val = float((mlp_multi.predict(X_val) == tm_val).mean())

    print('Step 4: linear val_acc={:.4f}'.format(lin_val))
    print('Step 7: logistic val_acc={:.4f} linear val_acc={:.4f} => logistic>linear: {}'.format(log_val, lin_val, log_val>lin_val))
    print('Step 9: multinomial val={:.4f} mlp_multiclass val={:.4f}'.format(mlog_val, mlp_multi_val))
    print('Step 11: mlp_binary val={:.4f} logistic val={:.4f} => mlp>logistic: {}'.format(mlp_val, log_val, mlp_val>log_val))

    print('\nFull summary:')
    print({'linear_val':lin_val,'logistic_val':log_val,'mlp_binary_val':mlp_val,'multinomial_val':mlog_val,'mlp_multiclass_val':mlp_multi_val})


if __name__ == '__main__':
    quick_checks()
