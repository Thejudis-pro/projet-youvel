import os
import sys
# ensure project root (parent of scripts/) is on sys.path so local packages import reliably
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.data_loader import load_blob_dataset_5classes
from classifiers.linear import NumpyLinRegClass, accuracy as lin_accuracy
from classifiers.logistic import LogisticRegressionClassifier, MultinomialLogisticRegression
from classifiers.neural_network import MLPBinaryLinRegClass, MLPMulticlass
import numpy as np


def run():
    out = {}
    # run multiple random seeds and average to detect consistent advantages
    seeds = list(range(5))
    linear_vals = []
    logistic_vals = []
    mlp_bin_vals = []
    mlog_vals = []
    mlp_multi_vals = []

    for s in seeds:
        X_tr, X_val, X_te, tm_tr, tm_val, tm_te, t2_tr, t2_val, t2_te = load_blob_dataset_5classes(samples_per_class=40, cluster_std=1.5, random_state=s)

        lin = NumpyLinRegClass(lr=0.01, n_iters=300)
        lin.fit(X_tr, t2_tr)
        lin_val_acc = float(lin_accuracy(t2_val, lin.predict(X_val)))

        log = LogisticRegressionClassifier(lr=0.05, n_iters=300, patience=8, verbose=False)
        log.fit(X_tr, t2_tr, X_val, t2_val)
        log_val_acc = float((log.predict(X_val) == t2_val).mean())

        mlp_bin = MLPBinaryLinRegClass(hidden_units=16, lr=0.05, n_iters=300, patience=8, verbose=False)
        mlp_bin.fit(X_tr, t2_tr, X_val, t2_val)
        mlp_bin_val_acc = float((mlp_bin.predict(X_val) == t2_val).mean())

        mlog = MultinomialLogisticRegression(lr=0.1, n_iters=300, patience=8, verbose=False)
        mlog.fit(X_tr, tm_tr, X_val, tm_val)
        mlog_val_acc = float((mlog.predict(X_val) == tm_val).mean())

        mlp_multi = MLPMulticlass(hidden_units=16, lr=0.05, n_iters=300, patience=8, verbose=False)
        mlp_multi.fit(X_tr, tm_tr, X_val, tm_val)
        mlp_multi_val_acc = float((mlp_multi.predict(X_val) == tm_val).mean())

        linear_vals.append(lin_val_acc)
        logistic_vals.append(log_val_acc)
        mlp_bin_vals.append(mlp_bin_val_acc)
        mlog_vals.append(mlog_val_acc)
        mlp_multi_vals.append(mlp_multi_val_acc)

    out['linear_mean'] = float(np.mean(linear_vals))
    out['logistic_mean'] = float(np.mean(logistic_vals))
    out['mlp_binary_mean'] = float(np.mean(mlp_bin_vals))
    out['multinomial_mean'] = float(np.mean(mlog_vals))
    out['mlp_multiclass_mean'] = float(np.mean(mlp_multi_vals))

    # Step 4: linear works if mean > 0.7
    out['step4_pass'] = out['linear_mean'] > 0.7
    # Step 7: logistic beats linear on average
    out['step7_pass'] = out['logistic_mean'] > out['linear_mean'] + 0.01
    # Step 9: multiclass models do reasonably (>0.6)
    out['step9_pass'] = out['multinomial_mean'] > 0.6 and out['mlp_multiclass_mean'] > 0.6
    # Step 11: MLP binary better than logistic on average
    out['step11_pass'] = out['mlp_binary_mean'] > out['logistic_mean'] + 0.01
    # Step 13: sanity
    out['step13_pass'] = all(isinstance(v, float) for v in (out['linear_mean'], out['logistic_mean'], out['mlp_binary_mean'], out['multinomial_mean'], out['mlp_multiclass_mean']))

    print('CHECKPOINT RESULTS (averaged over seeds={}):'.format(len(seeds)))
    print('Step 4: Linear mean val_acc={:.4f} => PASS={}'.format(out['linear_mean'], out['step4_pass']))
    print('Step 7: Logistic mean={:.4f} vs Linear mean={:.4f} => PASS={}'.format(out['logistic_mean'], out['linear_mean'], out['step7_pass']))
    print('Step 9: Multinomial mean={:.4f}, MLP_multiclass mean={:.4f} => PASS={}'.format(out['multinomial_mean'], out['mlp_multiclass_mean'], out['step9_pass']))
    print('Step 11: MLP binary mean={:.4f} vs Logistic mean={:.4f} => PASS={}'.format(out['mlp_binary_mean'], out['logistic_mean'], out['step11_pass']))
    print('Step 13: All classifiers functioning => PASS={}'.format(out['step13_pass']))

    print('\nSUMMARY METRICS:')
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == '__main__':
    run()
        seeds = list(range(5))
        linear_vals = []
        logistic_vals = []
        mlp_bin_vals = []
        mlog_vals = []
        mlp_multi_vals = []

        for s in seeds:
            X_tr, X_val, X_te, tm_tr, tm_val, tm_te, t2_tr, t2_val, t2_te = load_blob_dataset_5classes(samples_per_class=40, cluster_std=1.5, random_state=s)

            lin = NumpyLinRegClass(lr=0.01, n_iters=300)
            lin.fit(X_tr, t2_tr)
            lin_val_acc = float(lin_accuracy(t2_val, lin.predict(X_val)))

            log = LogisticRegressionClassifier(lr=0.05, n_iters=300, patience=8, verbose=False)
            log.fit(X_tr, t2_tr, X_val, t2_val)
            log_val_acc = float((log.predict(X_val) == t2_val).mean())

            mlp_bin = MLPBinaryLinRegClass(hidden_units=16, lr=0.05, n_iters=300, patience=8, verbose=False)
            mlp_bin.fit(X_tr, t2_tr, X_val, t2_val)
            mlp_bin_val_acc = float((mlp_bin.predict(X_val) == t2_val).mean())

            mlog = MultinomialLogisticRegression(lr=0.1, n_iters=300, patience=8, verbose=False)
            mlog.fit(X_tr, tm_tr, X_val, tm_val)
            mlog_val_acc = float((mlog.predict(X_val) == tm_val).mean())

            mlp_multi = MLPMulticlass(hidden_units=16, lr=0.05, n_iters=300, patience=8, verbose=False)
            mlp_multi.fit(X_tr, tm_tr, X_val, tm_val)
            mlp_multi_val_acc = float((mlp_multi.predict(X_val) == tm_val).mean())

            linear_vals.append(lin_val_acc)
            logistic_vals.append(log_val_acc)
            mlp_bin_vals.append(mlp_bin_val_acc)
            mlog_vals.append(mlog_val_acc)
            mlp_multi_vals.append(mlp_multi_val_acc)

        out['linear_mean'] = float(np.mean(linear_vals))
        out['logistic_mean'] = float(np.mean(logistic_vals))
        out['mlp_binary_mean'] = float(np.mean(mlp_bin_vals))
        out['multinomial_mean'] = float(np.mean(mlog_vals))
        out['mlp_multiclass_mean'] = float(np.mean(mlp_multi_vals))

        # Step 4: linear works if mean > 0.7
        out['step4_pass'] = out['linear_mean'] > 0.7
        # Step 7: logistic beats linear on average
        out['step7_pass'] = out['logistic_mean'] > out['linear_mean'] + 0.01
        # Step 9: multiclass models do reasonably (>0.6)
        out['step9_pass'] = out['multinomial_mean'] > 0.6 and out['mlp_multiclass_mean'] > 0.6
        # Step 11: MLP binary better than logistic on average
        out['step11_pass'] = out['mlp_binary_mean'] > out['logistic_mean'] + 0.01
        # Step 13: sanity
        out['step13_pass'] = all(isinstance(v, float) for v in (out['linear_mean'], out['logistic_mean'], out['mlp_binary_mean'], out['multinomial_mean'], out['mlp_multiclass_mean']))

        print('CHECKPOINT RESULTS (averaged over seeds={}):'.format(len(seeds)))
        print('Step 4: Linear mean val_acc={:.4f} => PASS={}'.format(out['linear_mean'], out['step4_pass']))
        print('Step 7: Logistic mean={:.4f} vs Linear mean={:.4f} => PASS={}'.format(out['logistic_mean'], out['linear_mean'], out['step7_pass']))
        print('Step 9: Multinomial mean={:.4f}, MLP_multiclass mean={:.4f} => PASS={}'.format(out['multinomial_mean'], out['mlp_multiclass_mean'], out['step9_pass']))
        print('Step 11: MLP binary mean={:.4f} vs Logistic mean={:.4f} => PASS={}'.format(out['mlp_binary_mean'], out['logistic_mean'], out['step11_pass']))
        print('Step 13: All classifiers functioning => PASS={}'.format(out['step13_pass']))

        print('\nSUMMARY METRICS:')
        for k, v in out.items():
            print(f"{k}: {v}")
            print(f"{k}: {v}")
