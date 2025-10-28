"""Demo script that trains simple models from the `classifiers` package
and shows plots using the `utils` helpers.

Run:
    python main.py

Dependencies: numpy, matplotlib
"""

from utils.data_loader import make_regression_data


def demo_regression():
    from classifiers import LinearRegression
    from utils.visualization import plot_regression

    X, y = make_regression_data(n_samples=120, n_features=1, noise=5.0)
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)
    r2 = model.score_r2(X, y)
    print(f"LinearRegression R^2: {r2:.4f}")
    plot_regression(X, y, preds, title=f"LinearRegression R^2={r2:.3f}")


def demo_linreg_classifier(plot=True, lrs=(0.001, 0.01, 0.1), epochs=(200, 1000, 2000)):
    """Train NumpyLinRegClass on binary labels (t2) for different learning rates and epochs.

    If plot==True, show a decision-boundary plot for the best model.
    Returns a summary dict of (lr, epochs) -> validation_accuracy.
    """
    # import lazily to avoid requiring matplotlib unless plotting
    from classifiers.linear import NumpyLinRegClass, accuracy
    from utils.data_loader import load_blob_dataset_5classes

    X_train, X_val, X_test, t_multi_train, t_multi_val, t_multi_test, t2_train, t2_val, t2_test = load_blob_dataset_5classes()

    results = {}
    best = {"acc": -1.0, "params": None, "model": None}

    for lr in lrs:
        for n_iter in epochs:
            model = NumpyLinRegClass(lr=lr, n_iters=n_iter)
            model.fit(X_train, t2_train)
            preds_val = model.predict(X_val)
            acc_val = accuracy(t2_val, preds_val)
            results[(lr, n_iter)] = acc_val
            print(f"lr={lr: .4f} epochs={n_iter:5d}  val_acc={acc_val:.4f}")
            if acc_val > best["acc"]:
                best.update({"acc": acc_val, "params": (lr, n_iter), "model": model})

    print("\nBest on validation:", best["params"], "acc=", best["acc"])

    if plot and best["model"] is not None:
        # lazy import matplotlib and create a decision boundary plot
        import matplotlib.pyplot as plt
        import numpy as np

        model = best["model"]
        # create mesh
        x_min, x_max = X_train[:, 0].min() - 1.0, X_train[:, 0].max() + 1.0
        y_min, y_max = X_train[:, 1].min() - 1.0, X_train[:, 1].max() + 1.0
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        grid_preds = model.predict(grid)
        Z = (grid_preds >= 0.5).astype(int).reshape(xx.shape)

        plt.figure(figsize=(8, 6))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
        # plot train points
        plt.scatter(X_train[:, 0], X_train[:, 1], c=t2_train, cmap='coolwarm', edgecolor='k', alpha=0.6, label='train')
        # plot validation points with marker for misclassified
        val_preds_labels = (model.predict(X_val) >= 0.5).astype(int)
        correct = val_preds_labels == t2_val
        plt.scatter(X_val[correct, 0], X_val[correct, 1], c=t2_val[correct], cmap='coolwarm', edgecolor='k', marker='o', s=60, label='val correct')
        plt.scatter(X_val[~correct, 0], X_val[~correct, 1], c=t2_val[~correct], cmap='coolwarm', edgecolor='k', marker='x', s=80, label='val wrong')
        plt.title(f"Best model lr={best['params'][0]} epochs={best['params'][1]} val_acc={best['acc']:.3f}")
        plt.legend()
        plt.show()

    return results


def demo_logistic_classifier(compare_scaling=True, lrs=(0.001, 0.01, 0.1), n_iters=1000, patience=20, plot=True):
    """Test logistic regression on binary data with various learning rates.

    - Implements early stopping (via LogisticRegressionClassifier.patience)
    - Tracks and plots learning curves (train/val loss)
    - Optionally compares performance with and without StandardScaler
    Returns a dict with results for 'unscaled' and 'scaled' (if compare_scaling).
    """
    # lazy imports
    from classifiers.logistic import LogisticRegressionClassifier
    from utils.data_loader import load_blob_dataset_5classes, StandardScaler, scale_split

    X_train, X_val, X_test, t_multi_train, t_multi_val, t_multi_test, t2_train, t2_val, t2_test = load_blob_dataset_5classes()

    def run_experiment(X_tr, X_v, y_tr, y_v, label):
        summary = {}
        best = {"acc": -1.0, "lr": None, "model": None}
        for lr in lrs:
            model = LogisticRegressionClassifier(lr=lr, n_iters=n_iters, patience=patience, verbose=False)
            model.fit(X_tr, y_tr, X_v, y_v)
            preds = model.predict(X_v)
            acc = (preds == y_v).mean()
            summary[lr] = {"val_acc": float(acc), "train_loss": list(model.train_loss), "val_loss": list(model.val_loss)}
            print(f"[{label}] lr={lr:.4f} val_acc={acc:.4f} (best so far {best['acc']:.4f})")
            if acc > best["acc"]:
                best.update({"acc": acc, "lr": lr, "model": model})
        return summary, best

    results = {}

    # Unscaled run
    print("\nRunning logistic experiments WITHOUT scaling")
    res_unscaled, best_unscaled = run_experiment(X_train, X_val, t2_train, t2_val, 'unscaled')
    results['unscaled'] = {'summary': res_unscaled, 'best': {'acc': float(best_unscaled['acc']), 'lr': best_unscaled['lr']}}

    if compare_scaling:
        print("\nRunning logistic experiments WITH StandardScaler (fit on train)")
        X_tr_s, X_v_s, X_te_s, scaler = scale_split(X_train, X_val, X_test)
        res_scaled, best_scaled = run_experiment(X_tr_s, X_v_s, t2_train, t2_val, 'scaled')
        results['scaled'] = {'summary': res_scaled, 'best': {'acc': float(best_scaled['acc']), 'lr': best_scaled['lr']}, 'scaler': scaler}

    # Plot learning curves for the best models
    if plot:
        import matplotlib.pyplot as plt

        def plot_losses(model_info, title):
            # model_info contains model instance under 'model' or we can re-run to access losses
            # Here we extract the best lr entry
            lr_best = model_info['best']['lr']
            if lr_best is None:
                return
            losses = model_info['summary'][lr_best]
            train_loss = losses['train_loss']
            val_loss = losses['val_loss']
            epochs = range(1, len(train_loss) + 1)
            plt.figure()
            plt.plot(epochs, train_loss, label='train_loss')
            if val_loss:
                plt.plot(epochs[:len(val_loss)], val_loss, label='val_loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss (BCE)')
            plt.title(title + f" (best lr={lr_best} val_acc={model_info['best']['acc']:.3f})")
            plt.legend()
            plt.show()

        plot_losses(results['unscaled'], 'Logistic Regression (unscaled)')
        if compare_scaling and 'scaled' in results:
            plot_losses(results['scaled'], 'Logistic Regression (scaled)')

    # print concise comparison
    print('\nComparison summary:')
    print('Unscaled best:', results['unscaled']['best'])
    if compare_scaling and 'scaled' in results:
        print('Scaled best  :', results['scaled']['best'])

    return results


def demo_mlp_classifier(hidden_units_list=(4, 8, 16), lrs=(0.01, 0.05), n_iters=500, patience=20, plot=True):
    """Test the MLP on binary data with different hidden layer sizes.

    - Tune learning rate and hidden size
    - Plot learning curves for best MLP and best logistic model for comparison
    - Returns a results dictionary with best models and summaries
    """
    from classifiers.neural_network import MLPBinaryLinRegClass
    from classifiers.logistic import LogisticRegressionClassifier
    from utils.data_loader import load_blob_dataset_5classes

    X_train, X_val, X_test, t_multi_train, t_multi_val, t_multi_test, t2_train, t2_val, t2_test = load_blob_dataset_5classes()

    mlp_results = {}
    best_mlp = {"acc": -1.0, "params": None, "model": None}

    for hidden in hidden_units_list:
        for lr in lrs:
            model = MLPBinaryLinRegClass(hidden_units=hidden, lr=lr, n_iters=n_iters, patience=patience, verbose=False)
            model.fit(X_train, t2_train, X_val, t2_val)
            acc = model.val_acc[-1] if model.val_acc else (model.train_acc[-1] if model.train_acc else 0.0)
            mlp_results[(hidden, lr)] = {"val_acc": float(acc), "train_loss": model.train_loss, "val_loss": model.val_loss, "train_acc": model.train_acc, "val_acc_list": model.val_acc, "model": model}
            print(f"MLP hidden={hidden} lr={lr:.4f} val_acc={acc:.4f}")
            if acc > best_mlp["acc"]:
                best_mlp.update({"acc": acc, "params": (hidden, lr), "model": model})

    # Train a logistic model for comparison with default best LR search
    best_log = {"acc": -1.0, "lr": None, "model": None}
    for lr in (0.001, 0.01, 0.1):
        log = LogisticRegressionClassifier(lr=lr, n_iters=n_iters, patience=patience, verbose=False)
        log.fit(X_train, t2_train, X_val, t2_val)
        acc = (log.predict(X_val) == t2_val).mean()
        print(f"Logistic lr={lr:.4f} val_acc={acc:.4f}")
        if acc > best_log["acc"]:
            best_log.update({"acc": float(acc), "lr": lr, "model": log})

    print("\nBest MLP:", best_mlp["params"], "acc=", best_mlp["acc"])
    print("Best Logistic:", best_log["lr"], "acc=", best_log["acc"])

    # Plot learning curves for best MLP and best logistic
    if plot:
        import matplotlib.pyplot as plt

        # MLP
        if best_mlp["model"] is not None:
            m = best_mlp["model"]
            epochs = range(1, len(m.train_loss) + 1)
            plt.figure()
            plt.plot(epochs, m.train_loss, label='mlp_train_loss')
            if m.val_loss:
                plt.plot(epochs[:len(m.val_loss)], m.val_loss, label='mlp_val_loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss (BCE)')
            plt.title(f"MLP learning curves hidden={best_mlp['params'][0]} lr={best_mlp['params'][1]}")
            plt.legend()
            plt.show()

        # Logistic
        if best_log["model"] is not None:
            lg = best_log["model"]
            epochs = range(1, len(lg.train_loss) + 1)
            plt.figure()
            plt.plot(epochs, lg.train_loss, label='log_train_loss')
            if lg.val_loss:
                plt.plot(epochs[:len(lg.val_loss)], lg.val_loss, label='log_val_loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss (BCE)')
            plt.title(f"Logistic learning curves lr={best_log['lr']}")
            plt.legend()
            plt.show()

    return {"mlp": mlp_results, "best_mlp": best_mlp, "best_log": best_log}


def final_evaluation(plot=True):
    """Run final evaluation on test set for all classifiers and report accuracies.

    Classifiers evaluated:
      1. NumpyLinRegClass (binary)
      2. LogisticRegressionClassifier (binary)
      3. MLPBinaryLinRegClass (binary)
      4. OneVsRestClassifier (multi-class)
      5. MultinomialLogisticRegression (multi-class)
      6. MLPMulticlass (multi-class)
    """
    # lazy imports
    from utils.data_loader import load_blob_dataset_5classes
    from classifiers.linear import NumpyLinRegClass, accuracy as lin_accuracy
    from classifiers.logistic import LogisticRegressionClassifier, OneVsRestClassifier, MultinomialLogisticRegression
    from classifiers.neural_network import MLPBinaryLinRegClass, MLPMulticlass
    import numpy as np

    X_train, X_val, X_test, t_multi_train, t_multi_val, t_multi_test, t2_train, t2_val, t2_test = load_blob_dataset_5classes()

    results = {}

    print('\nEvaluating binary classifiers...')

    # 1. Linear regression (binary)
    lin = NumpyLinRegClass(lr=0.01, n_iters=2000)
    lin.fit(X_train, t2_train)
    preds_tr = lin.predict(X_train)
    preds_val = lin.predict(X_val)
    preds_te = lin.predict(X_test)
    results['LinearRegression_binary'] = {
        'train': float(lin_accuracy(t2_train, preds_tr)),
        'val': float(lin_accuracy(t2_val, preds_val)),
        'test': float(lin_accuracy(t2_test, preds_te)),
    }

    # 2. Logistic Regression (binary)
    log = LogisticRegressionClassifier(lr=0.01, n_iters=2000, patience=50, verbose=False)
    log.fit(X_train, t2_train, X_val, t2_val)
    results['Logistic_binary'] = {
        'train': float((log.predict(X_train) == t2_train).mean()),
        'val': float((log.predict(X_val) == t2_val).mean()),
        'test': float((log.predict(X_test) == t2_test).mean()),
    }

    # 3. MLP (binary)
    mlp = MLPBinaryLinRegClass(hidden_units=16, lr=0.05, n_iters=1000, patience=50, verbose=False)
    mlp.fit(X_train, t2_train, X_val, t2_val)
    results['MLP_binary'] = {
        'train': float((mlp.predict(X_train) == t2_train).mean()),
        'val': float((mlp.predict(X_val) == t2_val).mean()),
        'test': float((mlp.predict(X_test) == t2_test).mean()),
    }

    print('\nEvaluating multi-class classifiers...')

    # 4. OneVsRest
    ovr = OneVsRestClassifier(lr=0.01, n_iters=2000)
    ovr.fit(X_train, t_multi_train, X_val, t_multi_val)
    results['OneVsRest'] = {
        'train': float((ovr.predict(X_train) == t_multi_train).mean()),
        'val': float((ovr.predict(X_val) == t_multi_val).mean()),
        'test': float((ovr.predict(X_test) == t_multi_test).mean()),
    }

    # 5. Multinomial Logistic Regression
    multi_log = MultinomialLogisticRegression(lr=0.1, n_iters=2000, patience=50, verbose=False)
    multi_log.fit(X_train, t_multi_train, X_val, t_multi_val)
    results['MultinomialLogistic'] = {
        'train': float((multi_log.predict(X_train) == t_multi_train).mean()),
        'val': float((multi_log.predict(X_val) == t_multi_val).mean()),
        'test': float((multi_log.predict(X_test) == t_multi_test).mean()),
    }

    # 6. MLP multiclass
    mlp_multi = MLPMulticlass(hidden_units=32, lr=0.05, n_iters=1000, patience=50, verbose=False)
    mlp_multi.fit(X_train, t_multi_train, X_val, t_multi_val)
    results['MLP_multiclass'] = {
        'train': float((mlp_multi.predict(X_train) == t_multi_train).mean()),
        'val': float((mlp_multi.predict(X_val) == t_multi_val).mean()),
        'test': float((mlp_multi.predict(X_test) == t_multi_test).mean()),
    }

    # Print table
    print('\nFinal evaluation results (accuracy):')
    header = f"{'Model':<25} {'Train':>8} {'Val':>8} {'Test':>8}"
    print(header)
    print('-' * len(header))
    for name, scores in results.items():
        print(f"{name:<25} {scores['train']*100:7.2f}% {scores['val']*100:7.2f}% {scores['test']*100:7.2f}%")

    # Plot comparison
    if plot:
        import matplotlib.pyplot as plt
        models = list(results.keys())
        train_scores = [results[m]['train'] for m in models]
        val_scores = [results[m]['val'] for m in models]
        test_scores = [results[m]['test'] for m in models]

        x = np.arange(len(models))
        width = 0.25

        plt.figure(figsize=(10, 6))
        plt.bar(x - width, train_scores, width, label='Train')
        plt.bar(x, val_scores, width, label='Val')
        plt.bar(x + width, test_scores, width, label='Test')
        plt.xticks(x, models, rotation=45, ha='right')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1.05)
        plt.title('Final evaluation accuracy by model and split')
        plt.legend()
        plt.tight_layout()
        plt.show()

    return results


if __name__ == '__main__':
    print("Running regression demo...")
    demo_regression()
    print("\nRunning linear-regression classifier experiments...\n")
    # The default call will attempt plotting; if matplotlib isn't available,
    # set plot=False or install matplotlib.
    demo_linreg_classifier(plot=True)
    print("\nRunning logistic-regression classifier experiments...\n")
    # Run logistic experiments and compare scaling vs no-scaling
    # Set plot=True to see learning curve plots (requires matplotlib)
    demo_logistic_classifier(compare_scaling=True, lrs=(0.001, 0.01, 0.1), n_iters=1000, patience=20, plot=True)
    print("\nRunning MLP classifier experiments...\n")
    # Compare MLP vs logistic; set plot=False to avoid matplotlib requirement
    demo_mlp_classifier(hidden_units_list=(4,8,16), lrs=(0.01,0.05), n_iters=500, patience=20, plot=True)
