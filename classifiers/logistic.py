"""Minimal logistic regression (binary) using gradient descent.
"""

import numpy as np


class LogisticRegression:
    """Binary logistic regression with simple batch gradient descent.

    Params:
        lr: learning rate
        n_iters: number of iterations
        fit_intercept: whether to fit an intercept
    """

    def __init__(self, lr=0.1, n_iters=1000, fit_intercept=True):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.weights = None

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def _add_intercept(self, X):
        if not self.fit_intercept:
            return X
        intercept = np.ones((X.shape[0], 1))
        return np.hstack((intercept, X))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        X = self._add_intercept(X)
        n_features = X.shape[1]
        # initialize weights (small random values) before training
        rng = np.random.RandomState(0)
        self.weights = (rng.rand(n_features) * 2 - 1) / np.sqrt(max(1, n_features))

        for i in range(self.n_iters):
            z = X.dot(self.weights)
            preds = self._sigmoid(z)
            # gradient
            grad = X.T.dot(preds - y) / y.size
            self.weights -= self.lr * grad
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        X = self._add_intercept(X)
        return self._sigmoid(X.dot(self.weights))

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


class LogisticRegressionClassifier:
    """Binary logistic regression trained with batch gradient descent.

    Features:
    - Binary cross-entropy loss tracking per epoch
    - predict_proba() and predict()
    - Optional validation evaluation during training
    - Early stopping based on validation loss with tolerance and patience
    """

    def __init__(self, lr=0.1, n_iters=1000, fit_intercept=True, tol=1e-4, patience=10, verbose=False):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.patience = patience
        self.verbose = verbose

        self.weights = None
        self.train_loss = []
        self.val_loss = []

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def _add_intercept(self, X):
        if not self.fit_intercept:
            return X
        intercept = np.ones((X.shape[0], 1))
        return np.hstack((intercept, X))

    def _bce_loss(self, y_true, probs, eps=1e-12):
        y_true = y_true.reshape(-1)
        probs = np.clip(probs.reshape(-1), eps, 1 - eps)
        return -np.mean(y_true * np.log(probs) + (1 - y_true) * np.log(1 - probs))

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        X = self._add_intercept(X)

        n_samples, n_features = X.shape
        # initialize weights (small random values)
        rng = np.random.RandomState(0)
        self.weights = (rng.rand(n_features) * 2 - 1) / np.sqrt(max(1, n_features))

        best_val_loss = np.inf
        best_weights = None
        epochs_no_improve = 0

        for it in range(self.n_iters):
            z = X.dot(self.weights)
            probs = self._sigmoid(z)
            # gradient of BCE wrt weights: X^T (probs - y) / n
            grad = X.T.dot(probs - y) / n_samples
            self.weights -= self.lr * grad

            loss = self._bce_loss(y, probs)
            self.train_loss.append(loss)

            if X_val is not None and y_val is not None:
                Xv = np.asarray(X_val, dtype=float)
                if Xv.ndim == 1:
                    Xv = Xv.reshape(-1, 1)
                Xv = self._add_intercept(Xv)
                pv = self._sigmoid(Xv.dot(self.weights))
                vloss = self._bce_loss(np.asarray(y_val, dtype=float).reshape(-1), pv)
                self.val_loss.append(vloss)

                # early stopping check
                if best_val_loss - vloss > self.tol:
                    best_val_loss = vloss
                    best_weights = self.weights.copy()
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                    print(f"iter={it} train_loss={loss:.6f} val_loss={vloss:.6f} epochs_no_improve={epochs_no_improve}")

                if self.patience is not None and epochs_no_improve >= self.patience:
                    if self.verbose:
                        print(f"Early stopping at iter={it} (no improvement for {self.patience} epochs). Best val_loss={best_val_loss:.6f}")
                    break
            else:
                # no validation set
                if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                    print(f"iter={it} train_loss={loss:.6f}")

        # restore best weights if we used validation
        if best_weights is not None:
            self.weights = best_weights

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        X = self._add_intercept(X)
        return self._sigmoid(X.dot(self.weights))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class MultinomialLogisticRegression:
    """Multinomial logistic regression (softmax) for multi-class classification.

    Trains using batch gradient descent on categorical cross-entropy.

    Parameters:
        lr: learning rate
        n_iters: maximum number of iterations
        fit_intercept: whether to add bias term
        tol: improvement tolerance for early stopping (on val loss)
        patience: epochs with no improvement to trigger early stopping
        verbose: whether to print progress
    """

    def __init__(self, lr=0.1, n_iters=1000, fit_intercept=True, tol=1e-4, patience=None, verbose=False):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.patience = patience
        self.verbose = verbose

        self.W = None  # shape (n_features, n_classes)
        self.b = None  # shape (n_classes,)
        self.classes_ = None
        self.train_loss = []
        self.val_loss = []

    def _softmax(self, Z):
        # Z: (n_samples, n_classes)
        Z = Z - Z.max(axis=1, keepdims=True)
        exp = np.exp(Z)
        return exp / exp.sum(axis=1, keepdims=True)

    def _one_hot(self, y, n_classes):
        y = np.asarray(y, dtype=int).reshape(-1)
        oh = np.zeros((y.size, n_classes), dtype=float)
        oh[np.arange(y.size), y] = 1.0
        return oh

    def _cce_loss(self, y_true_onehot, probs, eps=1e-12):
        probs = np.clip(probs, eps, 1 - eps)
        return -np.mean(np.sum(y_true_onehot * np.log(probs), axis=1))

    def _add_intercept(self, X):
        if not self.fit_intercept:
            return X
        intercept = np.ones((X.shape[0], 1))
        return np.hstack((intercept, X))

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X_val is not None:
            Xv = np.asarray(X_val, dtype=float)
            if Xv.ndim == 1:
                Xv = Xv.reshape(-1, 1)
        else:
            Xv = None

        # add intercept column if requested
        if self.fit_intercept:
            X = self._add_intercept(X)
            if Xv is not None:
                Xv = self._add_intercept(Xv)

        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        n_classes = self.classes_.size

        # initialize weights
        rng = np.random.RandomState(0)
        self.W = rng.normal(scale=0.01, size=(n_features, n_classes))
        self.b = np.zeros(n_classes)

        Y_onehot = self._one_hot(y, n_classes)

        best_val_loss = np.inf
        best_params = None
        epochs_no_improve = 0

        for it in range(self.n_iters):
            # forward
            logits = X.dot(self.W) + self.b  # (n_samples, n_classes)
            probs = self._softmax(logits)

            # loss
            loss = self._cce_loss(Y_onehot, probs)
            self.train_loss.append(loss)

            # gradient
            grad_logits = (probs - Y_onehot) / n_samples  # (n_samples, n_classes)
            dW = X.T.dot(grad_logits)  # (n_features, n_classes)
            db = grad_logits.sum(axis=0)

            # update
            self.W -= self.lr * dW
            self.b -= self.lr * db

            # validation
            if Xv is not None and y_val is not None:
                Yv_oh = self._one_hot(y_val, n_classes)
                pv = self._softmax(Xv.dot(self.W) + self.b)
                vloss = self._cce_loss(Yv_oh, pv)
                self.val_loss.append(vloss)

                if best_val_loss - vloss > self.tol:
                    best_val_loss = vloss
                    best_params = (self.W.copy(), self.b.copy())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                    print(f"iter={it} train_loss={loss:.6f} val_loss={vloss:.6f} epochs_no_improve={epochs_no_improve}")

                if self.patience is not None and epochs_no_improve >= self.patience:
                    if self.verbose:
                        print(f"Early stopping at iter={it}; best_val_loss={best_val_loss:.6f}")
                    break
            else:
                if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                    print(f"iter={it} train_loss={loss:.6f}")

        # restore best if available
        if best_params is not None:
            self.W, self.b = best_params

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.fit_intercept:
            X = self._add_intercept(X)
        logits = X.dot(self.W) + self.b
        return self._softmax(logits)

    def predict(self, X):
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]


class OneVsRestClassifier:
    """One-vs-rest (OvR) multi-class wrapper using binary LogisticRegressionClassifier.

    Trains one binary classifier per class and predicts the class with highest probability.
    """

    def __init__(self, lr=0.1, n_iters=1000, fit_intercept=True, tol=1e-4, patience=10, verbose=False):
        # store kwargs for binary classifiers
        self.base_kwargs = dict(lr=lr, n_iters=n_iters, fit_intercept=fit_intercept, tol=tol, patience=patience, verbose=verbose)
        self.classifiers_ = {}
        self.classes_ = None

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self.classes_ = np.unique(y)
        self.classifiers_ = {}

        for cls in self.classes_:
            y_bin = (y == cls).astype(int)
            clf = LogisticRegressionClassifier(**self.base_kwargs)
            if X_val is not None and y_val is not None:
                yv_bin = (np.asarray(y_val, dtype=int).reshape(-1) == cls).astype(int)
                clf.fit(X, y_bin, X_val, yv_bin)
            else:
                clf.fit(X, y_bin)
            self.classifiers_[cls] = clf

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.classes_ is None:
            raise ValueError('OneVsRestClassifier not fitted')
        probs = [self.classifiers_[cls].predict_proba(X) for cls in self.classes_]
        return np.vstack(probs).T

    def predict(self, X):
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]
