"""Simple linear regression (ordinary least squares).
Uses numpy for computations. Supports 1D and multi-dimensional X.
"""

import numpy as np


class LinearRegression:
    """Ordinary least squares linear regression.

    Methods
    - fit(X, y)
    - predict(X)
    - score_r2(X, y)
    """

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None

    def _prepare(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def fit(self, X, y):
        X = self._prepare(X)
        y = np.asarray(y)
        # Add bias column
        X_design = np.hstack([np.ones((X.shape[0], 1)), X])
        # Closed-form solution: w = (X^T X)^{-1} X^T y
        w, *_ = np.linalg.lstsq(X_design, y, rcond=None)
        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self

    def predict(self, X):
        X = self._prepare(X)
        return (X @ self.coef_.reshape(-1)) + self.intercept_

    def score_r2(self, X, y):
        y = np.asarray(y)
        preds = self.predict(X)
        ss_res = ((y - preds) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        return 1 - ss_res / ss_tot


class NumpyLinRegClass:
    """Simple linear model implemented with numpy and gradient descent.

    This model fits a linear function y = Xw + b to targets y using
    mean-squared error and batch gradient descent. A bias term is
    included by default.

    Example usage:
        model = NumpyLinRegClass(lr=0.01, n_iters=1000)
        model.fit(X, y)
        preds = model.predict(X)

    Note: For binary classification where targets are 0/1, you can
    compute accuracy with the provided `accuracy` helper which
    thresholds predictions at 0.5.
    """

    def __init__(self, lr=0.01, n_iters=1000, fit_intercept=True, verbose=False):
        self.lr = lr
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.w = None
        self.b = 0.0

    def _prepare(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def fit(self, X, y):
        """Fit using batch gradient descent minimizing MSE.

        X: array-like, shape (n_samples, n_features)
        y: array-like, shape (n_samples,) or (n_samples,1)
        """
        X = self._prepare(X)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n_samples, n_features = X.shape

        # initialize weights (small random values) to avoid symmetry / zero-start issues
        rng = np.random.RandomState(0)
        self.w = (rng.rand(n_features, 1) * 2 - 1) / np.sqrt(max(1, n_features))
        self.b = 0.0

        for it in range(self.n_iters):
            preds = X.dot(self.w) + self.b  # shape (n_samples,1)
            error = preds - y
            # gradients
            dw = (2.0 / n_samples) * X.T.dot(error)  # shape (n_features,1)
            db = (2.0 / n_samples) * error.sum()

            # update
            self.w -= self.lr * dw
            self.b -= self.lr * db

            if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                loss = (error ** 2).mean()
                print(f"iter={it} loss={loss:.6f}")

        return self

    def predict(self, X):
        """Return continuous predictions (float). For binary classification
        threshold at 0.5 to obtain class labels.
        """
        X = self._prepare(X)
        return (X.dot(self.w) + self.b).reshape(-1)


def accuracy(y_true, y_pred, threshold=0.5):
    """Compute accuracy for binary labels. If y_pred is continuous,
    it will be thresholded at `threshold` to produce predicted labels.

    y_true: array-like of 0/1 labels
    y_pred: array-like of continuous predictions or binary labels
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if y_pred.dtype.kind in 'fc':
        y_pred_labels = (y_pred >= threshold).astype(int)
    else:
        y_pred_labels = y_pred.astype(int)
    return (y_pred_labels == y_true).mean()
