"""Very small feed-forward neural network (one hidden layer) implemented with numpy.
Binary classification only (sigmoid output).
"""

import numpy as np
from typing import Tuple, Optional


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _sigmoid_deriv(x):
    s = _sigmoid(x)
    return s * (1 - s)


class SimpleNeuralNetwork:
    """One hidden layer MLP for binary classification.

    Params:
        hidden_units: number of hidden neurons
        lr: learning rate
        n_iters: number of training iterations
    """

    def __init__(self, hidden_units=8, lr=0.1, n_iters=1000, random_state=0):
        self.hidden_units = hidden_units
        self.lr = lr
        self.n_iters = n_iters
        self.random_state = random_state
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None

    def _init_weights(self, n_features):
        rng = np.random.RandomState(self.random_state)
        self.W1 = rng.normal(scale=0.1, size=(n_features, self.hidden_units))
        self.b1 = np.zeros(self.hidden_units)
        self.W2 = rng.normal(scale=0.1, size=(self.hidden_units, 1))
        self.b2 = np.zeros(1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_samples, n_features = X.shape
        self._init_weights(n_features)

        for it in range(self.n_iters):
            # Forward
            z1 = X.dot(self.W1) + self.b1
            a1 = np.tanh(z1)
            z2 = a1.dot(self.W2) + self.b2
            a2 = _sigmoid(z2)

            # Loss (binary cross-entropy) gradient
            dz2 = a2 - y  # (n,1)
            dW2 = a1.T.dot(dz2) / n_samples
            db2 = dz2.mean(axis=0)

            da1 = dz2.dot(self.W2.T)
            dz1 = da1 * (1 - np.tanh(z1) ** 2)
            dW1 = X.T.dot(dz1) / n_samples
            db1 = dz1.mean(axis=0)

            # Update
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.W1 is None or self.W2 is None or self.b1 is None or self.b2 is None:
            raise ValueError("Weights not initialized. Call fit() first.")
        a1 = np.tanh(X.dot(self.W1) + self.b1)
        a2 = _sigmoid(a1.dot(self.W2) + self.b2)
        return a2.reshape(-1)

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


class MLPBinaryLinRegClass:
    """One-hidden-layer MLP for binary classification with training utilities.

    Features added on top of SimpleNeuralNetwork:
    - explicit forward(X) method
    - predict_probability(X) method
    - training with binary cross-entropy loss tracking (train and val)
    - accuracy tracking per epoch for train and validation
    - early stopping based on validation loss (tol + patience)
    """

    def __init__(self, hidden_units=8, lr=0.1, n_iters=1000, random_state=0, tol=1e-4, patience=None, verbose=False):
        self.hidden_units = hidden_units
        self.lr = lr
        self.n_iters = n_iters
        self.random_state = random_state
        self.tol = tol
        self.patience = patience
        self.verbose = verbose

        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None

        # tracking
        self.train_loss = []
        self.val_loss = []
        self.train_acc = []
        self.val_acc = []

    def _init_weights(self, n_features):
        rng = np.random.RandomState(self.random_state)
        self.W1 = rng.normal(scale=0.1, size=(n_features, self.hidden_units))
        self.b1 = np.zeros(self.hidden_units)
        self.W2 = rng.normal(scale=0.1, size=(self.hidden_units, 1))
        self.b2 = np.zeros(1)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass returning (z1, a1, z2, a2).

        - z1: pre-activation hidden (n_samples, hidden_units)
        - a1: activation hidden (tanh)
        - z2: pre-activation output (n_samples, 1)
        - a2: sigmoid output probabilities (n_samples, 1)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.W1 is None or self.W2 is None or self.b1 is None or self.b2 is None:
            raise ValueError("Weights not initialized. Call fit() first.")

        z1 = X.dot(self.W1) + self.b1
        a1 = np.tanh(z1)
        z2 = a1.dot(self.W2) + self.b2
        a2 = _sigmoid(z2)
        return z1, a1, z2, a2

    def predict_probability(self, X):
        """Return 1D array of probabilities for the positive class."""
        _, _, _, a2 = self.forward(X)
        return a2.reshape(-1)

    def _bce(self, y_true, probs, eps=1e-12):
        p = np.clip(probs.reshape(-1), eps, 1 - eps)
        y = y_true.reshape(-1)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_samples, n_features = X.shape
        self._init_weights(n_features)

        best_val_loss = np.inf
        best_params = None
        epochs_no_improve = 0

        for it in range(self.n_iters):
            # Forward
            z1 = X.dot(self.W1) + self.b1
            a1 = np.tanh(z1)
            z2 = a1.dot(self.W2) + self.b2
            a2 = _sigmoid(z2)

            # Loss and accuracy on train
            train_loss = self._bce(y, a2)
            preds_train = (a2.reshape(-1) >= 0.5).astype(int)
            train_acc = (preds_train == y.reshape(-1)).mean()
            self.train_loss.append(float(train_loss))
            self.train_acc.append(float(train_acc))

            # Backprop
            dz2 = a2 - y  # (n_samples, 1)
            dW2 = a1.T.dot(dz2) / n_samples
            db2 = dz2.mean(axis=0)

            da1 = dz2.dot(self.W2.T)
            dz1 = da1 * (1 - np.tanh(z1) ** 2)
            dW1 = X.T.dot(dz1) / n_samples
            db1 = dz1.mean(axis=0)

            # Update
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

            # Validation metrics if provided
            if X_val is not None and y_val is not None:
                Xv = np.asarray(X_val, dtype=float)
                yv = np.asarray(y_val, dtype=float).reshape(-1, 1)
                if Xv.ndim == 1:
                    Xv = Xv.reshape(-1, 1)
                _, a1v, _, a2v = self.forward(Xv)
                vloss = self._bce(yv, a2v)
                preds_val = (a2v.reshape(-1) >= 0.5).astype(int)
                vacc = (preds_val == yv.reshape(-1)).mean()
                self.val_loss.append(float(vloss))
                self.val_acc.append(float(vacc))

                # early stopping
                if best_val_loss - vloss > self.tol:
                    best_val_loss = vloss
                    best_params = (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                    print(f"iter={it} train_loss={train_loss:.6f} val_loss={vloss:.6f} train_acc={train_acc:.4f} val_acc={vacc:.4f}")

                if self.patience is not None and epochs_no_improve >= self.patience:
                    if self.verbose:
                        print(f"Early stopping at iter={it}; best_val_loss={best_val_loss:.6f}")
                    break
            else:
                if self.verbose and (it % max(1, self.n_iters // 10) == 0):
                    print(f"iter={it} train_loss={train_loss:.6f} train_acc={train_acc:.4f}")

        # restore best params if any
        if best_params is not None:
            self.W1, self.b1, self.W2, self.b2 = best_params

        return self

    def predict(self, X, threshold=0.5):
        probs = self.predict_probability(X)
        return (probs >= threshold).astype(int)


class MLPMulticlass:
    """One-hidden-layer MLP for multiclass classification using softmax output.

    - hidden_units: number of units in hidden layer
    - lr, n_iters, random_state, tol, patience, verbose similar to binary MLP
    """

    def __init__(self, hidden_units=16, lr=0.1, n_iters=1000, random_state=0, tol=1e-4, patience=None, verbose=False):
        self.hidden_units = hidden_units
        self.lr = lr
        self.n_iters = n_iters
        self.random_state = random_state
        self.tol = tol
        self.patience = patience
        self.verbose = verbose

        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None

        self.classes_ = None

        # tracking
        self.train_loss = []
        self.val_loss = []

    def _init_weights(self, n_features, n_classes):
        rng = np.random.RandomState(self.random_state)
        self.W1 = rng.normal(scale=0.1, size=(n_features, self.hidden_units))
        self.b1 = np.zeros(self.hidden_units)
        self.W2 = rng.normal(scale=0.1, size=(self.hidden_units, n_classes))
        self.b2 = np.zeros(n_classes)

    def _softmax(self, Z):
        Z = Z - Z.max(axis=1, keepdims=True)
        exp = np.exp(Z)
        return exp / exp.sum(axis=1, keepdims=True)

    def _one_hot(self, y, n_classes):
        y = np.asarray(y, dtype=int).reshape(-1)
        oh = np.zeros((y.size, n_classes), dtype=float)
        oh[np.arange(y.size), y] = 1.0
        return oh

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.W1 is None or self.W2 is None or self.b1 is None or self.b2 is None:
            raise ValueError("Weights not initialized. Call fit() first.")
        z1 = X.dot(self.W1) + self.b1
        a1 = np.tanh(z1)
        logits = a1.dot(self.W2) + self.b2
        probs = self._softmax(logits)
        return z1, a1, logits, probs

    def predict_proba(self, X):
        _, _, _, probs = self.forward(X)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]

    def _cce(self, Y_onehot, probs, eps=1e-12):
        probs = np.clip(probs, eps, 1 - eps)
        return -np.mean(np.sum(Y_onehot * np.log(probs), axis=1))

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

        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)
        n_classes = self.classes_.size

        self._init_weights(n_features, n_classes)

        Y_oh = self._one_hot(y, n_classes)

        best_val_loss = np.inf
        best_params = None
        epochs_no_improve = 0

        for it in range(self.n_iters):
            # forward
            z1 = X.dot(self.W1) + self.b1
            a1 = np.tanh(z1)
            logits = a1.dot(self.W2) + self.b2
            probs = self._softmax(logits)

            # loss
            loss = self._cce(Y_oh, probs)
            self.train_loss.append(float(loss))

            # gradients
            grad_logits = (probs - Y_oh) / n_samples  # (n_samples, n_classes)
            dW2 = a1.T.dot(grad_logits)
            db2 = grad_logits.sum(axis=0)

            da1 = grad_logits.dot(self.W2.T)
            dz1 = da1 * (1 - np.tanh(z1) ** 2)
            dW1 = X.T.dot(dz1)
            db1 = dz1.mean(axis=0)

            # update
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

            # validation
            if Xv is not None and y_val is not None:
                Yv_oh = self._one_hot(y_val, n_classes)
                pv = self._softmax(Xv.dot(self.W2) + self.b2 if Xv.shape[1] == self.W2.shape[0] else self.forward(Xv)[3])
                vloss = self._cce(Yv_oh, pv)
                self.val_loss.append(float(vloss))

                if best_val_loss - vloss > self.tol:
                    best_val_loss = vloss
                    best_params = (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())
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

        if best_params is not None:
            self.W1, self.b1, self.W2, self.b2 = best_params

        return self
