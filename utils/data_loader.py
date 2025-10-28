"""Data loading and synthetic dataset generators."""

import numpy as np


def make_regression_data(n_samples=100, n_features=1, noise=1.0, random_state=0):
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    true_w = rng.randn(n_features)
    y = X.dot(true_w) + rng.randn(n_samples) * noise
    if n_features == 1:
        X = X.reshape(-1, 1)
    return X, y


def load_blob_dataset_5classes(samples_per_class=400, n_classes=5, train_frac=0.5, val_frac=0.25, test_frac=0.25, cluster_std=0.9, random_state=0):
    """Create a 5-class blob dataset and split into train/val/test.

    Each class is a gaussian blob in 2D. By default there are
    `samples_per_class` samples per class (400 -> 2000 total).

    Returns (in this order):
        X_train, X_val, X_test,
        t_multi_train, t_multi_val, t_multi_test,
        t2_train, t2_val, t2_test

    Where t_multi_* are integer class labels {0..4} and t2_* are binary
    labels where classes 0,1,2 -> 0 and classes 3,4 -> 1.
    """

    rng = np.random.RandomState(random_state)
    total_samples = samples_per_class * n_classes

    # arrange class centers around a circle for separation
    angles = np.linspace(0, 2 * np.pi, n_classes, endpoint=False)
    radius = 5.0
    centers = np.column_stack([np.cos(angles) * radius, np.sin(angles) * radius])

    X_list = []
    y_list = []
    for cls in range(n_classes):
        center = centers[cls]
        pts = rng.normal(loc=center, scale=cluster_std, size=(samples_per_class, 2))
        X_list.append(pts)
        y_list.append(np.full(samples_per_class, cls, dtype=int))

    X = np.vstack(X_list)
    y = np.hstack(y_list)

    # shuffle
    perm = rng.permutation(total_samples)
    X = X[perm]
    y = y[perm]

    # compute split sizes
    n_train = int(total_samples * train_frac)
    n_val = int(total_samples * val_frac)
    # ensure the rest goes to test to avoid rounding issues
    n_test = total_samples - n_train - n_val

    X_train = X[:n_train]
    X_val = X[n_train:n_train + n_val]
    X_test = X[n_train + n_val:]

    t_multi_train = y[:n_train]
    t_multi_val = y[n_train:n_train + n_val]
    t_multi_test = y[n_train + n_val:]

    # binary target: classes 0,1,2 -> 0 ; classes 3,4 -> 1
    def to_binary(labels):
        return np.where(labels <= 2, 0, 1).astype(int)

    t2_train = to_binary(t_multi_train)
    t2_val = to_binary(t_multi_val)
    t2_test = to_binary(t_multi_test)

    return X_train, X_val, X_test, t_multi_train, t_multi_val, t_multi_test, t2_train, t2_val, t2_test


def make_classification_data(n_samples=200, noise=0.2, random_state=0):
    """Backward-compatible alias: small two-blob dataset for quick demos."""
    rng = np.random.RandomState(random_state)
    n0 = n_samples // 2
    n1 = n_samples - n0
    X0 = rng.normal(loc=[-1.5, -1.5], scale=0.8, size=(n0, 2))
    X1 = rng.normal(loc=[1.5, 1.5], scale=0.8, size=(n1, 2))
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def load_csv(path, delimiter=',', skip_header=False):
    data = np.loadtxt(path, delimiter=delimiter, skiprows=1 if skip_header else 0)
    return data


class StandardScaler:
    """Simple StandardScaler similar to sklearn.

    Usage:
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_val_s = scaler.transform(X_val)
    """

    def __init__(self, with_mean=True, with_std=True, eps=1e-8):
        self.with_mean = with_mean
        self.with_std = with_std
        self.eps = eps
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.with_mean:
            self.mean_ = X.mean(axis=0)
        else:
            self.mean_ = np.zeros(X.shape[1], dtype=float)
        if self.with_std:
            # use unbiased estimator (ddof=0) to match sklearn's Default
            self.scale_ = X.std(axis=0)
            # avoid zero division
            self.scale_[self.scale_ < self.eps] = 1.0
        else:
            self.scale_ = np.ones(X.shape[1], dtype=float)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("StandardScaler instance is not fitted yet. Call 'fit' with training data first.")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled):
        Xs = np.asarray(X_scaled, dtype=float)
        if Xs.ndim == 1:
            Xs = Xs.reshape(-1, 1)
        return Xs * self.scale_ + self.mean_


def scale_split(X_train, X_val, X_test, with_mean=True, with_std=True):
    """Fit StandardScaler on X_train, then transform train/val/test.

    Returns: X_train_s, X_val_s, X_test_s, scaler
    """
    scaler = StandardScaler(with_mean=with_mean, with_std=with_std)
    scaler.fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler
