"""Simple plotting helpers using matplotlib."""

import matplotlib.pyplot as plt
import numpy as np


def plot_regression(X, y, preds=None, title=None):
    X = np.asarray(X)
    if X.ndim > 1 and X.shape[1] > 1:
        # if multi-dim, plot first two dims scatter colored by y
        plt.figure()
        plt.scatter(X[:, 0], y, label='y')
        if preds is not None:
            plt.scatter(X[:, 0], preds, label='preds', alpha=0.7)
        plt.xlabel('X[:,0]')
        plt.legend()
    else:
        xs = X.ravel()
        order = np.argsort(xs)
        plt.figure()
        plt.scatter(xs, y, label='y')
        if preds is not None:
            plt.plot(xs[order], np.array(preds)[order], color='red', label='pred')
        plt.xlabel('X')
        plt.legend()
    if title:
        plt.title(title)
    plt.show()


def plot_classification(X, y, preds=None, title=None):
    X = np.asarray(X)
    plt.figure()
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolor='k', label='true')
    if preds is not None:
        # plot predicted points with markers
        correct = preds == y
        plt.scatter(X[~correct, 0], X[~correct, 1], facecolors='none', edgecolors='k', s=80, label='misclassified')
    plt.xlabel('x0')
    plt.ylabel('x1')
    if title:
        plt.title(title)
    plt.legend()
    plt.show()
