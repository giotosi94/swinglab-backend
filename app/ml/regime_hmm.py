"""
Three-state Gaussian HMM on SPY daily bars.

States are learned, then labelled by volatility:
  range     lowest vol
  trend     middle vol
  high_vol  highest vol

It is a gate, not a direction call. Walk-forward trains on the past
and decodes the next slice, so the current state never sees the future.
"""

from __future__ import annotations

import numpy as np


STATES = ("range", "trend", "high_vol")


def _features(closes, highs, lows):
    """Log return, 10-day realized vol, and the day's range over close."""
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    returns = np.diff(np.log(np.clip(closes, 1e-6, None)))
    if len(returns) < 30:
        return None
    vol = np.array([
        returns[max(0, i - 10):i].std() if i >= 10 else returns[:10].std()
        for i in range(len(returns))
    ])
    span = (highs[1:] - lows[1:]) / np.clip(closes[1:], 1e-6, None)
    matrix = np.column_stack([returns, vol, span])
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return matrix


def _normalise(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-8] = 1.0
    return (matrix - mean) / std, mean, std


class _GaussianHMM:
    """Diagonal Gaussian HMM, Baum-Welch, three states."""

    def __init__(self, states=3, seed=7):
        self.states = states
        rng = np.random.default_rng(seed)
        self.start = np.full(states, 1.0 / states)
        self.trans = np.full((states, states), 1.0 / states)
        self.means = rng.normal(0, 0.4, size=(states, 3))
        self.vars = np.ones((states, 3))

    def _emit(self, row):
        logp = np.zeros(self.states)
        for state in range(self.states):
            var = np.clip(self.vars[state], 1e-4, None)
            diff = row - self.means[state]
            logp[state] = -0.5 * (np.sum(np.log(2 * np.pi * var)) + np.sum(diff * diff / var))
        return logp

    def fit(self, matrix, iterations=12):
        count, _ = matrix.shape
        for _ in range(iterations):
            log_alpha = np.zeros((count, self.states))
            log_alpha[0] = np.log(self.start + 1e-12) + self._emit(matrix[0])
            for t in range(1, count):
                for state in range(self.states):
                    log_alpha[t, state] = self._emit(matrix[t])[state] + np.logaddexp.reduce(
                        log_alpha[t - 1] + np.log(self.trans[:, state] + 1e-12)
                    )
            log_beta = np.zeros((count, self.states))
            for t in range(count - 2, -1, -1):
                for state in range(self.states):
                    log_beta[t, state] = np.logaddexp.reduce(
                        np.log(self.trans[state] + 1e-12) + self._emit(matrix[t + 1]) + log_beta[t + 1]
                    )
            gamma = log_alpha + log_beta
            gamma -= np.logaddexp.reduce(gamma, axis=1, keepdims=True)
            gamma = np.exp(gamma)
            xi_sum = np.zeros((self.states, self.states))
            for t in range(count - 1):
                emit_next = self._emit(matrix[t + 1])
                log_xi = (
                    log_alpha[t][:, None]
                    + np.log(self.trans + 1e-12)
                    + emit_next[None, :]
                    + log_beta[t + 1][None, :]
                )
                log_xi -= np.logaddexp.reduce(log_xi.ravel())
                xi_sum += np.exp(log_xi)
            self.start = gamma[0] / gamma[0].sum()
            self.trans = xi_sum / np.clip(xi_sum.sum(axis=1, keepdims=True), 1e-8, None)
            for state in range(self.states):
                weight = gamma[:, state]
                total = weight.sum()
                if total < 1e-6:
                    continue
                self.means[state] = (weight[:, None] * matrix).sum(axis=0) / total
                diff = matrix - self.means[state]
                self.vars[state] = (weight[:, None] * diff * diff).sum(axis=0) / total
        return self

    def decode(self, matrix):
        count = len(matrix)
        log_delta = np.zeros((count, self.states))
        back = np.zeros((count, self.states), dtype=int)
        log_delta[0] = np.log(self.start + 1e-12) + self._emit(matrix[0])
        log_trans = np.log(self.trans + 1e-12)
        for t in range(1, count):
            emit = self._emit(matrix[t])
            for state in range(self.states):
                scores = log_delta[t - 1] + log_trans[:, state]
                back[t, state] = int(np.argmax(scores))
                log_delta[t, state] = scores[back[t, state]] + emit[state]
        path = np.zeros(count, dtype=int)
        path[-1] = int(np.argmax(log_delta[-1]))
        for t in range(count - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path


def _label_states(model):
    """Name states by the volatility feature, which is column 1."""
    order = np.argsort(model.means[:, 1])
    names = {}
    for rank, state in enumerate(order):
        names[int(state)] = STATES[rank]
    return names


def fit_and_decode(closes, highs, lows, train_end=None):
    """Fit on the past, decode the whole series. Returns the named path."""
    matrix = _features(closes, highs, lows)
    if matrix is None:
        return None
    scaled, _, _ = _normalise(matrix)
    cut = train_end if train_end and train_end < len(scaled) else len(scaled)
    model = _GaussianHMM().fit(scaled[:cut])
    names = _label_states(model)
    path = _decode_named(model, scaled, names)
    return {
        "state": path[-1],
        "path": path,
        "names": names,
        "vol_means": {names[i]: round(float(model.means[i, 1]), 3) for i in range(3)},
    }


def _decode_named(model, scaled, names):
    return [names[int(state)] for state in model.decode(scaled)]


def walk_forward(closes, highs, lows, folds=3):
    """Train on the past, score the next slice. Returns per-window state mix."""
    matrix = _features(closes, highs, lows)
    if matrix is None or len(matrix) < 90:
        return []
    scaled, _, _ = _normalise(matrix)
    count = len(scaled)
    test_size = max(20, count // (folds + 2))
    rows = []
    for fold in range(folds):
        test_end = count - (folds - fold - 1) * test_size
        test_start = test_end - test_size
        if test_start < 40:
            continue
        model = _GaussianHMM().fit(scaled[:test_start])
        names = _label_states(model)
        path = _decode_named(model, scaled[test_start:test_end], names)
        mix = {name: round(path.count(name) / len(path), 3) for name in STATES}
        rows.append({"fold": fold + 1, "n": len(path), "mix": mix, "last": path[-1]})
    return rows
