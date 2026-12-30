"""
Multi-asset three-state Gaussian HMM.

Fits on equities, bonds, gold, credit, dollar, oil, vol. States named by volatility.
Returns the latest state probability vector, not a hard gate.
Used as a soft size multiplier in the risk manager.
"""

from __future__ import annotations

import numpy as np


STATES = ("range", "trend", "high_vol")
ASSETS = ("SPY", "QQQ", "IWM", "TLT", "GLD", "HYG", "UUP", "USO", "VXX")


def _features(closes, highs, lows):
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    if len(closes) < 40:
        return None
    returns = np.diff(np.log(np.clip(closes, 1e-6, None)))
    vol = np.array([
        returns[max(0, i - 10):i].std() if i >= 10 else returns[:10].std()
        for i in range(len(returns))
    ])
    span = (highs[1:] - lows[1:]) / np.clip(closes[1:], 1e-6, None)
    matrix = np.column_stack([returns, vol, span])
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def _normalise(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-8] = 1.0
    return (matrix - mean) / std


class _GaussianHMM:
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

    def fit(self, matrix, iterations=8):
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

    def probabilities(self, matrix):
        count = len(matrix)
        log_alpha = np.zeros((count, self.states))
        log_alpha[0] = np.log(self.start + 1e-12) + self._emit(matrix[0])
        for t in range(1, count):
            for state in range(self.states):
                log_alpha[t, state] = self._emit(matrix[t])[state] + np.logaddexp.reduce(
                    log_alpha[t - 1] + np.log(self.trans[:, state] + 1e-12)
                )
        last = log_alpha[-1]
        last -= np.logaddexp.reduce(last)
        return np.exp(last)


def _label(model):
    order = np.argsort(model.means[:, 1])
    return {int(state): STATES[rank] for rank, state in enumerate(order)}


def fit_multi(series: dict) -> dict:
    """
    series: {ticker: {"closes": [...], "highs": [...], "lows": [...]}}
    Returns the average state probability across assets that had enough bars.
    """
    probs = []
    used = []
    for ticker, bars in series.items():
        matrix = _features(bars.get("closes") or [], bars.get("highs") or [], bars.get("lows") or [])
        if matrix is None or len(matrix) < 60:
            continue
        scaled = _normalise(matrix)
        model = _GaussianHMM().fit(scaled)
        names = _label(model)
        raw = model.probabilities(scaled)
        named = {names[i]: float(raw[i]) for i in range(3)}
        probs.append(named)
        used.append(ticker)
    if not probs:
        return {"probabilities": None, "assets": [], "multiplier": 1.0, "reason": "no data"}
    avg = {state: round(sum(p.get(state, 0) for p in probs) / len(probs), 3) for state in STATES}
    high = avg.get("high_vol", 0)
    trend = avg.get("trend", 0)
    if high > 0.6:
        mult = 0.7
        reason = f"alta vol {high:.0%} → 0.7x"
    elif trend > 0.7:
        mult = 1.1
        reason = f"trend {trend:.0%} → 1.1x"
    else:
        mult = 1.0
        reason = "neutro → 1.0x"
    return {
        "probabilities": avg,
        "assets": used,
        "multiplier": mult,
        "reason": reason,
    }
