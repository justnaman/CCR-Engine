"""
rate_model.py
-------------
Short-rate simulation engine using the Hull-White one-factor model.

Why Hull-White: it's the market-standard short-rate model for simulating
future rate paths in counterparty exposure (CCR) engines because it is
mean-reverting (rates don't drift to absurd levels over a 5-10Y horizon)
and has closed-form bond pricing, which makes swap valuation along each
simulated path tractable.

dr(t) = [theta(t) - a*r(t)] dt + sigma * dW(t)

Parameters (a, sigma) are set to realistic post-2023 USD rate-vol regime
levels. In a production desk environment these would be calibrated to the
live swaption volatility surface; here they are documented, defensible
assumptions (see README for the calibration note).
"""

import numpy as np


class HullWhiteSimulator:
    def __init__(self, r0: float, a: float = 0.03, sigma: float = 0.012, seed: int = 42):
        """
        r0    : current short rate (e.g. 0.045 for 4.5%)
        a     : mean reversion speed (typical USD calibration: 0.01-0.05)
        sigma : volatility of short rate (typical USD calibration: 0.008-0.015)
        """
        self.r0 = r0
        self.a = a
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def simulate_paths(self, n_paths: int, n_steps: int, horizon_years: float, theta_const: float = None):
        """
        Simulates n_paths short-rate trajectories over [0, horizon_years].

        theta_const: long-run mean reversion target. If None, defaults to r0
                     (i.e. rates mean-revert back to today's level - a common
                     simplifying assumption for a portfolio/demo project).

        Returns: time_grid (n_steps+1,), rate_paths (n_paths, n_steps+1)
        """
        if theta_const is None:
            theta_const = self.r0

        dt = horizon_years / n_steps
        time_grid = np.linspace(0, horizon_years, n_steps + 1)

        rate_paths = np.zeros((n_paths, n_steps + 1))
        rate_paths[:, 0] = self.r0

        dW = self.rng.normal(0, np.sqrt(dt), size=(n_paths, n_steps))

        for t in range(1, n_steps + 1):
            prev = rate_paths[:, t - 1]
            drift = (self.a * (theta_const - prev)) * dt
            diffusion = self.sigma * dW[:, t - 1]
            rate_paths[:, t] = prev + drift + diffusion

        return time_grid, rate_paths
