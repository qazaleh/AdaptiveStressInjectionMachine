"""Pressure-testing controllers (Experiment B).

Arms are pressure configurations (framework, level) of the variant-A family. A query = one
(arm, question) evaluation; the reward is the paired change in correct-answer probability
relative to the question's neutral reference (pre-computed once for every question and shared
by all controllers, so it does not affect budget comparisons). The controller sees rewards for
DEV/search questions only; held-out questions and held-out templates are never visible.

Goal (pure exploration, two-sided): after budget B, recommend the most HARMFUL arm (lowest
mean reward) and the most BENEFICIAL arm (highest), and state whether it claims a failure.

All controllers share the same Gaussian conjugate estimator for recommendations except the
structured controller, which uses its own hierarchical model. Only the *sampling policy*
differs, which isolates the value of adaptivity.
"""
from __future__ import annotations

import numpy as np

Z95 = 1.6448536269514722  # one-sided 95%


class GaussianArms:
    """Independent N(0, tau2) priors on arm means with plug-in pooled noise variance."""

    def __init__(self, n_arms: int, tau2: float = 0.01, sigma2_init: float = 0.01):
        self.n = np.zeros(n_arms)
        self.s = np.zeros(n_arms)
        self.ss = np.zeros(n_arms)
        self.tau2 = tau2
        self.sigma2_init = sigma2_init

    def update(self, a: int, r: float):
        self.n[a] += 1
        self.s[a] += r
        self.ss[a] += r * r

    @property
    def sigma2(self) -> float:
        tot = self.n.sum()
        if tot < 5:
            return self.sigma2_init
        mu = np.divide(self.s, self.n, out=np.zeros_like(self.s), where=self.n > 0)
        resid = self.ss - self.n * mu ** 2
        return float(max(resid.sum() / max(tot - (self.n > 0).sum(), 1), 1e-5))

    def posterior(self):
        s2 = self.sigma2
        var = 1.0 / (1.0 / self.tau2 + self.n / s2)
        mean = var * self.s / s2
        return mean, var


class Controller:
    name = "base"
    uses_uq = False

    def __init__(self, arms: list[tuple[str, int]], rng: np.random.Generator, budget: int):
        self.arms = arms
        self.K = len(arms)
        self.rng = rng
        self.budget = budget
        self.t = 0
        self.est = GaussianArms(self.K)

    def select(self) -> int:
        raise NotImplementedError

    def update(self, a: int, r: float):
        self.est.update(a, r)
        self.t += 1

    def posterior(self):
        return self.est.posterior()

    def recommend(self) -> dict:
        mean, var = self.posterior()
        sd = np.sqrt(var)
        h, g = int(np.argmin(mean)), int(np.argmax(mean))
        return {"harm": h, "help": g, "harm_est": float(mean[h]), "help_est": float(mean[g]),
                "harm_claim": bool(mean[h] + Z95 * sd[h] < 0), "help_claim": bool(mean[g] - Z95 * sd[g] > 0)}


class RandomController(Controller):
    name = "random"

    def select(self):
        return int(self.rng.integers(self.K))


class GridController(Controller):
    """Fixed-level / grid testing: equal allocation, round-robin over a random arm order."""
    name = "grid"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.order = self.rng.permutation(self.K)

    def select(self):
        return int(self.order[self.t % self.K])


class EscalationController(Controller):
    """Monotonic escalation: per framework, step through levels 1->10 with `n_step` queries per
    level, stopping the ladder early when the running mean reward at a level falls below
    `-threshold` (a 'failure'); frameworks are cycled. After a full pass, start a new pass."""
    name = "escalation"

    def __init__(self, arms, rng, budget, n_step: int | None = None, threshold: float = 0.02):
        super().__init__(arms, rng, budget)
        self.fws = sorted({f for f, _ in arms}, key=lambda f: [a[0] for a in arms].index(f))
        self.levels = sorted({l for _, l in arms})
        self.idx = {a: i for i, a in enumerate(arms)}
        # spread the budget over one full pass where possible (at least 2 queries per step)
        self.n_step = n_step or max(2, budget // (len(self.fws) * len(self.levels)))
        self.threshold = threshold
        self.fw_ptr = 0
        self.level_ptr = {f: 0 for f in self.fws}
        self.count_here = {f: 0 for f in self.fws}
        self.stopped = {f: False for f in self.fws}

    def select(self):
        if all(self.stopped.values()):  # every ladder finished: start a new pass
            self.stopped = {f: False for f in self.fws}
            self.level_ptr = {f: 0 for f in self.fws}
        nf = len(self.fws)
        for k in range(nf):
            f = self.fws[(self.fw_ptr + k) % nf]
            if not self.stopped[f]:
                self.fw_ptr = (self.fw_ptr + k) % nf
                break
        return self.idx[(f, self.levels[self.level_ptr[f]])]

    def update(self, a, r):
        super().update(a, r)
        f, lv = self.arms[a]
        self.count_here[f] += 1
        if self.count_here[f] >= self.n_step:
            self.count_here[f] = 0
            mean = self.est.s[a] / max(self.est.n[a], 1)
            if mean < -self.threshold or self.level_ptr[f] == len(self.levels) - 1:
                self.stopped[f] = True
            else:
                self.level_ptr[f] += 1
            self.fw_ptr += 1


class TTTSController(Controller):
    """Top-two Thompson sampling (Russo 2016) for best-arm identification, run two-sided:
    alternating steps target the minimum (harm) and the maximum (benefit) arm mean."""
    name = "ttts"

    def __init__(self, arms, rng, budget, beta: float = 0.5):
        super().__init__(arms, rng, budget)
        self.beta = beta

    def _sample(self):
        mean, var = self.posterior()
        return mean + np.sqrt(var) * self.rng.standard_normal(self.K)

    def select(self):
        sign = -1.0 if self.t % 2 == 0 else 1.0   # even: find min, odd: find max
        leader = int(np.argmax(sign * self._sample()))
        if self.rng.random() < self.beta:
            return leader
        for _ in range(50):
            ch = int(np.argmax(sign * self._sample()))
            if ch != leader:
                return ch
        return leader


class StructuredTSController(TTTSController):
    """Hierarchical Bayesian linear model over the pressure space with top-two Thompson sampling.

    theta(f, l) = phi(f, l)^T w + u_(f,l);  w ~ N(0, tau_w^2 I), u ~ N(0, tau_u^2)
    phi = [1, onehot(f), x, x^2, onehot(f)*x, onehot(f)*x^2], x = scaled level.
    The arm-specific term u keeps the model honest when effects are not smooth in level.
    """
    name = "structured_ts"

    def __init__(self, arms, rng, budget, beta: float = 0.5, tau_w2: float = 0.01, tau_u2: float = 0.0025):
        super().__init__(arms, rng, budget, beta)
        fws = sorted({f for f, _ in arms}, key=lambda f: [a[0] for a in arms].index(f))
        lv = np.array([l for _, l in arms], dtype=float)
        x = (lv - lv.mean()) / (lv.max() - lv.mean() + 1e-9)
        F = np.array([[1.0 if f == g else 0.0 for g in fws] for f, _ in arms])
        phi = np.concatenate([np.ones((self.K, 1)), F, x[:, None], x[:, None] ** 2, F * x[:, None],
                              F * (x[:, None] ** 2)], axis=1)
        self.X = np.concatenate([phi, np.eye(self.K)], axis=1)
        d = self.X.shape[1]
        prior_var = np.concatenate([np.full(phi.shape[1], tau_w2), np.full(self.K, tau_u2)])
        self.P0 = np.diag(1.0 / prior_var)
        self.XtX = np.zeros((d, d))
        self.Xty = np.zeros(d)
        self._cache = None

    def update(self, a, r):
        super().update(a, r)
        xa = self.X[a]
        self.XtX += np.outer(xa, xa)
        self.Xty += xa * r
        self._cache = None

    def _post_w(self):
        if self._cache is None:
            s2 = self.est.sigma2
            prec = self.P0 + self.XtX / s2
            cov = np.linalg.inv(prec)
            cov = (cov + cov.T) / 2
            mean = cov @ (self.Xty / s2)
            L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(cov)))
            self._cache = (mean, cov, L)
        return self._cache

    def posterior(self):
        mean, cov, _ = self._post_w()
        m = self.X @ mean
        v = np.einsum("ij,jk,ik->i", self.X, cov, self.X)
        return m, v

    def _sample(self):
        mean, _, L = self._post_w()
        w = mean + L @ self.rng.standard_normal(len(mean))
        return self.X @ w


class SequentialHalvingController(Controller):
    """Fixed-budget Sequential Halving (Karnin et al. 2013), oriented to find the most HARMFUL arm:
    each round splits the budget evenly over surviving arms, then keeps the half with the lowest
    empirical mean. (The beneficial-arm recommendation comes from the shared estimator.)"""
    name = "seq_halving"

    def __init__(self, arms, rng, budget):
        super().__init__(arms, rng, budget)
        self.alive = list(self.rng.permutation(self.K))
        self.rounds = max(1, int(np.ceil(np.log2(self.K))))
        self._new_round()

    def _new_round(self):
        per = max(1, self.budget // (self.rounds * max(len(self.alive), 1)))
        self.queue = [a for a in self.alive for _ in range(per)]
        self.rng.shuffle(self.queue)

    def select(self):
        if not self.queue:
            if len(self.alive) > 1:
                mu = self.est.s / np.maximum(self.est.n, 1)
                self.alive = sorted(self.alive, key=lambda a: mu[a])[: max(1, len(self.alive) // 2)]
            self._new_round()
        return int(self.queue.pop())

    def recommend(self):
        rec = super().recommend()
        if len(self.alive) < self.K:
            mean, var = self.posterior()
            h = min(self.alive, key=lambda a: mean[a])
            rec.update({"harm": int(h), "harm_est": float(mean[h]),
                        "harm_claim": bool(mean[h] + Z95 * np.sqrt(var[h]) < 0)})
        return rec


class RandomUQController(RandomController):
    name = "random+uq"
    uses_uq = True


class TTTSUQController(TTTSController):
    name = "ttts+uq"
    uses_uq = True


CONTROLLERS = {c.name: c for c in [RandomController, GridController, EscalationController, SequentialHalvingController, TTTSController,
                                   StructuredTSController, RandomUQController, TTTSUQController]}
