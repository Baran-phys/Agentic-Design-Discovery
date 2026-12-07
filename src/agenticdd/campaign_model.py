"""Constrained recipe advice on a single, host-selected development context."""
import numpy as np
from ConfigSpace import CategoricalHyperparameter, Configuration
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from smac.acquisition.function.abstract_acquisition_function import AbstractAcquisitionFunction
from smac.acquisition.maximizer.random_search import RandomSearch

from agenticdd.contract import digest


def recipe_values(config):
    return {name: value.item() if isinstance(value, np.generic) else value for name, value in config.items()}


class _ConstrainedImprovement(AbstractAcquisitionFunction):
    """Gaussian EI using the regression forest, multiplied by its separate feasibility estimate."""

    def __init__(self, space, rows, seed):
        super().__init__()
        self.space = space
        self.classifier = self.regressor = None
        self.count = len(rows)
        self.successes = sum(row["gate_pass"] for row in rows)
        if not rows:
            return
        x = self.features(np.stack([Configuration(space, row["recipe"]).get_array() for row in rows]))
        y = np.array([row["utility"] for row in rows], dtype=float)
        gate = np.array([row["gate_pass"] for row in rows], dtype=bool)
        if not np.isfinite(y).all() or any(type(row["gate_pass"]) is not bool for row in rows):
            raise ValueError("Expected finite utilities and boolean gates")
        options = dict(n_estimators=64, random_state=seed, n_jobs=1, max_features=1.0)
        if 0 < self.successes < len(rows):
            self.classifier = RandomForestClassifier(**options).fit(x, gate)
        if self.successes:
            self.regressor = RandomForestRegressor(**options).fit(x[gate], y[gate])
            self.best = float(y[gate].max())

    def features(self, vectors):
        columns = []
        for i, hp in enumerate(self.space.values()):
            v = vectors[:, i]
            if isinstance(hp, CategoricalHyperparameter):
                columns.extend(v == k for k in range(len(hp.choices)))
            else:
                columns.append(np.nan_to_num(v, nan=-1.0))
        return np.column_stack(columns) if columns else np.zeros((len(vectors), 1))

    def components(self, vectors):
        x = self.features(vectors)
        if self.classifier is None:
            p = np.full(len(x), (self.successes + 1) / (self.count + 2))
        else:
            p = self.classifier.predict_proba(x)[:, 1]
        draws = None if self.regressor is None else np.array([t.predict(x) for t in self.regressor.estimators_])
        return p, draws

    def _compute(self, X):
        p, draws = self.components(X)
        if draws is not None and self.successes >= 2:
            # Trees cannot extrapolate above the largest training response.
            # Use Gaussian EI with their mean and spread, as in SMAC's EI.
            from scipy.special import ndtr
            delta = draws.mean(axis=0) - self.best
            sd = draws.std(axis=0)
            z = np.divide(delta, sd, out=np.zeros_like(delta), where=sd > 0)
            ei = np.where(sd > 0, delta * ndtr(z) + sd * np.exp(-z*z/2) / np.sqrt(2*np.pi),
                          np.maximum(delta, 0))
            return (p * np.maximum(ei, 0))[:, None]
        return p[:, None]

    def forecast(self, config):
        x = config.get_array()[None, :]
        p, draws = self.components(x)
        return dict(recipe=recipe_values(config), observations=self.count, passes=self.successes,
                    pass_probability=None if not self.count else float(p[0]),
                    conditional_utility=None if draws is None else float(draws.mean()),
                    interval=None if self.successes < 2 else np.quantile(draws, [.05, .95]).tolist(),
                    interval_kind="uncalibrated central 90% of tree predictions",
                    acquisition=float(self._compute(x)[0, 0]),
                    status="cold" if self.successes < 2 or self.count == self.successes else "fitted")


def forecast(space, observations, recipe, *, seed=0):
    model = _ConstrainedImprovement(space, observations, seed)
    return model.forecast(Configuration(space, recipe))


class _RankedChallengers(RandomSearch):
    def _maximize(self, previous_configs, n_points):
        return super()._maximize(previous_configs, n_points, _sorted=True)


def suggest(space, observations, *, seed=0):
    model = _ConstrainedImprovement(space, observations, seed)
    previous = [Configuration(space, row["recipe"]) for row in observations]
    seen = {digest(recipe_values(config)) for config in previous}
    if not previous:
        return model.forecast(space.get_default_configuration())
    if not len(space):
        raise ValueError("SMAC challenger pool exhausted; all parameters are fixed")
    effective_seed = (seed + len(previous)) % 2**32
    space.seed(effective_seed)
    optimizer = _RankedChallengers(space, model, challengers=256, seed=effective_seed)
    for candidate in optimizer.maximize(previous, n_points=256):
        if digest(recipe_values(candidate)) not in seen:
            return model.forecast(candidate)
    raise ValueError("SMAC challenger pool exhausted; no unevaluated recipe proposed")


def diagnostics(space, observations, *, seed=0):
    """Leave every replicate of a held-out recipe together. Summaries concern this fixed panel."""
    groups = {}
    for row in observations:
        groups.setdefault(digest(row["recipe"]), []).append(row)
    ys, predictions, covered, gate_errors = [], [], [], []
    for key, heldout in groups.items():
        training = [r for k, rows in groups.items() if k != key for r in rows]
        result = forecast(space, training, heldout[0]["recipe"], seed=seed)
        for row in heldout:
            if result["pass_probability"] is not None:
                gate_errors.append((float(row["gate_pass"]) - result["pass_probability"])**2)
            if row["gate_pass"] and result["conditional_utility"] is not None:
                ys.append(row["utility"])
                predictions.append(result["conditional_utility"])
                if result["interval"] is not None:
                    lo, hi = result["interval"]
                    covered.append(lo <= ys[-1] <= hi)
    r2 = None
    if len(ys) >= 2 and np.var(ys) > 0:
        r2 = float(1 - np.mean(np.square(np.subtract(ys, predictions))) / np.var(ys))
    coverage = float(np.mean(covered)) if covered else None
    # Declared operational diagnostic, not a coverage guarantee.
    trusted = len(groups) >= 10 and len(covered) >= 5 and r2 is not None and r2 > 0 and coverage >= .8
    return dict(validation="leave-one-recipe-out", distinct_recipes=len(groups), r2=r2,
                conditional_predictions=len(ys), interval_count=len(covered), coverage=coverage,
                gate_brier=float(np.mean(gate_errors)) if gate_errors else None, trusted=trusted,
                rule="10 recipes, 5 held-out pass intervals, positive R2 and at least 80% empirical coverage")
