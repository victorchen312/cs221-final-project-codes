"""Conditional logistic regression over variable-size parking choice sets."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import LeaveOneGroupOut

from parking_demo import DRIVE_DOLLARS_PER_MINUTE, PREFERENCES

FEATURES = ("price", "walk_minutes", "drive_minutes")


@dataclass
class ChoiceSet:
    driver: str
    preference: str
    values: np.ndarray
    selected: int


def parse_choice_sets(rows):
    groups = defaultdict(list)
    for row in rows:
        driver, trip = row["respondent_id"], row["trip_id"]
        if not driver or not trip:
            raise ValueError("Each candidate needs a driver and trip ID.")
        groups[driver, trip].append(row)
    sets = []
    for (driver, trip), options in groups.items():
        preferences = {row["preference"] for row in options}
        ids = {row["parking_id"] for row in options}
        chosen = [i for i, row in enumerate(options) if row["chosen"] == "1"]
        if (len(options) < 2 or len(ids) != len(options) or "" in ids
                or len(preferences) != 1 or not preferences <= PREFERENCES.keys()
                or len(chosen) != 1 or any(row["chosen"] not in {"0", "1"} for row in options)):
            raise ValueError(f"{driver}/{trip} needs distinct candidates, one choice, and one valid preference.")
        values = np.array([[float(row[key]) for key in FEATURES] for row in options])
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError(f"{driver}/{trip} needs finite, nonnegative features.")
        sets.append(ChoiceSet(driver, preferences.pop(), values, chosen[0]))
    return sets


def fit(sets):
    """Minimize regularized negative log likelihood for exactly one choice per trip."""
    weights = {}
    for preference in PREFERENCES:
        matching = [s for s in sets if s.preference == preference]
        if not matching:
            raise ValueError(f"No training choice sets for {preference}.")
        width = max(len(s.values) for s in matching)
        values = np.zeros((len(matching), width, len(FEATURES)))
        mask = np.zeros(values.shape[:2], dtype=bool)
        chosen = np.array([s.selected for s in matching])
        for i, choice in enumerate(matching):
            values[i, :len(choice.values)] = choice.values
            mask[i, :len(choice.values)] = True
        indices = np.arange(len(matching))
        # Center each feature within the trip. This leaves probabilities unchanged.
        values -= values[indices, chosen][:, None, :]
        scale = np.array([10.0, 10.0, 10.0])
        values /= scale

        def objective(coefficients):
            utility = np.where(mask, values @ coefficients, -np.inf)
            normalizer = logsumexp(utility, axis=1)
            probability = np.exp(utility - normalizer[:, None])
            loss = normalizer.sum() + 0.5 * (coefficients @ coefficients)
            gradient = np.einsum("ij,ijk->k", probability, values) + coefficients
            return loss, gradient

        result = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B")
        if not result.success:
            raise ValueError(f"Could not fit preferences for {preference}: {result.message}")
        weights[preference] = result.x / scale
    return weights


def evaluate(sets):
    groups = [s.driver for s in sets]
    if len(set(groups)) < 2:
        raise ValueError("Need at least two drivers for held-out validation.")
    correct = baseline = 0
    for train, test in LeaveOneGroupOut().split(sets, groups=groups):
        weights = fit([sets[i] for i in train])
        for i in test:
            choice = sets[i]
            heuristic = np.array([1, PREFERENCES[choice.preference], DRIVE_DOLLARS_PER_MINUTE])
            correct += int(np.argmax(choice.values @ weights[choice.preference]) == choice.selected)
            baseline += int(np.argmin(choice.values @ heuristic) == choice.selected)
    return fit(sets), correct, baseline
