"""Restrict a strategy's approved ConfigSpace and project compatible historical recipes."""
from copy import deepcopy
import math

import numpy as np
from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter, Constant, FloatHyperparameter, IntegerHyperparameter, OrdinalHyperparameter,
)

from agenticdd.contract import encoded


_TYPES = {"categorical", "ordinal", "constant", "uniform_float", "uniform_int"}


def load_space(serialized):
    if not isinstance(serialized, dict):
        raise ValueError("Expected a serialized ConfigSpace")
    try:
        # Imported configurations are data; custom decoder hooks are not accepted.
        space = ConfigurationSpace.from_serialized_dict(deepcopy(serialized))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"Invalid recipe space: {error}") from error
    validate_subspace(space, space)
    return space


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def _value(hp, value):
    value = _scalar(value)
    if type(value) not in (int, float, str, bool) or (type(value) is float and not math.isfinite(value)):
        raise ValueError(f"Expected a finite scalar value for {hp.name}")
    if isinstance(hp, IntegerHyperparameter):
        legal = type(value) is int
    elif isinstance(hp, FloatHyperparameter):
        legal = type(value) in (float, int)
    else:
        if isinstance(hp, Constant):
            choices = (hp.value,)
        elif isinstance(hp, OrdinalHyperparameter):
            choices = hp.sequence
        elif isinstance(hp, CategoricalHyperparameter):
            choices = hp.choices
        else:
            raise ValueError(f"Unsupported parameter {hp.name}")
        legal = any(encoded(_scalar(c)) == encoded(value) for c in choices)
    if not legal or not hp.legal_value(value):
        raise ValueError(f"Invalid value for recipe parameter {hp.name}")
    return value


def validate_subspace(envelope, active):
    """Prove containment by restricting domains while preserving activation rules."""
    base, subset = envelope.to_serialized_dict(), active.to_serialized_dict()
    domain = {p["name"]: p for p in base["hyperparameters"]}
    for p in base["hyperparameters"]:
        if p["type"] not in _TYPES:
            raise ValueError(f"Unsupported recipe parameter type {p['type']}")
        values = p.get("choices", p.get("sequence", [p.get("value", p.get("default_value"))]))
        for v in values:
            _value(envelope[p["name"]], v)
    for param in subset["hyperparameters"]:
        name = param["name"]
        if name not in domain:
            raise ValueError(f"Parameter {name} is outside the approved recipe space")
        old, kind = domain[name], param["type"]
        if kind == "constant":
            _value(envelope[name], param["value"])
        elif kind != old["type"]:
            raise ValueError(f"Recipe parameter type changed for {name}")
        elif kind in ("uniform_int", "uniform_float"):
            if not old["lower"] <= param["lower"] <= param["upper"] <= old["upper"]:
                raise ValueError(f"Bounds exceed approved domain of {name}")
            if old["log"] != param["log"]:
                raise ValueError(f"Recipe parameter scale changed for {name}")
        elif kind in ("categorical", "ordinal"):
            values = param["choices"] if kind == "categorical" else param["sequence"]
            for v in values:
                _value(envelope[name], v)
            if kind == "ordinal":
                approved_order = [x for x in old["sequence"] if x in values]
                if approved_order != values:
                    raise ValueError(f"Ordinal recipe parameter was reordered: {name}")
    conditions = {encoded(c) for c in base["conditions"] if c["child"] in active}
    if conditions != {encoded(c) for c in subset["conditions"]}:
        raise ValueError("Retained parameters require their approved activation conditions and parents")
    # Conservative when a parameter occurring in a prohibition is removed:
    # retain the original clause or reject the revision.
    if not {encoded(f) for f in base["forbiddens"]} <= {encoded(f) for f in subset["forbiddens"]}:
        raise ValueError("The active space dropped an approved forbidden clause")


def _checked(space, values):
    if not isinstance(values, dict) or set(values) - set(space):
        raise ValueError(f"Recipe must specify only registered parameters in the current ConfigSpace: {sorted(space)}")
    config = Configuration(space, values={k: _value(space[k], v) for k, v in values.items()})
    return {k: _scalar(v) for k, v in config.items()}


def _full(envelope, active, selected):
    selected = _checked(active, selected)
    # ConfigSpace orders parents before children. NaN records an inactive parent,
    # including for nested conjunctions and disjunctions.
    vector = np.full(len(envelope), np.nan)
    values = {}
    for name, hp in envelope.items():
        if all(cond.satisfied_by_vector(vector) for cond in envelope.parent_conditions_of[name]):
            values[name] = selected.get(name, _scalar(hp.default_value))
            vector[envelope.index_of[name]] = hp.to_vector(values[name])
    return _checked(envelope, values)


def canonical_recipe(envelope, active, recipe):
    """Return all effective settings, using approved defaults for removed active fields."""
    validate_subspace(envelope, active)
    return _full(envelope, active, recipe)


def project(envelope, active, full_recipe):
    """Reuse a trial only if replay of its projection produces the same effective settings."""
    validate_subspace(envelope, active)
    try:
        full = _checked(envelope, full_recipe)
        selected = _checked(active, {k: v for k, v in full.items() if k in active})
        if encoded(_full(envelope, active, selected)) == encoded(full):
            return selected
    except ValueError:
        pass
    return None
