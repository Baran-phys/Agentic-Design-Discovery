"""Sets of floors for development campaigns.

The registered floors (floors.json) are the ones a signed campaign runs under.
An unsigned development campaign may replace some of them, either by a named set
shipped with the package (``tutorial``) or by a file of the same shape. Only the
values named in the set change; a name that is not a registered floor is refused.
"""
import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).parent
NAMED = {"tutorial": "floors.tutorial.json"}
COMPONENTS = ("budget", "pilot", "data_nevergrad", "marvin_designs", "flow_model", "fit",
              "sampling", "capture", "flowttd", "smac3", "marvin_llm")


def registered():
    return json.loads((ROOT / "floors.json").read_bytes())


def named(name):
    if name not in NAMED:
        raise ValueError(f"unknown set of floors: {name!r}; known sets: {sorted(NAMED)}")
    return json.loads((ROOT / NAMED[name]).read_bytes())


def _same_kind(old, new):
    number = (int, float)
    if isinstance(old, bool) or isinstance(new, bool):
        return type(old) is type(new)
    if isinstance(old, number):
        return isinstance(new, number)
    return type(old) is type(new)


def _merge(target, values, path):
    for key, value in values.items():
        if key.startswith("_"):
            continue  # notes for the reader
        if key not in target:
            raise ValueError(f"unknown floor: {path}.{key}")
        if not _same_kind(target[key], value):
            raise ValueError(f"floor {path}.{key} must be of the same kind as the registered value {target[key]!r}")
        if isinstance(value, dict):
            _merge(target[key], value, f"{path}.{key}")
        else:
            target[key] = value


def overlay(floors, overrides, label="custom"):
    """The registered floors with the named values replaced."""
    if not isinstance(overrides, dict):
        raise ValueError("a set of floors is an object of components")
    result = deepcopy(floors)
    for component, values in overrides.items():
        if component.startswith("_"):
            continue
        if component not in COMPONENTS or component not in result:
            raise ValueError(f"unknown floor component: {component}; components: {list(COMPONENTS)}")
        if not isinstance(values, dict):
            raise ValueError(f"floor component {component} must be an object")
        _merge(result[component], values, component)
    result["status"] = f"Development floors ({label}); these are not the registered floors"
    return result


def resolve(choice):
    """(overrides, label) for a name or for an object read from the user's file."""
    if isinstance(choice, str):
        return named(choice), choice
    return choice, "custom"
