"""Contract-versioned representation for the built-in sign matrix adapter."""
import numpy as np

from agenticdd.problems import SignDeterminant


class _CategoricalSigns:
    categorical_codec_version = "row-major-signs-v1"

    def __init__(self, task):
        self.task = task
        self.categorical_sizes = (2,) * (task.order ** 2)

    def __getattr__(self, name):
        return getattr(self.task, name)

    def categorical_tokens(self, raw):
        # The registered prior is symmetric continuous noise. Its sign is a fair bit.
        array = np.asarray(raw)
        if array.shape != self.task.shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError("Invalid sign-matrix raw action")
        return (array.ravel() >= 0).astype(int).tolist()

    def categorical_raw(self, tokens):
        values = list(tokens)
        if len(values) != len(self.categorical_sizes) or any(type(x) is not int or x not in (0, 1) for x in values):
            raise ValueError("Expected one binary token per matrix entry")
        return (2 * np.asarray(values).reshape(self.task.shape) - 1).tolist()


def policy_task(contract, task):
    if (contract.get("discovery_protocol") in (2, 3) and isinstance(task, SignDeterminant)
            and not getattr(task, "categorical_sizes", None)):
        return _CategoricalSigns(task)
    return task


def bind_runtime(contract, task, policy):
    task = policy_task(contract, task)
    bind = getattr(policy, "bind_task", None)
    return task, bind(task) if bind is not None else policy
