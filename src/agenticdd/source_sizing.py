"""Price independent optimizer roots using a retained, paid pilot."""
import math

from agenticdd.contract import integer, keys


def allocation(spec):
    keys(spec, {"pilot_roots", "max_train", "wall_seconds", "cpu_threads", "cpu_seconds",
                "gpu_count", "gpu_seconds"})
    for field in ("pilot_roots", "max_train", "cpu_threads"):
        integer(spec[field], field, 1)
    integer(spec["gpu_count"], "gpu_count", 0)
    for field in ("wall_seconds", "cpu_seconds", "gpu_seconds"):
        value = spec[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid source {field}")
    if bool(spec["gpu_count"]) != bool(spec["gpu_seconds"]):
        raise ValueError("Source GPU count and GPU-seconds must agree")
    seconds = min(spec["wall_seconds"], spec["cpu_seconds"] / spec["cpu_threads"])
    if spec["gpu_count"]:
        seconds = min(seconds, spec["gpu_seconds"] / spec["gpu_count"])
    if seconds <= 0:
        raise ValueError("Source allocation must have positive wall and CPU time")
    return seconds


def choose(plan, *, attempted_roots, distinct_roots, elapsed_seconds):
    spec = plan["sizing"]
    seconds = allocation(spec)
    if not elapsed_seconds > 0 or not 0 <= distinct_roots <= attempted_roots or attempted_roots < 1:
        raise ValueError("Invalid source pilot measurements")
    evals = plan["evaluations_per_root"]
    seconds_per_root = elapsed_seconds / attempted_roots
    distinct_rate = distinct_roots / attempted_roots
    affordable = min(plan["max_evaluations"] // evals, int(seconds / seconds_per_root))
    distinct_capacity = int(affordable * distinct_rate)
    if distinct_capacity < plan["reference"] + plan["train"]:
        raise ValueError("Measured source allocation cannot support the minimum diverse train and reference corpus")
    return dict(pilot_roots=attempted_roots, pilot_evaluations=attempted_roots * evals,
                pilot_unique=distinct_roots, pilot_elapsed_seconds=elapsed_seconds,
                allocated_wall_seconds=seconds, seconds_per_root=seconds_per_root,
                distinct_fraction=distinct_rate,
                selected_train=max(plan["train"], min(spec["max_train"], distinct_capacity - plan["reference"])))
