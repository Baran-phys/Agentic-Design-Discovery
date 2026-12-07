"""Mathematician-owned experiment definition and finite Marvin action space."""

import hashlib
import json
import math
from fractions import Fraction

ARMS = ("nft", "frozen", "shuffled", "zero_gradient")
CLOSED_CAPTURE_PHASES = ("capture_failed", "capture_saturated", "capture_inconclusive")
COSTS = {"repair_verify", "verify", "sample_step", "fit_update", "nft_update"}
FIT = {"updates", "batch_size", "width", "depth", "lr"}
SEARCH = {"radius", "groups", "group_size", "iterations", "lr", "nft_beta", "nft_reference_coefficient"}


READABLE_ARMS = (*ARMS, 'refit_only')
REFIT_ARMS = ('nft', 'shuffled', 'refit_only')


def campaign_arms(contract):
    if 'target' in contract.get('terminal_utility', {}):
        return ('nft', *contract.get('comparison_arms', ()))
    return ARMS


def capture_recovery_pending(state):
    return state.get("phase") in (*CLOSED_CAPTURE_PHASES, "awaiting_budget_review") or bool(state.get("capture_recovery"))


def recovery_training_arm(state):
    """Identify the arm whose supervised field the recovery recipe changes."""
    from agenticdd.success import designated_arm

    arm = designated_arm(state["contract"])
    if (state["iterations"] or state["contract"].get("discovery_protocol") == 3) and arm not in REFIT_ARMS:
        # The frozen comparator retains its post-search checkpoint.
        return "nft"
    return arm


def numerical_budget(state):
    """Keep operator grants separate from the original, possibly signed contract."""
    return state["contract"]["budget"] + sum(
        decision["additional_units"] for decision in state.get("budget_decisions", [])
    )


def reward_mode(contract):
    default = "verified_score"
    spec = contract.get("terminal_utility", {})
    if "target" in spec and spec["kind"] == "new_classes":
        default = "qualifying_new_class"
    return contract.get("discovery_reward", default)


def encoded(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def seed_for(contract, *parts):
    return int(digest([contract.get("seed", 0), *parts])[:15], 16)


def integer(value, name, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"Invalid integer {name}")


def score_value(value):
    if type(value) is int:
        return value
    if isinstance(value, str):
        try:
            rational = Fraction(value)
        except (ValueError, ZeroDivisionError):
            pass
        else:
            if str(rational) == value:
                return rational
    raise ValueError("A verified score must be an integer or canonical exact rational string")


def number(value, name, low, high, *, strict=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not low <= value <= high
        or (strict and value == low)
    ):
        raise ValueError(f"Invalid number {name}")


def keys(obj, required, optional=()):
    if not isinstance(obj, dict) or not required <= obj.keys() <= required.union(optional):
        raise ValueError(f"Expected fields {sorted(required)} and optional {sorted(optional)}")


def validate(contract, task):
    strings = {"version", "objective", "verifier", "equivalence", "hard_constraints"}
    counts = {"budget", "baseline_trials", "cheap_trials", "capture_trials"}
    keys(
        contract,
        strings
        | counts
        | {
            "task",
            "repair",
            "constraints",
            "known_bounds",
            "quality_bar",
            "capture_score",
            "invalid_reward",
            "source_tolerance",
            "costs",
        },
        {"seed", "constraint_options", "promotion_score", "source_cost", "source_receipt_hash", "source_data_hash",
         "discovery_reward", "terminal_utility", "research", "source_plan", "comparison_arms", "local_actions", "sibling_shuffle_benchmark",
         "discovery_protocol", "capture_policy", "fit_validation"},
    )
    if "discovery_protocol" in contract and (type(contract["discovery_protocol"]) is not int or contract["discovery_protocol"] not in (2, 3)):
        raise ValueError("Unknown discovery_protocol version")
    protocol = contract.get("discovery_protocol", 1)
    if "fit_validation" in contract and protocol != 3:
        raise ValueError("fit_validation requires discovery_protocol 3")
    if protocol >= 2 or "capture_policy" in contract:
        from agenticdd.capture_statistics import validate_spec
        if contract.get("terminal_utility", {}).get("kind") not in ("best_score", "first_witness", "new_classes"):
            raise ValueError("A distributional capture requires a terminal_utility kind")
        if protocol == 3:
            from agenticdd import training_validation
            if "target" not in contract["terminal_utility"]:
                raise ValueError("Protocol 3 requires a terminal target")
            training_validation.validate_spec(contract.get("fit_validation", {}))
            validate_spec(contract.get("capture_policy", {}), protocol=3, kind=contract["terminal_utility"]["kind"],
                          invalid_reward=contract["invalid_reward"])
        else:
            validate_spec(contract.get("capture_policy", {}))
    benchmark = contract.get("sibling_shuffle_benchmark", False)
    if type(benchmark) is not bool:
        raise ValueError("The sibling shuffle benchmark option must be a boolean")
    if benchmark:
        endpoint = contract.get("terminal_utility", {})
        if "target" not in endpoint or endpoint.get("arm") != "nft" or contract.get("comparison_arms"):
            raise ValueError("The sibling shuffle benchmark requires a single targeted NFT arm")
    if 'comparison_arms' in contract or 'source_plan' in contract:
        if 'target' not in contract.get('terminal_utility', {}):
            raise ValueError('Comparator selection requires a contract-defined success target')
        controls = contract.get('comparison_arms', [])
        if (not isinstance(controls, list) or any(x not in ('frozen', 'shuffled', 'refit_only') for x in controls)
                or len(set(controls)) != len(controls)):
            raise ValueError('Choose distinct controls from frozen, shuffled and refit_only')
        if 'source_plan' in contract:
            from agenticdd.simulators import source_parameters
            source_parameters(contract, task)
    if ('target' in contract.get('terminal_utility', {})
            and contract['terminal_utility'].get('arm') not in campaign_arms(contract)):
        raise ValueError('The designated utility arm must be active in the campaign')
    if contract.get("discovery_reward", "verified_score") not in ("verified_score", "qualifying_new_class"):
        raise ValueError("Choose verified_score or qualifying_new_class as the discovery reward")
    if any(not isinstance(contract[k], str) or not contract[k].strip() for k in strings):
        raise ValueError("Specify the contract version, objective, verifier, constraints and equivalence")
    if any(not isinstance(contract[k], dict) for k in ("task", "repair", "constraints", "known_bounds")):
        raise ValueError("Invalid problem, repair, constraint or bounds specification")
    from agenticdd.problems import task_specification

    if digest(task_specification(task)) != digest(contract["task"]):
        raise ValueError("Adapter specification differs from the contracted task")
    if (contract["task"]["name"], contract["verifier"], contract["equivalence"]) != (
        task.name,
        task.verifier,
        task.equivalence,
    ):
        raise ValueError("Contract does not identify this registered problem, verifier and equivalence")
    for k in counts:
        integer(contract[k], k, 1)
    failure, capture, bar = (
        score_value(contract[k]) for k in ("invalid_reward", "capture_score", "quality_bar")
    )
    if not failure < capture <= bar or contract["cheap_trials"] > contract["baseline_trials"]:
        raise ValueError("Inconsistent quality thresholds or cheap-baseline horizon")
    number(contract["source_tolerance"], "source_tolerance", 0, 1)
    integer(contract.get("seed", 0), "seed", 0)
    integer(contract.get("source_cost", 0), "source_cost", 0)
    if "source_receipt_hash" in contract or "source_data_hash" in contract:
        for field in ("source_receipt_hash", "source_data_hash"):
            value = contract.get(field)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Expected a SHA-256 digest for {field}")
    keys(contract["costs"], COSTS)
    for k in COSTS:
        integer(contract["costs"][k], k, 1)
    promote = contract.get("promotion_score", contract["quality_bar"])
    if not capture <= score_value(promote) <= bar:
        raise ValueError("Promotion score must be between capture and discovery quality")
    if "constraint_options" in contract:
        options = contract["constraint_options"]
        if not isinstance(options, list) or contract["constraints"] not in options:
            raise ValueError("List every authorized constraint option, including the default")
        for option in options:
            task.validate(contract["repair"], option)
    task.validate(contract["repair"], contract["constraints"])
    from agenticdd import local_actions
    local_actions.validate(contract, task)
    from agenticdd import campaign_objective
    campaign_objective.validate(contract)
    if "research" in contract:
        from agenticdd import development
        development.validate(contract, task)
    encoded(contract)


def validate_action(action, settings):
    if action in ("baseline", "stop", "recover"):
        keys(settings, set())
    elif action in ("fit", "refit"):
        keys(settings, FIT, {"heads"})
        for k in ("updates", "batch_size", "width", "depth"):
            integer(settings[k], k, 1)
        for k, upper in {
            "updates": 10**7,
            "batch_size": 65536,
            "width": 2048,
            "depth": 24,
            "heads": 64,
        }.items():
            if k in settings:
                integer(settings[k], k, 1)
                if settings[k] > upper:
                    raise ValueError(f"{k} exceeds the numerical backend limit")
        number(settings["lr"], "lr", 0, 1, strict=True)
    elif action == "capture":
        keys(settings, {"sampler", "steps"}, {"constraints"})
        if "constraints" in settings and (
            settings["sampler"] != "pcfm" or not isinstance(settings["constraints"], dict)
        ):
            raise ValueError("Constraint selection requires Euler PCFM")
        integer(settings["steps"], "steps", 1)
        if settings["steps"] > 4096:
            raise ValueError("At most 4096 integration steps are supported")
        if settings["sampler"] not in ("midpoint", "pcfm", "categorical"):
            raise ValueError("Choose midpoint, pcfm or categorical")
    elif action == "search":
        keys(settings, SEARCH, {"local_action", "learn", "shuffle_labels"})
        if "shuffle_labels" in settings and type(settings["shuffle_labels"]) is not bool:
            raise ValueError("The shuffle_labels option must be a boolean")
        if "learn" in settings and type(settings["learn"]) is not bool:
            raise ValueError("The search learn option must be a boolean")
        if "local_action" in settings and not isinstance(settings["local_action"], str):
            raise ValueError("Expected the name of a signed local action")
        for k in ("groups", "iterations", "group_size"):
            integer(settings[k], k, 2 if k == "group_size" else 1)
        number(settings["radius"], "radius", 0, 1, strict=True)
        number(settings["lr"], "lr", 0, 1, strict=True)
        number(settings["nft_beta"], "nft_beta", 0, float("inf"), strict=True)
        number(settings["nft_reference_coefficient"], "nft_reference_coefficient", 0, float("inf"))
    else:
        raise ValueError("Unknown discovery action")
