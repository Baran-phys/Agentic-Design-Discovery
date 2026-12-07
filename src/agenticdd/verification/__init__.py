"""Independent public verification dispatch; standard library only."""
from agenticdd.verification.common import VerificationBudget, VerificationLimit, digest, load_candidate, verifier_hash
from agenticdd.verification.instances import get_instance, list_instances


def verify(problem_id, candidate, *, wall_seconds=30.0, max_denominator_bits=100000):
    result = {"problem_id": problem_id, "verifier_hash": verifier_hash(), "valid": False,
              "status": "rejected", "conclusive": True, "reasons": []}
    try:
        budget = VerificationBudget(wall_seconds, max_denominator_bits)
    except (ValueError, TypeError, OverflowError) as exc:
        return dict(result, conclusive=False, status="verification_unavailable", reasons=[str(exc)])
    try:
        try:
            instance = get_instance(problem_id)
        except ValueError as exc:
            result.update({"status": "verification_unavailable", "valid": False,
                           "conclusive": False, "reasons": [str(exc)]})
            result.update(budget.report())
            return result
        if instance["family"] == "determinant":
            budget.progress.update({"coefficients_checked": 0, "total_coefficients": instance["n"] ** instance["n"]})
        else:
            budget.progress["constraints_checked"] = 0
        budget.check()
        result["instance_hash"] = digest(instance)
        value = load_candidate(candidate)
        budget.check()
        result["candidate_hash"] = digest(value)
        if value.get("problem_id") != problem_id:
            raise ValueError("certificate problem_id differs from authoritative task")
        if instance["family"] == "determinant":
            from agenticdd.verification.determinant import check_determinant
            checked = check_determinant(instance, value, budget=budget)
        elif instance["family"] == "sphere_packing":
            from agenticdd.verification.packing import check_packing
            checked = check_packing(instance, value, budget=budget)
        else:
            raise ValueError("unsupported verifier family")
        result.update(checked)
    except VerificationLimit as exc:
        result.update({"valid": False, "status": "verification_incomplete", "conclusive": False, "reasons": [str(exc)]})
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        result["reasons"] = [str(exc)]
    result.update(budget.report())
    return result


__all__ = ["verify", "get_instance", "list_instances"]
