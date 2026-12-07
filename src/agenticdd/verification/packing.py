"""Independent rational sphere feasibility checker; no geometric optimizer."""
from agenticdd.verification.common import VerificationBudget, parse_rational

SCHEMA_VERSION = "agenticdd.packing-certificate.v1"


def check_packing(instance, candidate, *, budget=None):
    budget = budget if budget is not None else VerificationBudget()
    budget.progress["constraints_checked"] = 0
    if candidate.get("schema_version") != SCHEMA_VERSION or candidate.get("field") != "Q":
        raise ValueError("expected a rational packing certificate")
    box = [parse_rational(v) for v in instance["box"]]
    dimension = len(box)
    raw = candidate.get("centers")
    if not isinstance(raw, list) or len(raw) != instance["count"]:
        raise ValueError("wrong number of ball centers")
    centers = []
    for center in raw:
        budget.check()
        if not isinstance(center, list) or len(center) != dimension:
            raise ValueError("wrong center dimension")
        centers.append([parse_rational(v) for v in center])
    radius = parse_rational(candidate.get("radius"))
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    obstacles = [([parse_rational(v) for v in obstacle["center"]], parse_rational(obstacle["radius"]))
                 for obstacle in instance.get("obstacles", [])]
    # A conservative bound covers any squared-distance comparison and its RHS.
    denominator_bits = 2 * (sum(v.denominator.bit_length() for center in centers for v in center)
                            + radius.denominator.bit_length()
                            + sum(v.denominator.bit_length() for v in box)
                            + sum(v.denominator.bit_length() for center, r in obstacles for v in center + [r]))
    budget.check_denominator_bits(denominator_bits)
    checks = 0
    for i, center in enumerate(centers):
        for axis, length in enumerate(box):
            budget.check()
            checks += 1
            budget.progress["constraints_checked"] = checks
            if not radius <= center[axis] <= length - radius:
                raise ValueError("wall clearance violated at center %d axis %d" % (i, axis))
        for j in range(i):
            budget.check()
            checks += 1
            budget.progress["constraints_checked"] = checks
            if sum((a - b) ** 2 for a, b in zip(center, centers[j])) < 4 * radius ** 2:
                raise ValueError("ball overlap at pair %d,%d" % (j, i))
        for c, r in obstacles:
            budget.check()
            checks += 1
            budget.progress["constraints_checked"] = checks
            if sum((a - b) ** 2 for a, b in zip(center, c)) < (radius + r) ** 2:
                raise ValueError("obstacle clearance violated at center %d" % i)
    budget.check()
    return {"valid": True, "status": "exact_feasibility_verified", "reasons": [],
            "radius": str(radius), "objective": float(radius), "constraints_checked": checks,
            "conclusion": "the supplied rational packing is feasible; optimality is not established"}
