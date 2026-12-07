"""Independent all-coefficient determinant identity checker (stdlib only)."""
from fractions import Fraction
from itertools import product
from agenticdd.verification.common import VerificationBudget, parse_rational

SCHEMA_VERSION = "agenticdd.tensor-certificate.v1"


def check_determinant(instance, candidate, *, budget=None):
    budget = budget if budget is not None else VerificationBudget()
    if candidate.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported determinant certificate schema")
    if candidate.get("field") != "Q":
        raise ValueError("this verifier accepts exact rational factors only")
    n, cap = instance["n"], instance["rank_cap"]
    budget.progress.update({"coefficients_checked": 0, "total_coefficients": n ** n})
    factors = candidate.get("factors")
    if not isinstance(factors, list) or not factors:
        raise ValueError("factors must be a nonempty list of rank-one summands")
    if len(factors) > cap:
        raise ValueError("rank cap exceeded: %d summands > %d" % (len(factors), cap))
    parsed = []
    denominator_bits = 0
    for term in factors:
        budget.check()
        if not isinstance(term, list) or len(term) != n:
            raise ValueError("each term needs exactly n row-assigned factors")
        row_factors = []
        for row in term:
            if not isinstance(row, list) or len(row) != n:
                raise ValueError("each factor must have n coordinates")
            parsed_row = []
            for value in row:
                budget.check()
                parsed_row.append(parse_rational(value))
            row_factors.append(parsed_row)
            # Every coefficient chooses one coordinate from this mode. Products
            # add denominator bit bounds, as does the worst-case common
            # denominator for summing terms. Reduction can only improve it.
            denominator_bits += max(value.denominator.bit_length() for value in parsed_row)
            budget.check_denominator_bits(denominator_bits)
        parsed.append(row_factors)
    checked = 0
    for indices in product(range(n), repeat=n):
        budget.check()
        coefficient = Fraction(0)
        for term in parsed:
            budget.check()
            term_coefficient = Fraction(1)
            for row, column in enumerate(indices):
                budget.check()
                term_coefficient *= term[row][column]
                if term_coefficient == 0:
                    break
            coefficient += term_coefficient
            budget.check()
        if len(set(indices)) != n:
            target = 0
        else:
            inversions = sum(indices[i] > indices[j] for i in range(n) for j in range(i + 1, n))
            target = -1 if inversions % 2 else 1
        checked += 1
        budget.progress["coefficients_checked"] = checked
        if coefficient != target:
            return {"valid": False, "status": "rejected", "reasons": ["coefficient mismatch"],
                    "coefficients_checked": checked, "total_coefficients": n ** n,
                    "first_mismatch": {"indices": list(indices), "actual": str(coefficient), "expected": str(target)},
                    "summands": len(parsed)}
    return {"valid": True, "status": "exact_identity_verified", "reasons": [],
            "coefficients_checked": checked, "total_coefficients": n ** n, "summands": len(parsed),
            "conclusion": "ordinary tensor rank is at most %d over Q, hence also R and C" % len(parsed)}
