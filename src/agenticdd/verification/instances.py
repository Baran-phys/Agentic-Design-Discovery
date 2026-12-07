"""Authoritative benchmark targets. Candidate files cannot redefine them."""
import copy

_INSTANCES = {}
for _n, _rank in ((2, 2), (3, 5), (4, 12), (4, 15), (5, 51), (5, 52)):
    _id = "determinant-%d-q-rank-at-most-%d-v1" % (_n, _rank)
    _INSTANCES[_id] = {"problem_id": _id, "family": "determinant", "n": _n,
                       "rank_cap": _rank, "field": "Q", "coefficient_convention": "row-assigned-permutation-sign"}

_INSTANCES["packing-cube13-v1"] = {
    "problem_id": "packing-cube13-v1", "family": "sphere_packing", "field": "Q",
    "count": 13, "box": ["7/5", "7/5", "7/5"], "obstacles": [],
}
_INSTANCES["packing-obstacle13-v1"] = {
    "problem_id": "packing-obstacle13-v1", "family": "sphere_packing", "field": "Q",
    "count": 13, "box": ["1", "6/5", "7/5"],
    "obstacles": [{"center": ["1/2", "3/5", "7/10"], "radius": "1/10"}],
}
_INSTANCES["packing-square4-v1"] = {
    "problem_id": "packing-square4-v1", "family": "sphere_packing", "field": "Q",
    "count": 4, "box": ["1", "1"], "obstacles": [],
}
_INSTANCES["packing-square10-v1"] = {
    "problem_id": "packing-square10-v1", "family": "sphere_packing", "field": "Q",
    "count": 10, "box": ["1", "1"], "obstacles": [],
}

# Separate benchmark identities: the historical cube13 side length is 7/5.
# Candidate data never supplies or overrides these authoritative dimensions.
for _count in (18, 20, 32, 55, 83, 191):
    _id = "packing-unit-cube%d-v1" % _count
    _INSTANCES[_id] = {
        "problem_id": _id, "family": "sphere_packing", "field": "Q",
        "count": _count, "box": ["1", "1", "1"], "obstacles": [],
    }


def get_instance(problem_id):
    if problem_id not in _INSTANCES:
        raise ValueError("unknown authoritative problem_id: %s" % problem_id)
    return copy.deepcopy(_INSTANCES[problem_id])


def list_instances():
    return [get_instance(key) for key in sorted(_INSTANCES)]

