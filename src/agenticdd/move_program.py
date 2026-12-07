"""A bounded interpreter for parallel scalar edits to a decoded problem object.

A program has no names beyond its two input objects, no calls into Python or
the adapter, and no loops. Read paths always address the original inputs. One
work unit is one expression node, assignment, or JSON path step. Copying the
host-supplied candidate for the output is common to every program. Integers
have at most 128 bits; finite floating point coordinates are also supported.
"""

import math
import operator
import random


_ARITHMETIC = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "mod": operator.mod}
_MAX_WORK = 8192
_MAX_DEPTH = 24
_MAX_EDITS = 128
_MAX_OBJECT_NODES = 262144


class MoveError(ValueError):
    """A rejected computation, with the work performed before rejection."""

    def __init__(self, message, work=0):
        super().__init__(message)
        self.work = work


def _number(value):
    return ((type(value) is int and value.bit_length() <= 128)
            or (type(value) is float and math.isfinite(value)))


def _check_path(path):
    if type(path) is not list or not 1 <= len(path) <= 16:
        raise MoveError("an edit or read path needs 1 to 16 components")
    for key in path:
        if type(key) is str and 0 < len(key) <= 128:
            continue
        if type(key) is int and 0 <= key < 2**31:
            continue
        raise MoveError("path components must be short keys or nonnegative indices")


def _copy_object(obj):
    """Make a bounded JSON tree with the same semantics before and after replay."""
    nodes = 0

    def copy_node(value, depth):
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_OBJECT_NODES or depth > 64:
            raise MoveError("decoded object exceeds the move interpreter's size or depth limit")
        if type(value) is list:
            return [copy_node(item, depth + 1) for item in value]
        if type(value) is dict:
            result = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise MoveError("a decoded JSON object requires string keys")
                result[key] = copy_node(item, depth + 1)
            return result
        if value is None or type(value) in (str, bool, int) or (type(value) is float and math.isfinite(value)):
            return value
        raise MoveError("a decoded object must be finite JSON data")

    return copy_node(obj, 0)


def work_bound(program):
    """Validate a JSON program and quote its maximum number of VM work units."""
    if type(program) is not dict or program.keys() != {"edits"}:
        raise MoveError("a move program must contain exactly an edits array")
    edits = program["edits"]
    if type(edits) is not list or len(edits) > _MAX_EDITS:
        raise MoveError("a move program may contain at most 128 scalar assignments")
    bound = 0

    def charge(units):
        nonlocal bound
        bound += units
        if bound > _MAX_WORK:
            raise MoveError("move program exceeds its maximum work")

    def expression(node, depth):
        charge(1)
        if depth > _MAX_DEPTH:
            raise MoveError("move expression is too deeply nested")
        if _number(node):
            return
        if (type(node) is not list or not 2 <= len(node) <= 18
                or type(node[0]) is not str or len(node[0]) > 9):
            raise MoveError("expected a bounded numeric expression")
        op = node[0]
        if op == "get" and type(node[1]) is str and node[1] in ("parent", "candidate"):
            _check_path(node[2:])
            charge(len(node) - 2)
        elif op == "randbelow" and len(node) == 2 and type(node[1]) is int and 1 <= node[1] <= 2**31:
            return
        elif op in _ARITHMETIC and len(node) == 3:
            expression(node[1], depth + 1)
            expression(node[2], depth + 1)
        else:
            raise MoveError("unknown move operator or invalid operands")

    paths = set()
    for edit in edits:
        if type(edit) is not dict or edit.keys() != {"path", "value"}:
            raise MoveError("each edit must contain exactly path and value")
        path = edit["path"]
        _check_path(path)
        token = tuple(path)
        if token in paths:
            raise MoveError("duplicate assignment path")
        paths.add(token)
        charge(1 + len(path))
        expression(edit["value"], 0)
    if any(path[:i] in paths for path in paths for i in range(1, len(path))):
        raise MoveError("assignment paths may not overlap")
    return bound


def apply(program, parent, candidate, seed):
    """Return one edited object and actual VM work, or raise a metered MoveError."""
    work_bound(program)
    if type(seed) is not int or seed < 0 or seed.bit_length() > 128:
        raise MoveError("the proposal seed must be a nonnegative integer of at most 128 bits")
    rng = random.Random(seed)
    work = 0
    inputs = {"parent": parent, "candidate": candidate}

    def child(container, key):
        nonlocal work
        work += 1
        if type(container) is dict and type(key) is str and key in container:
            return container[key]
        if type(container) is list and type(key) is int and key < len(container):
            return container[key]
        raise MoveError("path does not exist in this object", work)

    def check_number(value):
        if not _number(value):
            raise MoveError("expected a finite scalar within the numeric limits", work)
        return value

    def evaluate(node):
        nonlocal work
        work += 1
        if type(node) is not list:
            return node
        op = node[0]
        if op == "get":
            value = inputs[node[1]]
            for key in node[2:]:
                value = child(value, key)
            return check_number(value)
        if op == "randbelow":
            # Fixed work even for a non-power-of-two bound. Multiplication and
            # truncation introduce a probability error smaller than 2**-64.
            return (rng.getrandbits(64) * node[1]) >> 64
        left, right = evaluate(node[1]), evaluate(node[2])
        if op == "mod" and (type(left) is not int or type(right) is not int or right <= 0):
            raise MoveError("mod requires an integer and a positive integer modulus", work)
        return check_number(_ARITHMETIC[op](left, right))

    output = _copy_object(candidate)
    for edit in program["edits"]:
        work += 1
        value = evaluate(edit["value"])
        container = output
        path = edit["path"]
        for key in path[:-1]:
            container = child(container, key)
        check_number(child(container, path[-1]))
        container[path[-1]] = value
    return output, work
