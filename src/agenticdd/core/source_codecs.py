"""A reversible change of coordinates for ordered discrete problem adapters."""

from numbers import Integral

from agenticdd.contract import digest


class _SetRepresentation:
    symmetry = "set"

    def __init__(self, base):
        self._implementation = base
        self.codecs = {
            k: v
            for k, v in getattr(base, "codecs", {}).items()
            if k != "adjacent-differences-v1"
        }

    def __getattr__(self, key):
        return getattr(self._implementation, key)


def declared_geometry(spec):
    declarations = {
        spec[key] for key in ("kind", "type", "name") if isinstance(spec.get(key), str)
    } & {"set", "sequence", "ordered"}
    if "sequence" in declarations:
        declarations.discard("ordered")
    if len(declarations) > 1:
        raise ValueError(
            "conflicting signed set and ordered/sequence design declarations"
        )
    return next(iter(declarations), None)


def bind_geometry(task, spec):
    """Bind policy symmetry consistently for calibration, training and checkpoint replay."""
    kind = declared_geometry(spec)
    if kind in ("ordered", "sequence") and task.symmetry == "set":
        raise ValueError(f"signed {kind} design conflicts with adapter set symmetry")
    if kind == "set" or task.symmetry == "set":
        if task.symmetry not in ("set", "ordered"):
            raise ValueError(
                f"signed set design conflicts with adapter symmetry {task.symmetry!r}"
            )
        sizes = getattr(task, "categorical_sizes", None)
        if sizes is not None and len(set(sizes)) != 1:
            raise ValueError(
                "a categorical set requires equal alphabet sizes on all exchangeable sites"
            )
        if task.symmetry != "set":
            return _SetRepresentation(task)
    return task


def encoding_reference(rows):
    """Keep the same mathematical witnesses across changes of data or encoding."""
    by_key = {r["key"]: r["object"] for r in rows}
    keys = sorted(by_key, key=digest)[:128]
    return [{"key": k, "object": by_key[k]} for k in keys]


def categorical_signature(task, reference):
    """A changed site partition witnesses a change beyond token or site renaming.

    On the frozen objects, replace each site's token values by their order of
    first occurrence. Ignore constant padding, repeated copies of a site and
    site order. Absence of a witness supplies no evidence of a material change.
    """
    sizes = getattr(task, "categorical_sizes", None)
    if not sizes or len(reference) < 2:
        return None
    partitions = [[] for _ in sizes]
    labels = [{} for _ in sizes]
    for row in reference:
        tokens = task.categorical_tokens(task.encode(row["object"]))
        if len(tokens) != len(sizes):
            raise ValueError("codec returned the wrong number of sites")
        for token, size, seen, column in zip(tokens, sizes, labels, partitions):
            if (
                not isinstance(token, Integral)
                or isinstance(token, bool)
                or not 0 <= token < size
            ):
                raise ValueError(
                    "codec returned a token outside its registered alphabet"
                )
            column.append(seen.setdefault(int(token), len(seen)))
    varying = {
        digest(column) for column, seen in zip(partitions, labels) if len(seen) > 1
    }
    return digest(sorted(varying)) if varying else None


class _WithCodecs:
    def __init__(self, base):
        self.base = base
        self.codecs = {
            **getattr(base, "codecs", {}),
            "adjacent-differences-v1": AdjacentDifferences,
        }

    def __getattr__(self, name):
        return getattr(self.base, name)


def with_codecs(task):
    """Retain wheel-supplied codecs. Coupling adjacent labels requires ordered sites."""
    sizes = getattr(task, "categorical_sizes", ())
    if (
        getattr(task, "symmetry", "ordered") != "ordered"
        or len(sizes) < 2
        or not callable(getattr(task, "categorical_raw", None))
        or not callable(getattr(task, "categorical_tokens", None))
        or "adjacent-differences-v1" in getattr(task, "codecs", {})
    ):
        return task
    return _WithCodecs(task)


class AdjacentDifferences:
    """Replace each label after the first by its difference from its left neighbour.

    Taking the difference modulo the current site's alphabet size is invertible
    even when neighbouring sites have unequal alphabet sizes. A site change now
    affects both its own encoding and the next site's encoding.
    """

    categorical_codec_version = "adjacent-differences-v1"
    categorical_source = None  # The source declaration belongs to the native encoding.

    def __init__(self, base):
        self.base = base

    def __getattr__(self, key):
        return getattr(self.base, key)

    def from_native_raw(self, raw):
        labels = self.base.categorical_tokens(raw)
        differences = [labels[0]]
        for site in range(1, len(labels)):
            differences.append(
                (labels[site] - labels[site - 1]) % self.categorical_sizes[site]
            )
        return self.base.categorical_raw(differences)

    def native_raw(self, raw):
        differences = self.base.categorical_tokens(raw)
        labels = [differences[0]]
        for site, delta in enumerate(differences[1:], 1):
            labels.append((labels[-1] + delta) % self.categorical_sizes[site])
        return self.base.categorical_raw(labels)

    def encode(self, obj):
        return self.from_native_raw(self.base.encode(obj))

    def prior(self, seed):
        return self.from_native_raw(self.base.prior(seed))

    random_start = prior

    def decode(self, raw):
        values = self.native_raw(raw)
        if getattr(self.base, "name", None) == "sign-determinant":
            return {"matrix": values}
        return self.base.decode(values)

    def repair(self, raw, settings, seed):
        return self.base.repair(self.native_raw(raw), settings, seed)

    def nevergrad_space(self, ng, seed):
        targets = self.base.categorical_tokens(self.prior(seed))
        params = []
        for n, start in zip(self.categorical_sizes, targets):
            choice = ng.p.TransitionChoice(tuple(range(n)))
            choice.value = start
            params.append(choice)
        return ng.p.Tuple(*params), lambda v: self.base.categorical_raw(
            [int(x) for x in v]
        )

    @property
    def local_moves(self):
        def adapt(move):
            def apply(parent, raw, seed):
                return self.from_native_raw(move(parent, self.native_raw(raw), seed))

            return apply

        return {k: adapt(v) for k, v in getattr(self.base, "local_moves", {}).items()}
