"""Approved domains and version-local settings have distinct roles in historical reuse."""
import pytest

C = pytest.importorskip("ConfigSpace")
from agenticdd.recipe_spaces import canonical_recipe, load_space, project, validate_subspace


def space(*, steps=(1, 16), beta=True, conditional=True, forbidden=False):
    result = C.ConfigurationSpace()
    result.add([C.Integer("steps", steps), C.Categorical("sampler", ["midpoint", "pcfm"])])
    if beta:
        result.add(C.Float("beta", (.01, .5), default=.25))
        if conditional:
            result.add(C.EqualsCondition(result["beta"], result["sampler"], "pcfm"))
    if forbidden:
        result.add(C.ForbiddenAndConjunction(C.ForbiddenEqualsClause(result["sampler"], "pcfm"),
                                             C.ForbiddenEqualsClause(result["steps"], 2)))
    return result


def test_conditional_roundtrip_and_projection_uses_effective_values():
    envelope = load_space(space().to_serialized_dict())
    narrow = space(steps=(2, 4), beta=False)
    validate_subspace(envelope, narrow)
    assert canonical_recipe(envelope, narrow, {"steps":2,"sampler":"midpoint"}) == {"steps":2,"sampler":"midpoint"}
    small = {"steps":3, "sampler":"pcfm"}
    full = {"steps":3, "sampler":"pcfm","beta":.25}
    assert canonical_recipe(envelope, narrow, small) == full
    assert project(envelope, narrow, full) == small
    assert project(envelope, narrow, dict(full, beta=.4)) is None
    assert project(envelope, narrow, dict(full, steps=6)) is None
    assert project(envelope, envelope, full) == full
    for bad in [{"steps":3,"sampler":"midpoint","beta":.3},{"steps":3,"sampler":"pcfm"},
                {"steps":True,"sampler":"midpoint"}]:
        with pytest.raises(ValueError):
            canonical_recipe(envelope, envelope, bad)


def test_refuse_new_dimensions_outside_envelope_and_relaxed_conditions():
    registered = space()
    for illegal in (space(steps=(1,17)), space(conditional=False), C.ConfigurationSpace({"bar":(1,2)})):
        with pytest.raises(ValueError):
            validate_subspace(registered, illegal)


def test_preserve_forbidden_assignments_across_space_versions():
    registered = space(forbidden=True)
    with pytest.raises(ValueError, match="forbidden"):
        validate_subspace(registered, space())
    active = space(steps=(2,8), forbidden=True)
    validate_subspace(registered, active)
    with pytest.raises(ValueError):
        canonical_recipe(registered, active, {"steps":2, "sampler":"pcfm","beta":.25})


def test_zero_dimensions_is_one_legal_default_configuration():
    envelope = space()
    empty = C.ConfigurationSpace()
    assert canonical_recipe(envelope, empty, {}) == dict(envelope.get_default_configuration())
    assert project(envelope, empty, dict(envelope.get_default_configuration())) == {}


def test_serialized_space_rejects_unknown_constraint_descriptors():
    doc = space().to_serialized_dict()
    doc["conditions"][0]["type"] = "CUSTOM"
    with pytest.raises(ValueError):
        load_space(doc)
