"""Independent exact checks on the two built-in discovery problem families."""

from itertools import product

from agenticdd.problems import get_task


def test_packing_canonicalizes_relabeling_and_cube_isometries():
    task = get_task({'name': 'unit-cube-packing', 'count': 2, 'dimension': 2,
                     'equivalence': 'cube-isometries-and-relabeling'})
    points = {'centers_ticks': [[250_000_000, 500_000_000], [750_000_000, 500_000_000]]}
    image = {'centers_ticks': [[500_000_000, 750_000_000], [500_000_000, 250_000_000]]}
    witness, other = (task.verify(x) for x in (points, image))
    assert witness['score'] == other['score'] == 250_000_000
    assert witness['key'] == other['key']
    assert task.admissible(image, {'min_radius_ticks': 250_000_000})
    assert not task.admissible(points, {'min_radius_ticks': 250_000_001})
    # The fixed repair cannot lower this already feasible symmetric layout.
    repaired = task.repair(task.encode(points), {'steps': 3, 'step_size': .02}, 2026)
    assert task.verify(repaired)['score'] >= witness['score']


def test_sign_determinant_orbits_and_local_ascent_checked_on_whole_order_two_domain():
    task = get_task({'name': 'sign-determinant', 'order': 2,
                     'equivalence': 'signed-rows-columns-transpose'})
    orbit_keys = {0: set(), 2: set()}
    for a, b, c, d in product((1, -1), repeat=4):
        data = {'matrix': [[a, b], [c, d]]}
        verdict = task.verify(data)
        det = a*d - b*c
        assert verdict['valid'] and verdict['score'] == abs(det)
        orbit_keys[abs(det)].add(verdict['key'])
        repaired = task.repair(task.encode(data), {'steps': 1}, 5)
        assert task.verify(repaired)['score'] == 2
    assert len(orbit_keys[2]) == len(orbit_keys[0]) == 1
    assert orbit_keys[2].isdisjoint(orbit_keys[0])
