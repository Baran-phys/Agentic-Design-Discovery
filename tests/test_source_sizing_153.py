from agenticdd import source_sizing


def test_measured_cost_diversity_and_allocations_limit_distinct_training_roots():
    spec=dict(pilot_roots=8,max_train=4000,wall_seconds=40,cpu_threads=2,cpu_seconds=80,gpu_count=1,gpu_seconds=20)
    plan=dict(train=8,reference=8,evaluations_per_root=4,max_evaluations=10000,sizing=spec)
    cheap=source_sizing.choose(plan,attempted_roots=8,distinct_roots=8,elapsed_seconds=.08)
    expensive=source_sizing.choose(plan,attempted_roots=8,distinct_roots=8,elapsed_seconds=4)
    sparse=source_sizing.choose(plan,attempted_roots=8,distinct_roots=4,elapsed_seconds=.08)
    assert cheap["selected_train"] > 1000 and cheap["selected_train"] > expensive["selected_train"]
    assert 8 <= sparse["selected_train"] < cheap["selected_train"]
    assert cheap["allocated_wall_seconds"]==20


def test_unaffordable_source_minimum_is_reported():
    import pytest
    p=dict(train=8,reference=8,evaluations_per_root=2,max_evaluations=1000,
           sizing=dict(pilot_roots=4,max_train=40,wall_seconds=1,cpu_seconds=1,cpu_threads=1,gpu_count=0,gpu_seconds=0))
    with pytest.raises(ValueError,match="minimum"):
        source_sizing.choose(p,attempted_roots=4,distinct_roots=4,elapsed_seconds=1)
