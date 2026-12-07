"""The histograms a person reads: equal-width bins, zoomed on the elite region, maxima in the legend."""
import numpy as np

from agenticdd.marvin import figures


def rows(values, runs=None):
    return [{"score": int(v), **({"root": int(i % runs)} if runs else {})} for i, v in enumerate(values)]


def series(seed=0, n=600):
    rng = np.random.default_rng(seed)
    return {
        "training_elite": rng.normal(1000, 20, n), "chance": rng.normal(100, 30, n),
        "first": rng.normal(1005, 20, n), "middle": rng.normal(1010, 20, n), "last": rng.normal(1020, 20, n),
    }


def test_display_bins_have_equal_width_and_enough_resolution():
    edges = figures.display_edges(series(), outside=("chance",), marks=[1100.0])
    widths = np.diff(edges)
    assert np.allclose(widths, widths[0]) and 20 <= len(widths) <= 80


def test_chance_does_not_stretch_the_axis_and_marks_stay_inside():
    s = series()
    edges = figures.display_edges(s, outside=("chance",), marks=[1100.0])
    assert edges[0] > 500
    assert edges[0] <= np.quantile(s["training_elite"], 0.01)
    assert edges[-1] >= 1100.0 and edges[-1] >= max(v.max() for k, v in s.items())


def test_a_single_value_still_gives_a_drawable_axis():
    edges = figures.display_edges({"a": np.array([5.0, 5.0])}, outside=(), marks=[])
    assert len(edges) >= 2 and edges[0] < 5.0 < edges[-1]


def test_legend_gives_the_maximum_and_the_sample_count():
    assert figures.legend_label("Training elite", np.array([1.0, 2.5])) == "Training elite (max = 2.5) [2 samples]"
    assert figures.legend_label("Chance", np.array([])) == "Chance [0 samples]"


def test_write_draws_the_figures_in_reward_units_of_the_problem(tmp_path):
    s = series(1, 512)
    data = {k: rows(v, runs=64 if k == "training_elite" else None) for k, v in s.items()}
    data["heldout_elite"] = rows(s["training_elite"], runs=64)
    data["capture"] = rows(s["first"])
    result = figures.write(tmp_path, data, target=1100, best=None,
                           display={"label": "smallest triangle area", "divide_by": 2e14})
    assert set(result) == {"capture", "boosting"}
    for name in ("capture", "boosting", "capture-counts", "boosting-counts"):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000
    assert (tmp_path / "boosting.csv").read_text().count("\n") > 3
