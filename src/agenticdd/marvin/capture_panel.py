"""Protocol 6 capture at a fixed, measured launch recipe."""

from collections import Counter
import math
import random

from agenticdd.contract import score_value, seed_for
from agenticdd.core.posttraining import _archive
from agenticdd.core.sampling import collect, indexed_seeds
from agenticdd.flow.discrete import corruption_details
from agenticdd.marvin import capture_process
from agenticdd.marvin.capture_classes import Classes
from agenticdd.marvin.lifecycle import capture_scope
from agenticdd.marvin.numeric_capture import bin_table
from agenticdd.sampling.sampling import matched_edit


def _comparison(x, y):
    return (x > y) - (x < y)


def _histogram(scores):
    return dict(Counter(map(str, scores)))


def _summary(classes, training, rows, reference):
    classes.annotate(training, rows)
    valid = [r for r in rows if r["valid"]]
    values = [score_value(r["score"]) for r in rows]
    result = dict(
        draws=len(rows),
        valid=len(valid),
        copies=sum(r["training_copy"] for r in valid),
        distinct_classes=len({r["capture_class"] for r in valid}),
        histogram=_histogram(values),
        net_win=str(capture_process.net_win(values, reference)),
    )
    if "parent_score" in rows[0]["origin"]:
        outcomes = Counter(
            _comparison(x, score_value(r["origin"]["parent_score"]))
            for x, r in zip(values, rows)
        )
        result["against_parent"] = dict(wins=outcomes[1], ties=outcomes[0], losses=outcomes[-1])
    return result


def evaluate(state, task, settings, rows, policy, observe, remaining, seed, sampler, blob,
             reference, calibration_seed):
    margin, variance = capture_process.calibration(state)
    attempt = state["capture_attempts"]
    process = capture_process.Process(margin, capture_process.share(attempt), settings["draws"])
    classes = Classes(task, state["profile"].get("packing_rms"))
    archive = _archive(rows)
    keys = sorted(archive)
    if not keys:
        raise ValueError("capture requires at least one fitted parent")
    scores = [score_value(r["score"]) for r in reference]
    parent_seed = seed_for({"seed": seed}, "capture-parents")
    ref_seed = seed_for({"seed": seed}, "capture-comparisons")
    parents, comparisons = random.Random(parent_seed), random.Random(ref_seed)
    radius = state["launch_recipe"]["radius"]
    checkpoint = state["results"]["screen"]["selected_checkpoint"]
    arms = {"learned": [], "prior": [], "random_edit": []}

    def record(arm, row):
        reward = row["score"] if row["valid"] else state["invalid_reward"]
        arms[arm].append(dict(row, score=reward))
        return score_value(reward)

    while process.decision is None:
        i = process.draws
        key = parents.choice(keys)
        parent = archive[key]
        common = dict(phase="formal_panel", group=i, checkpoint=checkpoint,
                      revision=state["revision"], attempt=attempt, sibling=0)
        local = dict(common, parent_key=key, parent_score=parent["score"], radius=radius)

        def sample(arm, center, distance, origin):
            return collect(
                policy, task, blob, sampler,
                indexed_seeds(seed, arm, i, 1),
                indexed_seeds(seed, arm + "-repair", i, 1),
                observe, remaining, stage="capture", arm=arm,
                parent=center, radius=distance, origin=dict(origin, arm=arm),
            )[0]

        raw, child = sample("learned", parent["object"], radius, local)
        x = _comparison(record("learned", child), comparisons.choice(scores))
        process.extend([x])

        # Each observed child gets both diagnostics, even on the stopping draw.
        _, prior = sample("prior", None, 1.0, dict(common, radius=1.0))
        record("prior", prior)
        edit_seed = seed_for({"seed": seed}, "matched-edit", i)
        candidate, distance = matched_edit(task, parent["object"], raw, edit_seed)
        edit = observe(
            candidate, seed_for({"seed": seed}, "edit-repair", i),
            stage="capture", recipe="random_edit",
            origin=dict({**local, **corruption_details(task, sampler, radius)},
                        arm="random_edit", seed=edit_seed, distance=distance),
        )
        record("random_edit", edit)

    evidence = dict(
        mode=state["contract"]["capture"], attempt=attempt, scope=capture_scope(state),
        recipe=state["launch_recipe"], selected_checkpoint=checkpoint,
        margin=str(margin), reference_noise=math.sqrt(variance),
        split_variance=str(variance), reference_runs=len({r["root"] for r in reference}),
        reference_histogram=_histogram(scores), reference_selection_seed=ref_seed,
        parent_selection_seed=parent_seed, parent_sampling="uniform_with_replacement",
        class_rule=classes.name, process=process.receipt(),
        arms={name: _summary(classes, rows, sample, scores) for name, sample in arms.items()},
    )
    learned = evidence["arms"]["learned"]
    return dict(
        complete=True, decision=process.decision, draws=process.draws,
        passed=evidence["mode"] == "gate" and process.decision == "pass",
        parent_sampling=evidence["parent_sampling"], children_per_parent=1,
        class_rule=classes.name, validity=learned["valid"] / process.draws,
        copy_fraction=learned["copies"] / process.draws,
        distinct_class_fraction=learned["distinct_classes"] / process.draws,
        evidence=evidence,
        bin_pulls=bin_table(reference, arms["learned"],
                            state["profile"]["bin_expected_count_min"], calibration_seed),
    )
