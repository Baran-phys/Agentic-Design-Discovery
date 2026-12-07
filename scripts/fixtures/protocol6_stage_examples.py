"""Inputs for isolated documentation examples. These are never campaign milestones.

The optimizer did not generate these matrices. We construct labelled sign matrices
with known scores, then verify them with the registered adapter before using them
as inputs to the score probe and fit-price calculation. No weights are fitted here.
"""

from agenticdd.problems import get_task
from agenticdd.core import runtime


def _sign_matrix(mask, duplicate=False):
    # Column 0 has fixed sign. The remaining column signs and eight row signs
    # identify 2**15 different labelled copies of J - 2I.
    matrix = [[(-1 if i == j else 1) for j in range(8)] for i in range(8)]
    if duplicate:
        matrix[1] = matrix[0].copy()
    return {
        "matrix": [
            [
                v
                * (-1 if mask & (1 << (7 + i)) else 1)
                * (-1 if j and mask & (1 << (j - 1)) else 1)
                for j, v in enumerate(row)
            ]
            for i, row in enumerate(matrix)
        ]
    }


def collect_stage_examples(campaign):
    path = campaign.path
    with runtime._connect(path) as db:
        initial = runtime._read(db)
    contract = initial["contract"]
    if (
        initial["mode"] != "qualification"
        or initial["revision"] != 0
        or initial["admission"] is not None
        or contract["target"] != 4096
        or contract["design_type"]
        != dict(name="sign-determinant", order=8, equivalence="labelled")
    ):
        raise ValueError(
            "Stage examples require a fresh development fixture for labelled 8×8 sign matrices"
        )
    task = get_task(contract["design_type"])
    campaign.stage(
        "opening", "Close the empty prior for the eight-by-eight example", "prior"
    )
    campaign.stage(
        "pilot",
        "Quote the chance sample for the eight-by-eight example",
        "pilot",
        preview=True,
    )

    def supply(phase, **results):
        with runtime._writer(path), runtime._connect(path, write=True) as db:
            state = runtime._read(db)
            state["phase"] = phase
            state["results"].update(results)
            runtime._save(db, state)

    supply("acquire")
    quote = campaign.stage(
        "acquire",
        "Quote the training and held-out sets in a supplied data phase",
        "acquire",
        preview=True,
    )
    train_count = quote["settings"]["training_size"]
    # Both determinant classes occur in each group. Column signs distinguish
    # the 32 groups, and the two disjoint sets of groups play train/test roles.
    probe = [
        dict(task.verify(_sign_matrix(mask << 2, duplicate=duplicate)), root=mask)
        for mask in range(32)
        for duplicate in (False, True)
    ]
    supply(
        "learnability",
        acquire=dict(complete=True, probe_rows=probe[:32], probe_holdout=probe[32:]),
    )
    observed = campaign.stage(
        "learnability",
        "Measure score ranking on two constructed matrix families",
        "learnability",
    )
    if observed["phase"] != "fit":
        raise ValueError(
            "Constructed learnability example did not establish its ranking signal"
        )
    # Flip the last row in every price-only matrix. This separates these
    # labelled variants from the probe groups even for identical column signs.
    price_rows = []
    for mask in range(train_count):
        row = task.verify(_sign_matrix(mask + (1 << 14)))
        price_rows.append(
            {"key": row["key"], "score": row["score"], "root": f"fixture-{mask // 10}"}
        )
    supply("fit", acquire=dict(training=price_rows, holdout=[], elite_threshold=768))
    fit = campaign.stage(
        "fit", "Quote a fit on the constructed corpus", "fit", preview=True
    )
    if (
        fit["settings"]["updates"] * fit["settings"]["batch_size"]
        < train_count * initial["profile"]["fit_passes"]
    ):
        raise ValueError("Constructed fit quote fell below the pass floor")
    supply("screen")
    screen = campaign.stage(
        "screen",
        "Quote the radius sweep in a supplied screen phase",
        "screen",
        preview=True,
    )
    sampler = {
        k: screen["settings"][k]
        for k in ("steps", "sampler", "constraints", "local_move")
    }
    # Supply the measured-geometry fields a successful screen would write. The
    # checkpoint, sweep and activity have never been measured in this example.
    supply(
        "recipe",
        fit={"complete": True, "checkpoint": "fixture-fit-for-price-only"},
        screen=dict(
            source_fit_checkpoint="fixture-fit-for-price-only",
            probe_radius=0.15,
            sampler=sampler,
            plausible=True,
            resolution_pass=True,
            activity_fraction=0.75,
        ),
    )
    committed = campaign.stage(
        "screen", "Commit the supplied screen geometry", "recipe"
    )
    if committed.get("phase") != "capture":
        raise ValueError("Recipe example did not open the capture phase")
    campaign.stage(
        "capture", "Quote a panel at the committed geometry", "capture", preview=True
    )


def known_witness(campaign):
    # Row i, column j is (-1) raised to their binary inner product. Distinct
    # rows are orthogonal, so the absolute determinant is 8**4.
    matrix = [[(-1) ** (bin(i & j).count("1")) for j in range(8)] for i in range(8)]
    campaign.call(
        "designs",
        "Submit the known Sylvester matrix in a separate prior phase",
        "propose_design",
        object={"matrix": matrix},
        source="recalled",
        reason="The rows of the order-eight Sylvester matrix are orthogonal.",
    )
    cert = campaign.call(
        "designs",
        "Read the marvin-proposed determinant witness",
        "read_certificate",
        index=0,
    )
    if not cert.get("verified") or cert["score"] != 4096 or cert["flowttd_result"]:
        raise ValueError(
            "Known determinant witness is missing its independent check or provenance"
        )
