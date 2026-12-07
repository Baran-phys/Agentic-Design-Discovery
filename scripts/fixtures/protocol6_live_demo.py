"""Prepared boundary fixture for showing the numerical worker in developer documentation.

The initial weights are untrained and the capture admission is synthetic. Measured
group probes, sampling, verification, live updates and report rendering run in the
normal host after this helper returns. This fixture supplies no qualification evidence.
"""


def prepare_admitted(root, *, sampler="categorical"):
    """Install the prepared precondition in an empty local qualification fixture."""
    kind = sampler
    import torch
    from agenticdd.contract import digest
    from agenticdd.core import field, flow, runtime
    from agenticdd.sampling.sampling import launcher
    from agenticdd.marvin.lifecycle import local_move_setting

    constraints = {"min_radius_ticks": 10} if kind == "pcfm" else {}
    sampler = dict(steps=64, sampler=kind, constraints=constraints)
    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        if (
            state["revision"] != 0
            or state["admission"] is not None
            or state["contract"]["discovery_protocol"] != 6
            or state["mode"] != "qualification"
            or state["results"]
        ):
            raise ValueError(
                "This example accepts only an empty development qualification fixture"
            )
        task = runtime._task(state)
        sampler.update(local_move_setting(state))
        recipe = {**sampler, "radius": 0.1}
        design = state["contract"]["design_type"]
        if (
            kind == "categorical"
            and design["name"] == "sign-determinant"
            and design["order"] == 2
        ):
            objects = [{"matrix": [[1, 1], [1, -1]]}, {"matrix": [[1, 1], [1, 1]]}]
        elif (
            kind in ("midpoint", "pcfm")
            and design["name"] == "unit-cube-packing"
            and design["count"] == design["dimension"] == 2
        ):
            objects = [
                {"centers_ticks": [[180000000, 250000000], [700000000, 800000000]]},
                {"centers_ticks": [[250000000, 250000000], [750000000, 750000000]]},
            ]
        else:
            raise ValueError(
                "This fixture supports 2×2 sign matrices and two disks in a square"
            )
        obs = runtime._observer(db, state, task, "acquire", "Nevergrad", lambda: 60)
        training = []
        for i, obj in enumerate(objects):
            record = obs(task.encode(obj), 750 + i, stage="acquire", origin={"run": i})
            training.append(dict(record, root=i))
        state["results"]["acquire"] = dict(
            training=training, holdout=[], elite_reference=[], elite_threshold=0
        )
        config = flow.defaults("fit", state, task)
        arch = field.architecture(task, config)
        assert (
            arch["backend"],
            arch["width"],
            arch["depth"],
            arch["sequence_heads"],
        ) == ("transformer", 256, 2, 8)
        model = field.make_field(arch, "cpu", seed=610)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
        key = field.store(root, field.pack(arch, model, model, optimizer))
        state["results"]["fit"] = dict(
            checkpoint=key,
            corpus=flow._store_corpus(state, training),
            revision=1,
            settings=config,
            architecture=arch,
        )
        state["results"]["screen"] = dict(
            source_fit_checkpoint=key,
            selected_checkpoint=key,
            sampler=sampler,
            probe_radius=recipe["radius"],
            resolution_pass=True,
            plausible=True,
        )
        network_launch = launcher(
            state, sampler, {**state["profile"], "radius": recipe["radius"]}, key
        )
        state["results"]["capture"] = {
            "passed": True,
            "launch_digest": digest(network_launch),
        }
        state.update(
            launch_recipe=recipe,
            frozen_recipe=recipe,
            phase="group_probe",
            post_opened=True,
        )
        runtime._save(db, state)
    return key, recipe
