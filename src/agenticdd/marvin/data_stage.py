"""Independent Nevergrad trajectories with a single ordered, durable observer."""

from collections import Counter
from contextlib import ExitStack
from fractions import Fraction
from math import ceil
from multiprocessing import get_context
from statistics import median
from time import perf_counter
from traceback import format_exc

from agenticdd.contract import digest, score_value, seed_for
from agenticdd.simulators import loss_for, solver_for
from agenticdd.core.source import _record_completed_root, _representative
from agenticdd.marvin import programs
from agenticdd.marvin.numeric import per_run_candidates, split_elites


SPLITS = {
    "train": "training",
    "heldout": "holdout",
    "reference": "elite_reference",
    "probe": "probe_holdout",
}
PROBE_RUNS = 8  # independent runs behind the held-out rows of the learnability probe
POOLS = {
    "train": "probe_rows",
    "heldout": "validation_pool",
    "reference": "reference_pool",
    "probe": "probe_holdout",
}


def _proposals(task, state, root):
    import nevergrad as ng

    ident = root["root"]
    solver, decode = solver_for(
        ng,
        task,
        root["optimizer"],
        seed_for(state, ident, "space"),
        seed_for(state, ident, "optimizer") % 2**32,
        root["length"],
    )
    for index in range(root["length"]):
        candidate = solver.ask()
        raw = decode(candidate.value)
        if index < len(root["losses"]):
            if digest(raw) != root["raw_digests"][index]:
                raise ValueError("interrupted Nevergrad prefix cannot be replayed")
            loss = root["losses"][index]
        else:
            loss = yield raw
        solver.tell(candidate, loss)


def _optimizer_process(channel, state):
    # Only the parent owns the campaign connection, certificates and transaction.
    from agenticdd.core import runtime

    try:
        task = runtime._task(state)
        while True:
            root = channel.recv()
            if root is None:
                break
            proposals = _proposals(task, state, root)
            raw = next(proposals, None)
            index = len(root["losses"])
            while raw is not None:
                seed = seed_for(state, root["root"], "verify", index)
                checked = runtime._verify_proposal(task, raw, seed, state)
                channel.send(("draw", raw, checked))
                loss = channel.recv()
                try:
                    raw = proposals.send(loss)
                except StopIteration:
                    raw = None
                index += 1
            channel.send(("done",))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        channel.send(("error", format_exc()))
    finally:
        channel.close()


class Workers:
    def __init__(self, resources, state, count):
        self.channels = []
        # Processes never inherit a writer connection or a loaded model.
        ctx = get_context("spawn")
        for _ in range(count):
            parent, child = ctx.Pipe()
            worker_state = {
                k: state[k]
                for k in (
                    "contract",
                    "admission",
                    "codec",
                    "reward_bounds",
                    "invalid_reward",
                    "seed",
                )
            }
            worker = ctx.Process(target=_optimizer_process, args=(child, worker_state))
            worker.start()
            child.close()
            self.channels.append(parent)

            def close(process=worker, channel=parent):
                try:
                    channel.send(None)
                except (BrokenPipeError, OSError):
                    pass
                channel.close()
                process.join(0.1)
                if process.is_alive():
                    process.terminate()
                    process.join()

            resources.callback(close)

    def run(self, roots, settle, remaining):
        for channel, root in zip(self.channels, roots):
            channel.send(root)
        running = list(zip(self.channels, roots))
        # Settle in a fixed order even when optimizer or verifier timings differ.
        while running and remaining() > 0:
            next_round = []
            for channel, root in running:
                if not channel.poll(max(0, remaining())):
                    return
                record = channel.recv()
                if record[0] == "error":
                    raise RuntimeError(record[1])
                if record[0] == "draw":
                    channel.send(settle(root, record[1], record[2]))
                    next_round.append((channel, root))
            running = next_round


def take_split(rows, size, min_runs):
    """A fair subsample of a held-out split: enough independent runs first, then more designs.

    The order in which designs are taken depends on their keys only, never on their
    reward. The sealed reference stands for the whole held-out elite; keeping its
    best designs would make it better than the training set it is compared with.
    """
    if len(rows) <= size:
        return rows
    ranked = sorted(rows, key=lambda row: (-score_value(row["score"]), row["key"]))
    order = sorted(rows, key=lambda row: digest(row["key"]))
    choices, roots = set(), set()
    for row in order:
        if row["root"] not in roots:
            roots.add(row["root"])
            choices.add(row["key"])
            if len(roots) == min_runs:
                break
    for row in order:
        if len(choices) >= size:
            break
        choices.add(row["key"])
    return [r for r in ranked if r["key"] in choices]


def acquire(state, task, cfg, observe, remaining):
    p = state["profile"]
    previous, pilot = (state["results"].get(k, {}) for k in ("acquire", "pilot"))
    if not pilot.get("complete") or "chance_p90" not in pilot:
        raise ValueError(
            "source acquisition requires a completed timing and chance pilot"
        )
    pool = {
        split: {r["key"]: r for r in previous.get(name, [])}
        for split, name in POOLS.items()
    }
    requested = cfg["training_size"]
    caps = {
        "train": p["train_per_run_max"],
        "heldout": p["train_per_run_max"],
        "reference": p["reference_per_run_max"],
        "probe": p["train_per_run_max"],
    }
    workers = state["contract"]["budget"].get("cpu_count", 1)
    prior = set(pilot.get("public_keys", ())) | set(
        state.get("public_keys_before_acquire", ())
    )
    marvin = state.get("marvin_candidates", [])
    marvin_keys = set(state.get("marvin_submitted_keys", ())) | {
        r["key"] for r in marvin
    }
    prior.update(r["key"] for r in state.get("prior", []) if "key" in r)
    pending = list(previous.get("interrupted_roots", []))
    traces = list(previous.get("roots", []))
    attempted = previous.get("evaluations", 0)
    start = perf_counter()
    cap_train = ceil(requested / p["elite_fraction"])
    holdout_goal = max(cfg["holdout_size"], ceil(requested * p["holdout_fraction"]))
    ref_goal = cfg["elite_reference_size"]
    selections = None
    gated = {}
    training_quality = None

    def selected():
        return split_elites(
            pool["train"].values(),
            pool["heldout"].values(),
            pool["reference"].values(),
            marvin,
            p,
            requested,
        )

    def quality(rows):
        if not rows:
            return None, 0
        middle = median(Fraction(score_value(r["score"])) for r in rows)
        concentration = max(
            Counter(
                r["root"] for r in rows if r.get("origin") != "marvin"
            ).values(),
            default=0,
        ) / len(rows)
        return middle, concentration

    def next_split():
        nonlocal selections, training_quality
        if len(pool["train"]) < cap_train:
            return "train", ceil((cap_train - len(pool["train"])) / caps["train"])
        if selections is None:
            selections = selected()
            training_quality = quality(selections["training"])
            for name in ("heldout", "reference"):
                rows = selections[SPLITS[name]]
                gated[name] = [len(rows), {r["root"] for r in rows}]
        middle, concentration = training_quality
        if (
            middle is None
            or middle < score_value(pilot["chance_p90"])
            or concentration > p["run_fraction_max"]
        ):
            return "train", 1
        for split, goal in (("heldout", holdout_goal), ("reference", ref_goal)):
            n, contributing_runs = gated[split]
            deficit = max(
                ceil((goal - n) / caps[split]),
                (p["elite_reference_runs_min"] if split == "reference" else 2)
                - len(contributing_runs),
            )
            if deficit > 0:
                return split, deficit
        probe_needed = PROBE_RUNS - len({r["root"] for r in pool["probe"].values()})
        return ("probe", probe_needed) if probe_needed > 0 else (None, 0)

    def settle(root, raw, checked=None):
        nonlocal attempted
        split, ident, step = root["split"], root["root"], len(root["losses"])
        source = "marvin" if programs.is_program(root["optimizer"]) else "optimizer"
        origin = dict(
            root=ident,
            split=split,
            design_origin=source,
            step=step,
            optimizer=root["optimizer"],
        )
        row = observe(
            raw,
            seed_for(state, ident, "verify", step),
            stage="acquire",
            recipe=root["optimizer"],
            origin=origin,
            sealed=split != "train",
            **({"preverified": checked} if checked is not None else {}),
        )
        key = row.get("key")
        eligible = (
            row["valid"]
            and key not in marvin_keys
            and not any(key in rows for s, rows in pool.items() if s != split)
        )
        if split != "train":
            eligible = eligible and key not in prior
        else:
            eligible = eligible and not row.get("sealed")
        if eligible and hasattr(observe, "source_owner"):
            owner = observe.source_owner(key)
            eligible = owner == split or (split == "train" and owner == "public")
        score = row["score"] if eligible else state["contract"]["score"]["invalid"]
        loss = loss_for(score)
        root["losses"].append(loss)
        root["raw_digests"].append(digest(raw))
        attempted += 1
        if eligible:
            root["eligible"].setdefault(
                key,
                dict(
                    _representative(row, ident),
                    origin="program" if source == "marvin" else "optimizer",
                    design_origin=source,
                ),
            )
        return loss

    def complete_root(root):
        nonlocal selections
        split = root["split"]
        for row in per_run_candidates(root["eligible"].values(), caps[split]):
            if row["key"] in pool[split]:
                continue
            pool[split][row["key"]] = row
            if split in gated and score_value(row["score"]) >= score_value(
                selections["elite_threshold"]
            ):
                gated[split][0] += 1
                gated[split][1].add(row["root"])
        if split == "train":
            selections = None
            gated.clear()
        traces.append(_record_completed_root(state, root))

    nevergrad = cfg["optimizer"] != "none"  # Marvin may switch Nevergrad off; program runs then fill every set
    program_runs = list(previous.get("program_runs", []))
    program_started = previous.get("program_runs_started", 0)
    program_call = bool(cfg.get("program")) and not pending
    if program_call:
        # Marvin's program: one sandboxed run per seed, settled in a fixed order like optimizer runs.
        code, label = cfg["program"], programs.name(cfg["program"])
        programs.store(state["root"], code)
        indices = list(range(program_started, program_started + cfg["program_runs"]))
        idents = [f"{label}:{i}" for i in indices]
        seeds = [seed_for(state, ident, "program") % 2**31 for ident in idents]
        # The runs of this call are divided by what each set still lacks at this moment.
        current = selected()
        shares = programs.split_shares(
            cap_train - len(pool["train"]),
            ref_goal - len(current["elite_reference"]),
            holdout_goal - len(current["holdout"]),
            p["elite_fraction"], caps,
            probe_runs=0 if nevergrad else PROBE_RUNS - len({r["root"] for r in pool["probe"].values()}),
        )
        assigned = Counter()
        first_run = len(program_runs)

        def take(index, ident, output):
            """Score one run and record it; False when it gave no usable design."""
            designs, reason, seconds = output
            split = programs.next_split(assigned, shares)
            assigned[split] += 1
            entry = dict(run=index, split=SPLITS[split], program=label, designs=0, seconds=round(seconds, 3))
            raws = []
            for obj in designs or []:
                try:
                    raws.append(task.encode(obj))
                except Exception:
                    reason = "a returned design does not have the format of this problem"
                    raws = []
                    break
            if not raws:
                program_runs.append(dict(entry, error=reason or "the run returned no design"))
                return False
            root = dict(root=ident, split=split, optimizer=label, length=len(raws),
                        losses=[], raw_digests=[], eligible={})
            try:
                for raw in raws:
                    if remaining() <= 0:
                        break
                    settle(root, raw)
            except Exception as error:
                program_runs.append(dict(entry, error=f"a returned design could not be scored: {error}"))
                return False
            if len(root["losses"]) != root["length"]:
                program_runs.append(dict(entry, error="the data share ran out before this run was scored"))
                return False
            complete_root(root)
            entry.update(designs=len(raws))
            if split == "train":
                scores = [score_value(r["score"]) for r in root["eligible"].values()]
                entry.update(eligible=len(scores), best=None if not scores else str(max(scores)))
            program_runs.append(entry)
            return True

        def limit():
            return perf_counter() + max(0.0, remaining())

        # The first run is made and scored alone. A program that fails there almost always fails
        # on every seed, so the other runs of the call are not spent.
        made = 1
        if take(indices[0], idents[0], programs.run_once(code, seeds[0], limit())) and len(seeds) > 1:
            outputs = programs.run_many(code, seeds[1:], workers, limit())
            for index, ident, output in zip(indices[1:], idents[1:], outputs):
                take(index, ident, output)
            made += len(outputs)
        program_started += made

    # A call in which no run gave a design is named as a failure, with the first reason, so that
    # Marvin corrects the program instead of reading an empty result as progress.
    program_failure = {}
    if program_call:
        errors = [r["error"] for r in program_runs[first_run:] if "error" in r]
        if errors:
            program_failure["program_runs_failed"] = len(errors)
        if len(errors) == len(program_runs) - first_run:
            program_failure["program_error"] = errors[0] if errors else "no run was made"

    failure = None
    # Nevergrad cannot fill a sealed set whose threshold was set by far better program designs.
    # After FUTILE_RUNS runs in a row that add nothing to such a set, stop and say what is missing.
    has_program = any(programs.is_program(r["optimizer"]) for r in traces)
    futile, stalled = 0, False

    def mark():
        """What the stage has so far, in the terms next_split decides by."""
        return (
            min(len(pool["train"]), cap_train),
            None if selections is None else frozenset(r["key"] for r in selections["training"]),
            tuple(sorted((k, v[0]) for k, v in gated.items())),
            len({r["root"] for r in pool["probe"].values()}),
        )

    with ExitStack() as resources:
        parallel = None
        while remaining() > 0 and not program_call and nevergrad and not stalled:
            split, deficit = next_split()
            if not pending and not split:
                break
            before = mark()
            if not pending:
                pending = [
                    dict(
                        root=f"{split}:{len(traces) + i}",
                        split=split,
                        optimizer=cfg["optimizer"],
                        length=cfg["evaluations_per_root"],
                        losses=[],
                        raw_digests=[],
                        eligible={},
                    )
                    for i in range(min(workers, deficit))
                ]
            try:
                if workers > 1:
                    if parallel is None:
                        parallel = Workers(resources, state, workers)
                    parallel.run(pending, settle, remaining)
                else:
                    root = pending[0]
                    it = _proposals(task, state, root)
                    raw = next(it, None)
                    while raw is not None and remaining() > 0:
                        try:
                            raw = it.send(settle(root, raw))
                        except StopIteration:
                            break
            except Exception as error:
                if not isinstance(error, TimeoutError) or remaining() > 0:
                    failure = error
            finished = [r for r in pending if len(r["losses"]) == r["length"]]
            for root in finished:
                complete_root(root)
            if has_program and finished:
                next_split()  # refresh the selection after the new runs
                futile = 0 if mark() != before else futile + len(finished)
                stalled = futile >= programs.FUTILE_RUNS
            pending = [r for r in pending if len(r["losses"]) != r["length"]]
            if pending or failure is not None:
                break
    selection = selected()
    middle, concentration = quality(selection["training"])
    selection["holdout"] = take_split(selection["holdout"], holdout_goal, 2)
    selection["elite_reference"] = take_split(
        selection["elite_reference"], ref_goal, p["elite_reference_runs_min"]
    )
    split, deficit = next_split()
    complete = not pending and split is None
    needed = {}
    if not complete and not program_call and not pending and (stalled or not nevergrad):
        if split in gated:
            missing = (holdout_goal if split == "heldout" else ref_goal) - gated[split][0]
            unit = "designs above the elite threshold"
        elif split == "train" and len(pool["train"]) < cap_train:
            missing, unit = cap_train - len(pool["train"]), "kept designs"
        elif split == "train":
            missing, unit = deficit, "training runs whose designs enter the elite (too few independent runs share it)"
        else:
            missing, unit = deficit, "runs"
        needed["program_runs_needed"] = dict(
            set=SPLITS[split], missing=max(missing, 1), unit=unit, runs_at_least=deficit,
            why="Nevergrad is switched off" if not nevergrad
            else f"{futile} Nevergrad runs in a row changed nothing: their designs stay below the elite threshold that your program's designs set",
        )
    run_counts = {
        k: len({r["root"] for r in rows if r.get("origin") != "marvin"})
        for k, rows in [
            (k, selection[k]) for k in ("training", "holdout", "elite_reference")
        ]
        + [("probe_holdout", pool["probe"].values())]
    }
    result = dict(
        **selection,
        **{name: list(pool[split].values()) for split, name in POOLS.items()},
        complete=complete,
        reason="source_floors_met"
        if complete
        else ("program_failed" if program_failure else "program_runs_done")
        if program_call
        else "program_runs_needed"
        if needed
        else "source_time_budget",
        **program_failure,
        **needed,
        program_runs=program_runs[-128:],
        program_runs_started=program_started,
        roots=traces,
        share=cfg["share"],
        evaluations=attempted,
        training_objects=len(selection["training"]),
        holdout_objects=len(selection["holdout"]),
        elite_reference_count=len(selection["elite_reference"]),
        training_median=None
        if middle is None
        else int(middle)
        if middle.denominator == 1
        else str(middle),
        max_run_fraction=concentration,
        completed_roots=len(traces),
        split_run_counts=run_counts,
        completed_runs_by_split=dict(Counter(SPLITS[r["split"]] for r in traces)),
        workers=workers,
        interrupted_roots=pending,
        interrupted_run_evaluations=sum(len(r["losses"]) for r in pending),
        actual_min_run_evaluations=min(
            (r["observed_evaluations"] for r in traces if not programs.is_program(r["optimizer"])),
            default=None,
        ),
        distinct_eligible=len(pool["train"]),
        required_fit=requested,
        required_holdout=holdout_goal,
        chance_p90=pilot["chance_p90"],
        proposed_training_size=requested,
        seconds_per_evaluation=(perf_counter() - start)
        / max(1, attempted - previous.get("evaluations", 0)),
    )
    if failure is not None:
        result.update(complete=False, reason="worker_exception")
        # The outer action settlement records this state and the original traceback.
        # A recovered invocation replays already paid candidate losses into Nevergrad.
        state["results"]["acquire"] = result
        raise failure
    return result
