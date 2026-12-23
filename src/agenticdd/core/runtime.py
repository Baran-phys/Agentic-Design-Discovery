"""Transactional, version-isolated host for the marvin-led physical-time protocol."""

from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
import fcntl
import json
import math
import resource
import sqlite3
import time
import traceback
import hashlib
from pathlib import Path

from agenticdd.contract import digest, encoded, score_value
from agenticdd.stages import verified
from agenticdd.marvin import lifecycle
from agenticdd.core import artifacts, certificates, exact, ledger, source
from agenticdd.core.source_codecs import bind_geometry, categorical_signature, encoding_reference
from agenticdd.core.profile import floor_profile, validate_contract, verify_signature
from agenticdd.core.floor_reporting import floor_report

DATABASE = "agenticdd.sqlite3"
SOURCE = {"pilot", "acquire", "learnability", "enumerate"}
FLOW = {"fit", "refit", "screen", "capture", "group_probe", "trial", "live"}
TERMINAL = {"target_reached", "qualified", "enumerated", "budget_review", "interrupted"}
SOURCE_REPORT = {
    "pilot": "complete reason evaluations valid_objects elapsed_seconds median_verify_seconds median_fit_update_seconds median_nft_update_seconds median_sample_seconds batch_size parameters architecture peak_gpu_memory_bytes device chance_law chance_p90 chance_score_counts proposed_training_size distinct_fraction seconds_per_observation feasibility calibration_id",
    "acquire": "complete reason request_harder_target share evaluations training_median max_run_fraction distinct_eligible required_fit required_holdout chance_p90 modelled_remaining_seconds seconds_per_evaluation training_objects holdout_objects proposed_training_size actual_min_run_evaluations completed_roots interrupted_run_evaluations split_run_counts completed_runs_by_split workers elite_reference_count program_runs program_runs_started program_runs_failed program_error program_runs_needed",
    "learnability": "complete reason probe_id codec train_rows heldout_rows correlation interval shuffled_correlation confidence warning reason_to_proceed verifier_calls",
    "enumerate": "complete reason evaluations distinct_classes score_counts chance_law best request_harder_target",
}


def _public(result, action=None):
    if action in SOURCE_REPORT:
        return {k: result[k] for k in SOURCE_REPORT[action].split() if k in result}
    return {
        k: v
        for k, v in result.items()
        if not (isinstance(v, list) and len(v) > 128) and not k.startswith("_")
    }


def _cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + usage.ru_utime + usage.ru_stime


COMMIT_SECONDS = 0.25


class CommitPace:
    """Says when the ledger is due for a commit: at once the first time, then every ``interval`` seconds."""

    def __init__(self, interval):
        self.interval, self.last = interval, None

    def due(self, now):
        if self.last is None or now - self.last >= self.interval:
            self.last = now
            return True
        return False


@contextmanager
def _connect(root, *, write=False, create=False):
    path = Path(root) / DATABASE
    if not create and not path.is_file():
        raise ValueError("protocol 4 campaign does not exist")
    with closing(sqlite3.connect(path, timeout=10)) as db:
        try:
            storage = None
            if not create and db.execute(
                "SELECT 1 FROM sqlite_master WHERE name IN ('occurrence_packets','occurrence_format')"
            ).fetchone():
                contract, = db.execute("SELECT json_extract(state,'$.contract') FROM session WHERE id=1").fetchone()
                contract = json.loads(contract)
                ledger.bind(db, contract)
                storage = contract["ledger_storage"]
            if (
                write
                and not create
                and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='stage_best'"
                ).fetchone()
            ):
                # Check the contract before an additive repair commits any schema change.
                if storage is None:
                    _read(db)
                previous = ledger.best_by_stage(db)
                ledger.initialize(db, storage=storage)
                for stage, row in previous.items():
                    hit = db.execute(
                        "SELECT id,score FROM occurrences WHERE stage=? AND sealed=0 AND json_extract(row_json,'$.key')=? ORDER BY id LIMIT 1",
                        (stage, row["key"]),
                    ).fetchone()
                    if hit:
                        db.execute(
                            "INSERT INTO stage_best VALUES(?,?,?)",
                            (stage, hit[1], hit[0]),
                        )
                db.commit()
            with ExitStack() as readers:
                if (not write and not create and db.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('certificates','session')"
                ).fetchone()[0] == 2 and db.execute(
                    "SELECT 1 FROM session WHERE id=1 AND json_extract(state,'$.contract.discovery_protocol')=6"
                ).fetchone()):
                    readers.enter_context(ledger.certificate_reader(db, _read))
                yield db
            if write:
                db.commit()
        except BaseException:
            db.rollback()
            raise


@contextmanager
def _writer(root):
    with (Path(root) / "discovery.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _save(db, s):
    db.execute("INSERT OR REPLACE INTO session VALUES(1,?)", (encoded(s),))


def _read(db):
    state = json.loads(db.execute("SELECT state FROM session WHERE id=1").fetchone()[0])
    if "ledger_storage" in state.get("contract", {}) and not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='occurrence_packets'"
    ).fetchone():
        raise ValueError("ledger storage differs from contract")
    return state


def _task(s):
    task = artifacts.resolve(s["contract"], s["admission"])
    if s["codec"] != "native":
        codecs = getattr(task, "codecs", {})
        if s["codec"] not in codecs:
            raise ValueError("selected codec is unavailable")
        task = bind_geometry(
            codecs[s["codec"]](task), s["contract"].get("design_type", {})
        )
    return task


def create(
    root,
    c,
    *,
    admission=None,
    development=False,
    mode="discovery",
    driver="marvin",
    seed=0,
    device="cpu",
    prior=None,
    calibration_from=None,
    brief=None,
    floors=None,
    open_ended=False,
):
    validate_contract(c)
    if open_ended and mode != "rehearsal":
        raise ValueError("only a rehearsal can be open-ended")
    if floors is not None:
        if c["discovery_protocol"] != 6 or not development or admission:
            raise ValueError("other floors than the registered ones require an unsigned development campaign")
    if not admission and not development:
        raise ValueError(
            "mathematician approval is required outside explicit development"
        )
    if mode == "rehearsal" and (
        c["discovery_protocol"] != 6
        or not development
        or admission
    ):
        raise ValueError(
            "rehearsal requires an unsigned, development-only protocol 6 campaign"
        )
    if mode not in ("qualification", "discovery", "rehearsal") or driver not in (
        "marvin",
        "deterministic",
    ):
        raise ValueError("unknown mode or driver")
    if device == "cuda" and c["budget"]["gpu_count"] < 1:
        raise ValueError("GPU execution needs an explicit GPU allocation")
    task = artifacts.resolve(c, admission)
    task.validate(artifacts.repair_settings(task), c["constraints"])
    timing = exact.timing(c) if exact.enabled(task, c["discovery_protocol"]) else None
    p = floor_profile(c["discovery_protocol"])
    floor_bytes = None
    if c["discovery_protocol"] == 6:
        from agenticdd.marvin import floor_profiles, numeric, prompt, rehearsal

        grouped = json.loads((prompt.ROOT / "floors.json").read_bytes())
        if floors is not None:
            grouped = floor_profiles.overlay(grouped, *floor_profiles.resolve(floors))
            if mode == "rehearsal":
                if "capture" in c:
                    grouped["status"] += ". Development rehearsal with contract capture. Certification disabled."
                else:
                    grouped["status"] += "; rehearsal: a failed gate is reported and does not stop the run; certification disabled"
        elif mode == "rehearsal":
            grouped = rehearsal.policy(grouped)
        if mode == "rehearsal" or floors is not None:
            floor_bytes = encoded(grouped)
            p = numeric.project(grouped)
    d = source.dimension(task)
    size = source.cardinality(task, c["design_type"])
    finite = size is not None and size < p["enumerate_multiple"] * max(
        p["training_min"], p["training_per_site"] * d
    )
    if c["discovery_protocol"] == 6:
        from agenticdd.marvin import prompt

        _, prompt_receipt = prompt.load(floors=floor_bytes, capture=c.get("capture"))
    root = Path(root).resolve()
    root.mkdir(exist_ok=True, parents=True)
    s = dict(
        revision=0,
        root=str(root),
        started=time.time(),
        contract=c,
        admission=admission,
        campaign=digest([c, seed, mode, str(root)]),
        registered_profile=p.copy(),
        profile=p,
        profile_digest=digest(p),
        waivers=[],
        mode=mode,
        open_ended=bool(open_ended),
        driver=driver,
        device=device,
        seed=seed,
        codec="native",
        dimension=d,
        prior=prior or [],
        phase="prior" if prior else ("enumerate" if finite else "pilot"),
        finite=finite,
        cardinality_upper_bound=size,
        reward_bounds=c["score"].get("bounds"),
        invalid_reward=c["score"]["invalid"],
        pending=None,
        results={},
        history=[],
        exceptions=[],
        blocked=[],
        failures={},
        live_iterations=0,
        capture_attempts=0,
        strategy=None,
        stop_reason=None,
        observed_floors={},
        post_opened=False,
    )
    if timing is not None:
        s["exact_timing"] = timing
        s["fast_numerical"] = getattr(task, "numerical", False) is True
    if lifecycle.version(s):
        if brief is not None:
            s["brief_sha256"] = hashlib.sha256(brief.encode("utf-8")).hexdigest()
            s["mathematician_brief"] = brief
        s.update(
            phase="prior",
            prompt_receipt=prompt_receipt,
            floors=grouped,
            launch_recipe=None,
            frozen_recipe=None,
            marvin_candidates=[],
            pause=None,
        )
    s["codec_choices"] = ["native", *getattr(task, "codecs", {})]
    if c["discovery_protocol"] == 5:
        from agenticdd.sampling.radius import VERSION

        s["radius_selection"] = VERSION
    if calibration_from and not finite:
        with _connect(calibration_from) as prior_db:
            previous = _read(prior_db)["results"].get("pilot", {})
        quote = source.feasibility_quote(s, task, previous)
        s["preflight"] = quote
        if quote["status"] == "estimated_insufficient":
            s.update(
                phase="budget_review",
                stop_reason="estimated_insufficient_budget",
                ended=time.time(),
            )
    with _writer(root), _connect(root, write=True, create=True) as db:
        db.execute("CREATE TABLE session(id INTEGER PRIMARY KEY,state BLOB NOT NULL)")
        ledger.initialize(db, storage=c.get("ledger_storage"))
        if lifecycle.version(s):
            prompt.freeze(root, s["prompt_receipt"], floors=floor_bytes, capture=c.get("capture"))
        db.execute(
            "CREATE TABLE certificates(id INTEGER PRIMARY KEY, objkey TEXT UNIQUE, packet BLOB NOT NULL)"
        )
        db.execute(
            "CREATE TABLE events(revision INTEGER PRIMARY KEY, action TEXT, packet BLOB)"
        )
        _save(db, s)
    return inspect(root)


def actions(s):
    if s.get("pause") or s["pending"] or s.get("ordinary_check") or s["phase"] in TERMINAL:
        return []
    choices = {
        "learnability": ["learnability", "codec"],
        "refit": ["refit", "codec", "acquire"],
        "escalate": ["acquire", "fit", "codec"],
        "live": ["live", "trial", "group_probe", "refit", "move_trial"],
        "capture": ["capture", "refit", "codec"],
        "screen": ["screen", "refit", "codec"],
        "group_probe": ["group_probe", "refit", "move_trial"],
        "pilot": ["pilot", "codec"],
        "fit": ["fit", "codec"],
    }
    result = choices.get(s["phase"], [s["phase"]])
    if lifecycle.version(s):
        if (
            "resamples" in s["profile"]
            and s["phase"] == "capture"
            and s["results"].get("capture", {}).get("decision") == "inconclusive"
        ):
            result = ["acquire", "refit", "codec"]
        if (
            "resamples" in s["profile"]
            and s.get("frozen_recipe")
            and s["phase"] in ("live", "group_probe")
        ):
            result = [a for a in result if a != "refit"] + ["codec", "acquire"]
        if s["phase"] == "recipe":
            return ["recipe", "screen", "refit", "codec"]
        if s["phase"] in ("capture", "group_probe", "live", "screen", "escalate") and s[
            "results"
        ].get("screen"):
            result = [*result, "recipe"]
    return result


def inspect(root):
    with _connect(root) as db:
        db.execute("BEGIN")
        s = _read(db)
        wall, cpu, gpu = db.execute(
            "SELECT COALESCE(SUM(wall),0),COALESCE(SUM(cpu),0),COALESCE(SUM(gpu),0) FROM charges"
        ).fetchone()
        certs, blocked = ledger.certificate_overview(db, s)
        excluded = ledger.historical_exclusions(db, s, blocked)
        extra, params = ledger.public_filter(excluded)
        counts = db.execute("SELECT COUNT(*) FROM occurrences WHERE sealed=0" + extra, params).fetchone()[0]
        if lifecycle.version(s):
            warnings = []
            if excluded:
                warnings.append("Ineligible historical evidence withheld.")
                if s["phase"] == "target_reached" and len(certs) == len(blocked):
                    warnings.append("The recorded target stop has no public certificate.")
            if "report_figures" in s or "figure_exclusions" in s or "report_due" in s:
                from agenticdd.marvin import figures

                try:
                    figures.check_receipt(root, s, excluded, blocked)
                except figures.ExpiredFigures:
                    s.pop("report_figures")
                except (figures.UnavailableFigures, ledger.IneligibleCertificate) as error:
                    s.pop("report_figures", None)
                    warnings.append(str(error) if isinstance(error, figures.UnavailableFigures)
                                    else "Figures withheld because the training corpus includes private evidence.")
            if warnings:
                s["report_warning"] = " ".join(warnings)
            if "exact_timing" in s and (s["phase"] == "interrupted" or s.get("ordinary_check")):
                exact.reconcile(s, db, excluded=excluded)
            elif ("exact" in s and exact._exists(db) and
                    (excluded or exact.needs_redaction(db, ledger.private_keys(s["results"].get("acquire", {}))))):
                wanted = exact.REPORTED if s["phase"] in TERMINAL else 1
                s["exact"] = exact.summary(db, wanted, excluded=excluded)
            elif ((s.get("exact") or {}).get("best") or {}).get("key") in excluded:
                s["exact"] = dict(s["exact"], best=None, owed=True)
        best = ledger.best_by_stage(db, excluded if lifecycle.version(s) else None)
        elapsed = max(0, (s.get("ended") or time.time()) - s["started"])
        budget = s["contract"]["budget"]
        return dict(
            **(
                {
                    "prompt_receipt": s["prompt_receipt"],
                    "pause": s.get("pause"),
                    "launch_recipe": s.get("launch_recipe"),
                    "frozen_recipe": s.get("frozen_recipe"),
                }
                if lifecycle.version(s)
                else {}
            ),
            **({"report_warning": s["report_warning"]} if s.get("report_warning") else {}),
            protocol=s["contract"]["discovery_protocol"],
            revision=s["revision"],
            phase=s["phase"],
            actions=actions(s),
            mode=s["mode"],
            **({"open_ended": "after the FlowTTD minimum the campaign stays open; end it with a reply without tool "
                              "calls whose text begins with FINAL REPORT"} if s.get("open_ended") else {}),
            driver=s["driver"],
            seed=s["seed"],
            codec=s["codec"],
            codecs=s.get("codec_choices", ["native"]),
            preflight=s.get("preflight"),
            dimension=s["dimension"],
            draws=counts,
            pending=s["pending"],
            stop_reason=s["stop_reason"],
            public_certificates=certs[:32],
            public_certificate_count=len(certs) - len(blocked),
            best_by_stage=best,
            **({"exact": s["exact"]} if "exact" in s else {}),
            **({"fast_numerical": s["fast_numerical"]} if "fast_numerical" in s else {}),
            **({"final_check_capacity": s["exact_timing"]["capacity"]} if "exact_timing" in s else {}),
            live_iterations=s["live_iterations"],
            capture_attempts=s["capture_attempts"],
            profile_digest=s["profile_digest"],
            campaign=s["campaign"],
            budget=s["contract"]["budget"],
            measured_seconds=dict(
                actions_wall=wall,
                cpu=cpu,
                gpu=gpu,
                cpu_complete=s.get("cpu_complete", True),
                allocated_cpu=elapsed * budget["cpu_count"],
                allocated_gpu=elapsed * budget["gpu_count"],
            ),
            elapsed_seconds=elapsed,
            results={a: _public(r, a) for a, r in s["results"].items()},
            floors=floor_report(s),
            **(
                {"report_figures": s.get("report_figures")}
                if lifecycle.version(s)
                else {}
            ),
        )


def read_yields(root):
    with _connect(root) as db:
        db.execute("BEGIN")
        s = _read(db)
        blocked = ledger.certificate_overview(db, s)[1] if lifecycle.version(s) else ()
        excluded = ledger.historical_exclusions(db, s, blocked)
        return dict(
            streams=ledger.yields(db, s["reward_bounds"], s["profile"]["children"], excluded=excluded)
        )


def check_capture_purchase(s, settings):
    screen = s["results"]["screen"]
    if s["strategy"] in s["blocked"]:
        raise ValueError(
            "C.escalation requires a changed corpus, architecture or encoding"
        )
    if not screen["resolution_pass"] or not screen["plausible"]:
        raise ValueError(
            "C.promising requires qualified integration and a plausible reward route"
        )
    if screen["inactive"]:
        if s["strategy"] in s["exceptions"]:
            raise ValueError("C.exception already used for this strategy")
        if not str(settings.get("exception_reason") or "").strip():
            raise ValueError(
                "C.activity_fraction requires a recorded reason for one exceptional panel"
            )


def settle_capture(s, r):
    strategy = s["strategy"]
    if r["passed"]:
        s.update(phase="group_probe", post_opened=True)
        s["failures"][strategy] = 0
        return
    bad = r["distance"] > 2 * r["margin"]
    s["failures"][strategy] = s["failures"].get(strategy, 0) + 1 if bad else 0
    if s["failures"][strategy] >= 2 and strategy not in s["blocked"]:
        s["blocked"].append(strategy)
    s["phase"] = "escalate" if strategy in s["blocked"] else "refit"


def _worker(action):
    if action == "move_trial":
        from agenticdd.core import moves

        return moves
    if action in SOURCE:
        return source
    from agenticdd.core import flow

    return flow


def architecture_key(settings):
    model = settings.get("model")
    common = (model, settings.get("width"), settings.get("depth"))
    key = common if model == "ordered" else (*common, settings.get("heads"))
    return (*key, settings["endpoint_skip"]) if "endpoint_skip" in settings else key


def check_group_recipe(s, settings):
    probe = s["results"].get("group_probe", {})
    if not (
        probe.get("passed") or lifecycle.rehearsal(s) and probe.get("complete")
    ) or any(
        settings[k] != probe.get("settings", {}).get(k)
        for k in ("radius", "groups", "children")
    ):
        raise ValueError(
            "N.informative_fraction requires a group_probe of this parent-conditioned recipe"
        )


def _settings(s, task, action, overrides):
    if action not in actions(s):
        raise ValueError(f"stage {s['phase']} permits {actions(s)}, not {action}")
    if not isinstance(overrides, dict):
        raise ValueError("settings must be an object")
    if lifecycle.version(s):
        if action == "recipe":
            return lifecycle.settings(s, task, overrides)
        if action == "capture_verdict":
            return lifecycle.verdict_settings(s, overrides)
        if action in ("capture", "live", "group_probe", "move_trial", "trial"):
            if action == "capture":
                lifecycle.require_capture(s)
            elif (
                not s.get("frozen_recipe")
                or s["frozen_recipe"] != s.get("launch_recipe")
                or not lifecycle.admitted(s)
            ):
                raise ValueError(
                    "capture must pass on the current launch before FlowTTD"
                )
            else:
                lifecycle.local_move_setting(s, s["frozen_recipe"])
                frozen = lifecycle.corruption_setting(s, s["frozen_recipe"], task)
                measured = s["results"]["screen"]["sampler"]
                if frozen != lifecycle.corruption_setting(s, measured, task):
                    raise ValueError("corruption must match the measured and frozen recipe")
    if action == "codec":
        if (
            set(overrides) != {"name"}
            or not isinstance(overrides["name"], str)
            or overrides["name"] == s["codec"]
        ):
            raise ValueError("choose a different registered codec")
        base = artifacts.resolve(s["contract"], s["admission"])
        if overrides["name"] not in {"native", *getattr(base, "codecs", {})}:
            raise ValueError("codec is not registered by the adapter")
        if s["phase"] == "escalate":
            reference = s.get("encoding_reference") or encoding_reference(
                s["results"].get("acquire", {}).get("training", [])
            )
            alternate = (
                base
                if overrides["name"] == "native"
                else base.codecs[overrides["name"]](base)
            )
            before = categorical_signature(task, reference)
            after = categorical_signature(alternate, reference)
            if before is None or after is None or before == after:
                raise ValueError(
                    "C.escalation requires evidence of a materially different encoding"
                )
        return overrides
    if action == "prior":
        if overrides:
            raise ValueError("prior import has no settings")
        return {}
    overrides = dict(overrides)
    reason = overrides.pop("exception_reason", None) if action == "capture" else None
    work = _worker(action)
    settings = {**work.defaults(action, s, task), **overrides}
    if action == "acquire" and "train_per_run_max" in s["profile"]:
        settings = work.validate(action, s, task, overrides)
    else:
        work.validate(action, s, task, settings)
    if action in ("live", "trial"):
        if lifecycle.version(s) and action == "live":
            frozen = s["frozen_recipe"]
            probe = s["results"].get("group_probe", {})
            comparison = {
                **frozen,
                **{k: settings[k] for k in lifecycle.RECIPE if k in settings},
            }
            tested = {
                **frozen,
                **{
                    k: probe.get("settings", {}).get(k, frozen[k])
                    for k in lifecycle.RECIPE
                },
            }
            if (comparison != frozen or tested != frozen
                    or probe.get("settings", {}).get("corruption") != frozen.get("corruption")):
                raise ValueError(
                    "live requires the frozen launch recipe and a group probe at that recipe"
                )
            check_group_recipe(s, settings)
        elif lifecycle.version(s) and action == "trial":
            if not s["results"].get("group_probe", {}).get("passed"):
                raise ValueError("trial requires a passing informative-group probe")
        else:
            check_group_recipe(s, settings)
    if action == "capture" and not lifecycle.version(s):
        check_capture_purchase(s, dict(exception_reason=reason))
        if reason:
            settings["exception_reason"] = reason
    if action == "acquire" and s.get("frozen_recipe") and "resamples" in s["profile"]:
        size = len(s["results"]["acquire"]["training"])
        if settings["training_size"] <= size:
            raise ValueError(
                f"new data must increase training_size above {size} after capture"
            )
    if action == "acquire" and s.get("source_share") is not None:
        if s["source_share"] != settings["share"]:
            raise ValueError("S.share is frozen at first source allocation")
        larger = "train_per_run_max" in s["profile"] and settings[
            "training_size"
        ] > len(s["results"].get("acquire", {}).get("training", []))
        if (
            not larger
            and s["phase"] in ("escalate", "refit")
            and settings["evaluations_per_root"] <= s.get("source_length", 0)
        ):
            raise ValueError("C.escalation requires longer optimizer runs")
    if action == "fit" and s["phase"] == "escalate":
        last = s["results"].get("refit", s["results"]["fit"])["settings"]
        if architecture_key(settings) == architecture_key(last):
            raise ValueError("C.escalation requires a different model architecture")
    return settings


def _hydrate(db, s, action):
    if lifecycle.version(s) and action == "acquire":
        s["public_keys_before_acquire"] = [
            key for (key,) in db.execute("SELECT key FROM classes WHERE sealed=0")
        ]
    if action == "fit" and "train_per_run_max" in s["profile"]:
        # The first fit reads the selected corpus and eligible priors only.
        return
    if action in FLOW or action == "move_trial":
        # All public representatives remain in the database; the model selects its own corpus.
        lineage = lifecycle.version(s) and action == "live" and "parent_selection" in s["contract"]
        s["eligible_rows"] = ledger.eligible(db, occurrences=lineage)
        if lineage:
            saved = s["results"].get("live", {}).get("_parent_state", {})
            s["_representatives"] = ledger.representatives(
                db, saved, s["eligible_rows"], set(s.get("refuted_keys", ()))
            )


def _research_recipe(s, task, action, overrides):
    if action not in ("fit", "refit", "trial", "live") or action not in actions(s):
        return _settings(s, task, action, overrides), None
    if not isinstance(overrides, dict):
        raise ValueError("settings must be an object")
    if lifecycle.version(s) and "advice_id" not in overrides:
        return _settings(s, task, action, overrides), None
    suggestion = _worker(action).advise(action, s, task)
    if lifecycle.version(s):
        ident = lifecycle.advice_id(s, action, suggestion)
        suggestion["advice_id"] = ident
        if "advice_id" in overrides:
            if overrides != {"advice_id": ident}:
                raise ValueError("SMAC3 advice_id mismatch or conflicting overrides")
            overrides = {}
    suggested = dict(suggestion["settings"])
    if action in ("trial", "live") and not lifecycle.version(s):
        evidence = s["results"]["group_probe"]["settings"]
        suggested.update(
            {key: evidence[key] for key in ("radius", "groups", "children")}
        )
    return _settings(s, task, action, {**suggested, **overrides}), suggestion


def capture_quote(state, task, settings, available):
    from agenticdd.sampling.sampling import preview_quote

    quote = preview_quote(state, task, settings)
    estimate = quote["estimated_seconds"]
    reason = None
    if not quote["can_pass"]:
        reason = "insufficient_independent_replicates"
    elif estimate is None:
        reason = "paired_timing_unavailable"
    elif estimate > available:
        reason = "formal_capture_time"
    scope = [
        state["campaign"],
        state["revision"],
        state["strategy"],
        settings["draws"],
        quote["attempt"],
    ]
    return {
        **quote,
        "quote_scope": digest(scope),
        "available_seconds": max(0, available),
        "can_purchase": reason is None,
        "limiting_reason": reason,
    }


def preview(root, action, settings, revision):
    with _connect(root) as db:
        s = _read(db)
        if revision != s["revision"]:
            raise ValueError("stale campaign revision")
        _hydrate(db, s, action)
        task = _task(s)
        chosen, suggestion = _research_recipe(s, task, action, settings)
        info = (
            lifecycle.price(s, action, chosen, _budget(s, db, action, chosen))
            if lifecycle.version(s)
            else {}
        )
        if action == "screen" and s.get("radius_selection"):
            from agenticdd.sampling import radius
            from agenticdd.core.flow import _fit

            info["radius_sweep"] = radius.quote(
                chosen, _fit(s), s["results"].get("pilot", {})
            )
            info["radius_sweep"]["available_screen_seconds"] = max(
                0.0, _budget(s, db, action, chosen)
            )
        if action == "capture" and s["contract"]["discovery_protocol"] == 5:
            info["precision_quote"] = capture_quote(
                s, task, chosen, _budget(s, db, action, chosen)
            )
        return dict(
            **info,
            revision=revision,
            action=action,
            settings=chosen,
            smac3=suggestion,
        )


def _reserved_wall(s):
    if s["post_opened"] or s["finite"]:
        return 0.0
    return s["contract"]["budget"]["wall_seconds"] * s["profile"]["post_share_min"]


def _budget(s, db, action, settings):
    b = s["contract"]["budget"]
    p = s["profile"]
    elapsed = max(0, time.time() - s["started"])
    wall = b["wall_seconds"]
    available = wall - elapsed - _reserved_wall(s)
    if lifecycle.version(s):
        available = lifecycle.budget(s, db, action, settings, available)
    if p.get("version") == 5 and not s["post_opened"] and not s["finite"]:
        from agenticdd.sampling.budgets import pre_capture_allowance

        available = pre_capture_allowance(db, s, action, settings, available)
    if action in ("acquire", "pilot"):
        key = "pilot_share_max" if action == "pilot" else None
        share = p[key] if key else settings["share"]
        spent = db.execute(
            "SELECT COALESCE(SUM(wall),0) FROM charges WHERE stage=?", (action,)
        ).fetchone()[0]
        available = min(available, wall * share - spent)
    return available


class PublicTarget(Exception):
    pass


def _raw_object(task, raw):
    if hasattr(task, "native_raw"):
        return _raw_object(task.base, task.native_raw(raw))
    if task.name == "sign-determinant":
        return {
            "matrix": [
                [int(x) if type(x) in (float, int) and x in (-1, 1) else x for x in r]
                for r in raw
            ]
        }
    if task.name == "h-vector":
        return {"heights": list(raw[0])}
    if hasattr(task, "decode"):
        return task.decode(raw)
    if task.name == "unit-cube-packing":
        from agenticdd.problems import GRID, _raw

        return {
            "centers_ticks": [
                [round(x * GRID) for x in point] for point in _raw(raw, task.shape).T
            ]
        }
    raise ValueError("protocol 4 adapters require raw object decoding before repair")


def _verification(task, obj, s):
    row = verified(task, obj, s["invalid_reward"])
    if row["valid"] and not task.admissible(obj, s["contract"]["constraints"]):
        return dict(
            row,
            valid=False,
            key=None,
            score=s["invalid_reward"],
            witness={"reason": "constraints"},
        )
    if s["reward_bounds"] is not None and not score_value(
        s["reward_bounds"][0]
    ) <= score_value(row["score"]) <= score_value(s["reward_bounds"][1]):
        raise ValueError("verified score outside mathematical score range")
    return row


def _verify_proposal(task, raw, seed, state):
    """Use exactly the same host verification and registered repair in data workers."""
    initial = _raw_object(task, raw)
    before = _verification(task, initial, state)
    obj = task.repair(deepcopy(raw), artifacts.repair_settings(task), seed)
    after = _verification(task, obj, state) if obj != initial else before.copy()
    return initial, before, obj, after


def _observer(db, s, task, action, recipe_id, remaining, independent=None):
    seen = 0
    storage = s["contract"].get("ledger_storage")
    target = s["contract"]["target"]
    private = None
    conflicts = None

    def observe(
        raw,
        seed,
        *,
        stage,
        recipe=recipe_id,
        origin=None,
        sealed=False,
        preverified=None,
    ):
        nonlocal seen, private, conflicts
        if remaining() <= 0:
            raise TimeoutError("physical budget exhausted")
        origin = origin or {}
        if lifecycle.version(s):
            origin = {
                **origin,
                "block_revision": s["revision"] + 1,
                **({"attempt": s["capture_attempts"]} if stage == "capture" else {}),
            }
        if action in FLOW or action == "move_trial":
            recipe = recipe_id + "/" + recipe
        # A writer owns the action. New observations of these private keys
        # stay sealed, so the set of old public conflicts cannot grow.
        if conflicts is None:
            conflicts = ledger.session_private_keys(db, public_owners_only=True) if lifecycle.version(s) else ()
        if stage == "move_trial" and origin.get("move_failure"):
            row = dict(
                raw=raw,
                raw_object=origin.get("proposed_object"),
                raw_valid=False,
                raw_key=None,
                raw_score=s["invalid_reward"],
                repair_seed=seed,
                repair_changed=False,
                submitted=None,
                repair_reason="move_failure",
                stage=stage,
                recipe=recipe,
                origin=origin,
                sealed=sealed,
                valid=False,
                key=None,
                object=None,
                score=s["invalid_reward"],
                witness={"reason": origin["move_failure"]},
            )
            ledger.append(db, row, batch_start=(seen % 128 == 0), conflicts=conflicts, storage=storage)
            seen += 1
            return row
        if preverified is not None:
            if action != "acquire" or stage != "acquire":
                raise ValueError(
                    "only host data workers return preverified optimizer observations"
                )
            initial, before, obj, row = preverified
        elif stage in ("prior", "enumerate", "pilot"):
            initial = (
                deepcopy(origin["object"])
                if stage in ("prior", "enumerate")
                else _raw_object(task, raw)
            )
            before = _verification(task, initial, s)
            obj, row = initial, before.copy()
        else:
            initial, before, obj, row = _verify_proposal(task, raw, seed, s)
        changed = initial != obj
        row.update(
            raw=raw,
            raw_object=initial,
            raw_valid=before["valid"],
            raw_key=before["key"],
            raw_score=before["score"],
            repair_seed=seed,
            repair_changed=changed,
            submitted=obj,
            repair_reason=("registered adapter repair" if changed else "unchanged"),
            stage=stage,
            recipe=recipe,
            origin=origin,
            sealed=sealed,
        )
        if lifecycle.version(s):
            from agenticdd.marvin.tools import category

            row["design_origin"] = category(stage, origin)
        target_candidate = (
            not lifecycle.rehearsal(s)
            and row["valid"]
            and not row["sealed"]
            and score_value(row["score"]) >= score_value(target)
        )
        radius_slot = (
            stage == "screen"
            and s.get("radius_selection")
            and "radius_launch" in origin
        )
        atomic = radius_slot or (
            target_candidate and s["contract"].get("discovery_protocol") in (5, 6)
        )
        if radius_slot and not db.in_transaction:
            # Keep the slot, certificate and its streamed charge in one outer transaction.
            db.execute("BEGIN")
        deferred = None
        if atomic:
            db.execute("SAVEPOINT target_certificate")
        try:
            if lifecycle.version(s) and (private is None or target_candidate):
                private = ledger.private_keys(s["results"].get("acquire", {}))
            if private and row["key"] in private:
                # A session-private observation stays private even in rehearsal.
                row["sealed"] = True
            oid = ledger.append(db, row, batch_start=(seen % 128 == 0), conflicts=conflicts, storage=storage)
            # The provisional decision above only reserves the savepoint.
            # append has now applied the first representative's seal.
            if target_candidate and lifecycle.version(s):
                target_candidate = not row["sealed"] and row["key"] not in private
            if radius_slot:
                from agenticdd.sampling.radius import Store

                Store.seal_draw(db, oid, row)
            seen += 1
            if target_candidate:
                # One independent certificate per newly attained equivalence class.
                prior = db.execute(
                    "SELECT id FROM certificates WHERE objkey=?", (row["key"],)
                ).fetchone()
                if prior and lifecycle.version(s):
                    ledger.check_certificate(db, row["key"], private)
                if prior is None:
                    training = s["results"].get("acquire", {}).get("training", [])
                    imported_keys = {
                        r.get("key") for r in s["prior"] if isinstance(r, dict)
                    }
                    novelty = {
                        "in_prior": stage == "prior" or row["key"] in imported_keys,
                        "in_fitted_corpus": any(
                            r["key"] == row["key"] for r in training
                        ),
                    }
                    fits = [s["results"].get(k, {}) for k in ("fit", "refit")]
                    current = max(
                        (r for r in fits if r.get("corpus")),
                        key=lambda r: r.get("revision", -1),
                        default={},
                    )
                    if lifecycle.version(s):
                        from agenticdd.core import flow

                        current = flow._fit(s)
                    if action == "live" and origin.get("supervised_corpus") and "resamples" in s["profile"]:
                        current = {"corpus": origin["supervised_corpus"]}
                    if current.get("corpus"):
                        corpusfile = Path(s["root"]) / "fit-corpora" / current["corpus"]
                        if (
                            digest(json.loads(corpusfile.read_bytes()))
                            != current["corpus"]
                        ):
                            raise ValueError("fitted corpus digest mismatch")
                        novelty["in_fitted_corpus"] = any(
                            r["key"] == row["key"]
                            for r in json.loads(corpusfile.read_bytes())
                        )
                    fast = exact.enabled(task, s["contract"].get("discovery_protocol"))
                    cert = dict(
                        **(
                            {
                                "design_origin": row["design_origin"],
                                "flowttd_result": stage == "live"
                                and recipe.rsplit("/", 1)[-1] == "learned",
                            }
                            if lifecycle.version(s)
                            else {}
                        ),
                        novelty=novelty,
                        object=obj,
                        score=row["score"],
                        key=row["key"],
                        witness=row["witness"],
                        raw=raw,
                        raw_object=initial,
                        raw_valid=before["valid"],
                        repair_seed=seed,
                        repair_changed=changed,
                        change=dict(before=initial, after=obj) if changed else None,
                        repair_reason=row["repair_reason"],
                        origin=origin,
                        stage=stage,
                        recipe=recipe,
                        occurrence=oid,
                        **({"fast_reward": True} if fast else {}),
                        codec=s["codec"],
                        revision=s["revision"],
                        contract_sha256=digest(s["contract"]),
                    )
                    if fast:
                        target_candidate = False
                        if exact.known(db, row["key"]) != "refuted" and not any(
                                item["key"] == row["key"] for item in certificates.pending(db)):
                            certificates.defer(db, cert)
                            deferred = cert
                    else:
                        check = independent(obj) if independent else artifacts.independent(
                            s["contract"], s["admission"], task, obj)
                        if check != {k: row[k] for k in ("valid", "key", "score")}:
                            raise ValueError("independent target replay disagrees")
                        cert["independent"] = check
                        db.execute(
                            "INSERT INTO certificates(objkey,packet) VALUES(?,?)",
                            (row["key"], encoded(cert)),
                        )
        except BaseException:
            if atomic:
                db.execute("ROLLBACK TO target_certificate")
            raise
        finally:
            if atomic:
                db.execute("RELEASE target_certificate")
        if deferred is not None:
            replay = independent or (lambda design: artifacts.independent(
                s["contract"], s["admission"], task, design, timeout=remaining()))
            target_candidate = certificates.attempt(db, s, deferred, replay, remaining)
        if target_candidate and not row["sealed"] and s["mode"] == "discovery":
            raise PublicTarget(stage)
        if stage == "live" and lifecycle.version(s) and "parent_selection" in s["contract"]:
            row["_occurrence"] = oid
        return row

    return observe


def _bind_fit_strategy(s, task, settings):
    corpus = s["results"]["acquire"]["training"]
    if not s.get("encoding_reference"):
        s["encoding_reference"] = encoding_reference(corpus)
    reference = s["encoding_reference"]
    stamp = categorical_signature(task, reference)
    architecture = architecture_key(settings)
    keys = [r["key"] for r in corpus]
    family = digest([sorted(set(keys)), architecture])
    relatives = s.setdefault("encoding_strategies", {}).setdefault(family, {})
    # Carry name-based restrictions from a previously started v4 campaign.
    # Older immutable event receipts remain replayable with their original IDs.
    for name in s.get("codec_choices", [s["codec"]]):
        legacy = digest([name, keys, architecture])
        if (
            legacy not in s["blocked"]
            and legacy not in s["exceptions"]
            and legacy not in s["failures"]
        ):
            continue
        old_stamp = (
            stamp
            if name == s["codec"]
            else categorical_signature(_task({**s, "codec": name}), reference)
        )
        modern = digest([family, old_stamp])
        relatives[modern] = old_stamp
        for field in ("blocked", "exceptions"):
            if legacy in s[field]:
                s[field].remove(legacy)
                if modern not in s[field]:
                    s[field].append(modern)
        if legacy in s["failures"]:
            s["failures"][modern] = max(
                s["failures"].get(modern, 0), s["failures"].pop(legacy)
            )

    strategy = digest([family, stamp])
    relatives[strategy] = stamp
    # Incomparable encodings cannot establish material change. An unknown
    # stamp conservatively shares restrictions in either direction.
    related = [
        k for k, v in relatives.items() if stamp is None or v is None or v == stamp
    ]
    for field in ("blocked", "exceptions"):
        if strategy not in s[field] and any(k in s[field] for k in related):
            s[field].append(strategy)
    if any(k in s["failures"] for k in related):
        s["failures"][strategy] = max(s["failures"].get(k, 0) for k in related)
    s["strategy"] = strategy
    return dict(
        method="categorical-site-partitions-v1",
        reference_count=len(reference),
        reference_keys=digest([r["key"] for r in reference]),
        signature=stamp,
    )


def _transition(s, action, settings, result, old_phase, *, task=None):
    if lifecycle.version(s):
        if action in ("capture", "capture_verdict") and "capture" in s["contract"] and result.get("complete"):
            if not lifecycle.current_panel(s):
                raise ValueError("capture requires a complete current panel")
            if action == "capture_verdict":
                s["phase"] = lifecycle.VERDICTS[result["verdict"]]
                if result["verdict"] == "launch":
                    s.update(post_opened=True, frozen_recipe=deepcopy(s["launch_recipe"]))
                return
            if s["contract"]["capture"] == "evidence":
                s["phase"] = "capture_verdict"
                return
        if action == "recipe":
            if result.get("complete"):
                lifecycle.commit_recipe(s, settings)
                return
        if (
            action == "capture"
            and "resamples" in s["profile"]
            and result.get("decision") == "inconclusive"
        ):
            s["phase"] = "capture"
            return
        if result.get("complete", True):
            if action == "acquire" and "resamples" in s["profile"]:
                lifecycle.withdraw(s, weights=True)
                for name in ("fit", "refit", "learnability"):
                    s["results"].pop(name, None)
            if action in ("fit", "refit", "codec"):
                lifecycle.withdraw(s, weights=True)
                if action == "codec":
                    for k in ("fit", "refit", "learnability"):
                        s["results"].pop(k, None)
            if action == "screen":
                if s.get("frozen_recipe") is None:
                    s["phase"] = (
                        (
                            "capture"
                            if s.get("launch_recipe")
                            and lifecycle.measured_recipe(s) == s["launch_recipe"]
                            else "recipe"
                        )
                        if lifecycle.screen_ready(s, result)
                        else "screen"
                    )
                return
            if action == "capture":
                if (
                    "histogram_test" in s["profile"]
                    and result.get("decision") == "inconclusive"
                ):
                    s["phase"] = "capture"
                    return
                scope = lifecycle.escalation_scope(s)
                if result["passed"] or (lifecycle.rehearsal(s) and "capture" not in s["contract"]):
                    if lifecycle.rehearsal(s) and not result["passed"]:
                        result["rehearsal_continuation"] = True
                    s.update(
                        phase="group_probe",
                        post_opened=True,
                        frozen_recipe=deepcopy(s["launch_recipe"]),
                    )
                    s["failures"][scope] = 0
                else:
                    s["failures"][scope] = s["failures"].get(scope, 0) + 1
                    if (
                        s["failures"][scope]
                        >= s["floors"]["capture"]["escalation_after_failed_panels"]
                    ):
                        s["blocked"].append(scope)
                        s["phase"] = "escalate"
                    else:
                        s["phase"] = "refit"
                return
    if action == "live":
        s["live_iterations"] += result.get("iterations", 0)
    if action == "group_probe":
        result["settings"] = settings
        if "corruption" in result:
            result["settings"] = dict(settings, corruption=result["corruption"])
    if action == "move_trial" and result.get("reason") != "physical_budget":
        return
    if not result.get("complete", True):
        if action == "learnability" and result.get("warning"):
            s["phase"] = "learnability"
        elif action == "acquire" and result.get("reason") in ("program_runs_done", "program_failed", "program_runs_needed"):
            # Runs of Marvin's program were added; the data stage stays open for more runs or for Nevergrad.
            s["phase"] = "acquire"
        else:
            s.update(
                phase="budget_review",
                stop_reason=result.get("reason", "insufficient_budget"),
            )
        return
    if action == "prior":
        s["phase"] = "enumerate" if s["finite"] else "pilot"
    elif action == "enumerate":
        s.update(phase="enumerated", stop_reason="exact_enumeration")
    elif action == "pilot":
        s["phase"] = "acquire"
    elif action == "acquire":
        s["source_length"] = settings["evaluations_per_root"]
        s["phase"] = "learnability"
    elif action == "learnability":
        s["phase"] = "fit"
    elif action in ("fit", "refit"):
        result["encoding_evidence"] = _bind_fit_strategy(s, task or _task(s), settings)
        s["phase"] = "escalate" if s["strategy"] in s["blocked"] else "screen"
    elif action == "screen":
        s["phase"] = (
            ("capture" if result["resolution_pass"] else "screen")
            if result["plausible"]
            else "refit"
        )
    elif action == "capture":
        settle_capture(s, result)
    elif action == "group_probe":
        if result["passed"] or lifecycle.rehearsal(s):
            s["phase"] = "live"
        else:
            s["phase"] = "group_probe" if "resamples" in s["profile"] else "refit"
    elif action == "trial":
        s["phase"] = "live"
    elif action == "live":
        if s["live_iterations"] >= s["profile"]["live_iterations"] and lifecycle.ends_at_minimum(s):
            s.update(phase="qualified", stop_reason="capture_and_live_minimum")
        elif (
            "resamples" not in s["profile"]
            and s["live_iterations"] % s["profile"]["refit_interval"] == 0
        ):
            s["phase"] = "refit"
        else:
            s["phase"] = "live"


def _measurements(s, action, cfg, r):
    measurements = s["observed_floors"]
    direct = {
        "width": "width",
        "depth": "depth",
        "steps": "steps",
        "children": "children",
        "groups": "groups",
    }
    for field, name in direct.items():
        if field in cfg:
            measurements[name] = cfg[field]
    if action in ("fit", "refit"):
        measurements.update(
            batch_min=cfg["batch_size"],
            validation_block_min=cfg["block_updates"],
            **(
                {
                    "validation_patience_min": cfg["patience"],
                    "validation_relative_tolerance_max": cfg["relative_tolerance"],
                }
                if not lifecycle.version(s)
                else {}
            ),
        )
        n = r.get("examples_processed", 0)
        measurements[action + "_updates"] = r.get("updates")
        count = r.get("training_rows") or len(s["results"]["acquire"]["training"])
        measurements[action + "_passes"] = n / count if count else None
        measurements["batch_fraction_max"] = (
            cfg["batch_size"] / count if count else None
        )
    if action == "enumerate":
        measurements["enumerate_multiple"] = s["cardinality_upper_bound"] / max(
            s["profile"]["training_min"],
            s["profile"]["training_per_site"] * s["dimension"],
        )
    if action == "pilot":
        measurements["post_share_min"] = s["profile"]["post_share_min"]
        measurements.update(
            chance_valid_min=r.get("valid_objects"),
            pilot_evaluations_min=r.get("evaluations"),
            pilot_share_max=r.get("elapsed_seconds", 0)
            / s["contract"]["budget"]["wall_seconds"],
        )
    if action == "acquire":
        ntrain = len(r.get("training", []))
        nhold = len(r.get("holdout", []))
        d = s["dimension"]
        run_length = r.get("actual_min_run_evaluations")
        measurements.update(
            training_per_site=ntrain / d,
            run_evaluations_per_site=run_length / d if run_length else None,
            holdout_fraction=nhold / ntrain if ntrain else None,
            elite_fraction=(ntrain - r.get("marvin_training_count", 0))
            / r["distinct_eligible"]
            if r.get("distinct_eligible")
            else None,
            chance_quantile=s["profile"]["chance_quantile"],
            source_share_default=cfg["share"],
            source_share_min=cfg["share"],
            source_share_max=cfg["share"],
            run_evaluations_min=run_length,
            training_min=len(r.get("training", [])),
            holdout_min=len(r.get("holdout", [])),
            run_fraction_max=r.get("max_run_fraction"),
        )
    if action == "screen":
        measurements.update(
            screen_draws=cfg["draws"], activity_fraction=r.get("activity_fraction")
        )
    if action == "capture":
        measurements["panel_draws"] = {
            "reserved": cfg["draws"],
            "observed": r.get("draws", 0),
        }
    if action == "group_probe":
        measurements["informative_fraction"] = r.get("informative_fraction")
    if action == "live":
        measurements["live_iterations"] = s["live_iterations"]
        measurements["refit_interval"] = s["profile"]["refit_interval"]
    if action == "trial":
        measurements["trial_iterations"] = r.get("iterations")
        measurements["trusted_trials"] = r.get("observed_trials")


class StreamMeter:
    """Assign each exclusive interval of measured work to its active stream."""

    def __init__(self, db, gpu_count, wall, cpu, default):
        self.db = db
        self.gpu_count = gpu_count
        self.wall, self.cpu = wall, cpu
        self.last = self.default = default
        self.row_ids = {}

    def tick(self, stream):
        wall, cpu = time.perf_counter(), _cpu()
        seconds = wall - self.wall
        delta = (seconds, cpu - self.cpu, self.gpu_count * seconds)
        if stream in self.row_ids:
            self.db.execute(
                "UPDATE charges SET wall=wall+?, cpu=cpu+?, gpu=gpu+? WHERE rowid=?",
                (*delta, self.row_ids[stream]),
            )
        else:
            self.row_ids[stream] = self.db.execute(
                "INSERT INTO charges VALUES(?,?,?,?,?)", (*stream, *delta)
            ).lastrowid
        self.wall, self.cpu, self.last = wall, cpu, stream


def charge_unsettled_time(db, pending, stage, reason, wall, cpu, gpu_count):
    """Keep acknowledged stream measurements, then book only the remaining time."""
    paid_wall = paid_cpu = 0.0
    before = (pending or {}).get("charge_rowid_before_action")
    if before is not None:
        # The writer lock gives each invocation a disjoint suffix of charge rows.
        paid_wall, paid_cpu = db.execute(
            "SELECT COALESCE(SUM(wall),0),COALESCE(SUM(cpu),0) FROM charges WHERE rowid>?",
            (before,),
        ).fetchone()
    wall = max(wall, paid_wall)
    cpu = max(cpu, paid_cpu)
    tail = wall - paid_wall
    db.execute(
        "INSERT INTO charges VALUES(?,?,?,?,?)",
        (stage, reason, tail, cpu - paid_cpu, gpu_count * tail),
    )
    return wall, cpu


def _stream_arm(state, action, cfg, recipe, origin):
    """Match the observation and its charge without altering the requested launch receipt."""
    if not lifecycle.version(state) or not isinstance(origin, dict):
        return recipe
    if action == "screen" and origin.get("corruption") == "exact-count":
        return f"count-{origin['corruption_count']}/{recipe}"
    if action == "move_trial" and "corruption" in origin:
        from agenticdd.flow.discrete import effective_recipe

        sampler = effective_recipe(state["results"]["screen"]["sampler"])
        label = digest([origin["checkpoint"], sampler, origin["effective_radius"],
                        cfg["program"], cfg["hypothesis"]])[:16]
        return f"{label}/{origin['arm']}"
    return recipe


def _stream_recipe(state, task, action, settings):
    if settings.get("optimizer"):
        return settings["optimizer"]
    cfg = {k: v for k, v in settings.items() if k != "exception_reason"}
    if lifecycle.version(state) and action in ("screen", "capture", "trial", "group_probe", "live", "move_trial"):
        launch = cfg if action == "screen" else state.get("launch_recipe") or {}
        if "corruption" in launch:
            from agenticdd.flow.discrete import effective_recipe

            cfg["corruption"] = launch["corruption"]
            if cfg["corruption"] == "exact-count" and "radius" not in cfg:
                cfg["radius"] = launch["radius"]
            cfg = effective_recipe(cfg, len(task.categorical_sizes))
    return digest(cfg)[:16]


def advance(
    root,
    action,
    overrides,
    revision,
    *,
    invocation_id=None,
    supervisor_started=None,
    hard_deadline=None,
):
    with _writer(root), _connect(root, write=True) as db, ExitStack() as resources:
        s = _read(db)
        if revision != s["revision"]:
            raise ValueError("stale campaign revision")
        task = _task(s)
        if exact.enabled(task, s["contract"]["discovery_protocol"]) and "exact_timing" not in s:
            s["exact_timing"] = exact.timing(s["contract"])
            s["fast_numerical"] = getattr(task, "numerical", False) is True
        if "exact_timing" in s:
            s["refuted_keys"] = exact.refuted_keys(db)
        _hydrate(db, s, action)
        cfg, suggestion = _research_recipe(s, task, action, overrides)
        old_phase = s["phase"]
        allowed = _budget(s, db, action, cfg)
        protected_wall_seconds = _reserved_wall(s)
        cpu_count = s["contract"]["budget"]["cpu_count"]
        gpu_count = s["contract"]["budget"]["gpu_count"]
        w0 = time.perf_counter()
        c0 = _cpu()
        meter_start = w0
        meter_cpu = c0
        cooperative_deadline = math.inf
        if supervisor_started is not None:
            # The public supervisor launches a fresh interpreter. Its startup,
            # adapter admission and recipe time all consume this stage's share.
            meter_start -= max(0.0, time.monotonic() - supervisor_started)
            meter_cpu = 0.0
            limit = hard_deadline - supervisor_started
            cooperative_deadline = hard_deadline - min(0.1, 0.02 * limit)

        def remaining():
            return max(
                0.0,
                min(
                    allowed - (time.perf_counter() - w0),
                    allowed - (_cpu() - c0) / cpu_count,
                    cooperative_deadline - time.monotonic(),
                ),
            )

        quote = None
        if action == "capture" and s["contract"]["discovery_protocol"] == 5:
            quote = capture_quote(s, task, cfg, max(0, min(allowed, remaining())))
        blocked_quote = quote is not None and not quote["can_purchase"]
        if action == "acquire":
            s["source_share"] = cfg["share"]
        opt_in = action == "capture" and "capture" in s["contract"]
        if action == "capture" and not blocked_quote and (not opt_in or allowed > 0):
            s["capture_attempts"] += 1
            if opt_in:
                lifecycle.withdraw(s)
            if s["results"]["screen"].get("inactive"):
                s["exceptions"].append(s["strategy"])
        s["pending"] = dict(
            invocation_id=invocation_id,
            action=action,
            revision=revision,
            started=time.time() - (w0 - meter_start),
            settings=cfg,
            allowed_seconds=allowed,
            charge_rowid_before_action=db.execute(
                "SELECT COALESCE(MAX(rowid),0) FROM charges"
            ).fetchone()[0],
        )
        if opt_in and allowed > 0:
            from agenticdd.marvin.capture_process import allocation

            s["pending"]["capture_allocation"] = allocation(s["capture_attempts"])
        known_keys = s.pop("public_keys_before_acquire", None)
        hydrated = s.pop("eligible_rows", [])
        representatives = s.pop("_representatives", None)
        _save(db, s)
        db.commit()
        if known_keys is not None:
            s["public_keys_before_acquire"] = set(known_keys)
        s["eligible_rows"] = hydrated
        if representatives is not None:
            s["_representatives"] = representatives
        # Validate outgoing figure inputs after reserving the action so the
        # meter includes the check exactly once, even on a supervised call.
        retire_figures = False
        if (lifecycle.version(s) and s.get("report_figures") and action != "live"
                and (action in ("acquire", "fit", "refit", "codec") or "exact_timing" in s)):
            from agenticdd.marvin import figures

            retire_figures = figures.can_retire(root, db, s)
        recipe = _stream_recipe(s, task, action, cfg)
        independent = None
        if "exact_timing" not in s and s["mode"] == "qualification" and s["contract"]["discovery_protocol"] in (
            5,
            6,
        ):
            independent = artifacts.qualification_checker(
                resources, s["contract"], s["admission"], task
            )
        verify_draw = _observer(db, s, task, action, recipe, remaining, independent)
        meter = StreamMeter(db, gpu_count, meter_start, meter_cpu, (action, recipe))
        observed = 0
        pace = CommitPace(COMMIT_SECONDS)

        def observe(
            raw,
            seed,
            *,
            stage,
            recipe="default",
            origin=None,
            sealed=False,
            preverified=None,
        ):
            nonlocal observed
            recipe = _stream_arm(s, action, cfg, recipe, origin)
            stream_recipe = (
                meter.default[1] + "/" + recipe
                if action in FLOW or action == "move_trial"
                else recipe
            )
            try:
                return verify_draw(
                    raw,
                    seed,
                    stage=stage,
                    recipe=recipe,
                    origin=origin,
                    sealed=sealed,
                    preverified=preverified,
                )
            finally:
                meter.tick((stage, stream_recipe))
                observed += 1
                # A supervised stage may be killed at its deadline, and what is committed survives. Committing
                # every design made the stage wait for the disk (four fsyncs each, far more on a network file
                # system), so commit by time: a kill loses at most COMMIT_SECONDS of verified designs.
                if pace.due(time.monotonic()) if invocation_id is not None else observed % 128 == 0:
                    db.commit()

        if action == "acquire" and "train_per_run_max" in s["profile"]:

            def source_owner(key):
                # The first verified occurrence owns the class for the entire campaign,
                # including optimizer observations discarded by the per-run elite cap.
                return ledger.source_owner(db, key, s["contract"].get("ledger_storage"))

            observe.source_owner = source_owner

        error = None
        try:
            if blocked_quote:
                result = dict(
                    complete=False, reason=quote["limiting_reason"], purchased=False
                )
            elif allowed <= 0:
                result = dict(
                    complete=False, reason="physical_budget_or_protected_reserve"
                )
            elif action == "recipe":
                result = {"complete": True, "launch_recipe": cfg}
            elif action == "capture_verdict":
                result = ledger.capture_verdict(db, cfg)
            elif action == "prior":
                imported = []
                for i, obj in enumerate(s["prior"]):
                    row = observe(
                        task.encode(obj),
                        i,
                        stage="prior",
                        origin={"object": obj, "source": "imported"},
                    )
                    if not row["valid"]:
                        raise ValueError("invalid imported prior design")
                    imported.append(
                        {k: row[k] for k in ("object", "key", "score", "valid")}
                    )
                s["prior"] = imported
                result = dict(complete=True, rows=len(imported))
            elif action == "codec":
                prev = s["codec"]
                s["codec"] = cfg["name"]
                newtask = _task(s)
                sample = s["results"].get("acquire", {}).get("training", [])[:32]
                if not sample:
                    obj = task.repair(
                        task.prior(s["seed"]),
                        artifacts.repair_settings(task),
                        s["seed"],
                    )
                    sample = [{"object": obj}]
                for row in sample:
                    obj = row["object"]
                    checked = _raw_object(newtask, newtask.encode(obj))
                    left, right = newtask.verify(checked), task.verify(obj)
                    if not (
                        left.get("valid")
                        and right.get("valid")
                        and left.get("key") == right.get("key")
                    ):
                        raise ValueError("codec round-trip equivalence failed")
                s["dimension"] = source.dimension(newtask)
                result = dict(complete=True, previous=prev, codec=s["codec"])
                source_result = s["results"].get("acquire", {})
                p = s["profile"]
                n = len(source_result.get("training", []))
                fit_size = max(
                    p["training_min"], p["training_per_site"] * s["dimension"]
                )
                run_length = max(
                    p["run_evaluations_min"],
                    p["run_evaluations_per_site"] * s["dimension"],
                )
                size = source.cardinality(newtask, s["contract"]["design_type"])
                s["finite"] = (
                    size is not None and size < p["enumerate_multiple"] * fit_size
                )
                s["cardinality_upper_bound"] = size
                sufficient = (
                    n >= fit_size
                    and len(source_result.get("holdout", []))
                    >= max(p["holdout_min"], math.ceil(n * p["holdout_fraction"]))
                    and (source_result.get("actual_min_run_evaluations") or 0)
                    >= run_length
                )
                s["phase"] = (
                    "enumerate"
                    if s["finite"]
                    else "learnability"
                    if sufficient
                    else ("acquire" if "pilot" in s["results"] else "pilot")
                )
            else:
                work_cfg = {k: v for k, v in cfg.items() if k != "exception_reason"}
                if (
                    lifecycle.version(s)
                    and action == "live"
                    and "resamples" not in s["profile"]
                ):
                    interval = s["profile"]["refit_interval"]
                    work_cfg["iterations"] = min(
                        cfg["iterations"], interval - s["live_iterations"] % interval
                    )
                from threadpoolctl import threadpool_limits

                with threadpool_limits(limits=cpu_count):
                    if action not in ("prior", "enumerate"):
                        import torch

                        torch.set_num_threads(cpu_count)
                    work_args = {}
                    if action == "screen" and s.get("radius_selection"):
                        from agenticdd.sampling.radius import Store

                        work_args["radius_store"] = Store(db)
                    result = _worker(action).execute(
                        action, s, task, work_cfg, observe, remaining, **work_args
                    )
            if quote is not None:
                result["precision_quote"] = quote
            s["results"][action] = result
            _transition(s, action, cfg, result, old_phase, task=task)
        except PublicTarget as stop:
            stage = str(stop)
            s.update(
                phase="target_reached",
                stop_reason=(
                    "target reached by data stage"
                    if stage in ("acquire", "enumerate")
                    else "target supplied in prior"
                    if stage == "prior"
                    else "certified_public_target"
                ),
            )
            result = dict(
                complete=False,
                reason=s["stop_reason"],
                request_harder_target=stage in ("acquire", "enumerate"),
            )
            s["results"][action] = result
        except TimeoutError:
            result = dict(complete=False, reason="physical_budget")
            s["results"][action] = result
            s.update(phase="budget_review", stop_reason=result["reason"])
        except Exception as exc:
            result = dict(complete=False, reason=type(exc).__name__, detail=str(exc))
            if lifecycle.version(s):
                result.update(traceback=traceback.format_exc(), resume_phase=old_phase)
                s["interruption"] = dict(
                    phase=old_phase, action=action, revision=s["revision"] + 1
                )
            s.update(phase="interrupted", stop_reason=result["detail"])
            error = exc
        ordinary = False
        if "exact_timing" in s:
            if error is None:
                exact.refresh(s, db)
            exact.reconcile(s, db)
            ordinary = s["phase"] not in TERMINAL and result.get("complete")
            if ordinary and invocation_id:
                # The event settles the search. Only the remaining check cost
                # can be outstanding if the supervisor loses this worker.
                s["ordinary_check"] = dict(s["pending"])
        if retire_figures:
            figures.retire(s)
        meter.tick(meter.last)
        w, cpu = meter.wall - meter_start, meter.cpu - meter_cpu
        s.pop("public_keys_before_acquire", None)
        s.pop("eligible_rows", None)
        s.pop("_representatives", None)
        s["revision"] += 1
        if "capture_allocation" in s["pending"]:
            result["capture_allocation"] = s["pending"]["capture_allocation"]
        s["pending"] = s.get("ordinary_check")
        needs_report = lifecycle.version(s) and (
            action == "live" or s["phase"] in TERMINAL
        )
        if needs_report or retire_figures:
            s["report_due"] = s["revision"]
        if s["phase"] in TERMINAL:
            s["ended"] = time.time()
        _measurements(s, action, cfg, result)
        event = dict(
            **(
                {"pre_capture": protected_wall_seconds > 0}
                if s["contract"]["discovery_protocol"] == 5
                else {}
            ),
            protected_wall_seconds=protected_wall_seconds,
            invocation_id=invocation_id,
            action=action,
            settings=cfg,
            smac3=suggestion,
            result=(
                result
                if error is not None and lifecycle.version(s)
                else _public(result, action)
            ),
            wall_seconds=w,
            cpu_seconds=cpu,
            revision=s["revision"],
            phase=s["phase"],
        )
        s["history"].append(event)
        if action in ("live", "trial"):
            ledger.record_iterations(
                db, action, s["revision"], result.get("metrics", [])
            )
        db.execute(
            "INSERT INTO events VALUES(?,?,?)", (s["revision"], action, encoded(event))
        )
        _save(db, s)
        db.commit()
        if error is not None:
            raise error
        if ordinary:
            def replay(obj):
                return artifacts.independent(s["contract"], s["admission"], task, obj, timeout=remaining())

            exact.sweep(db, replay, s["revision"], remaining=remaining, commit_each=True, state=s)
            s.pop("ordinary_check", None)
            s["pending"] = None
            affordable = exact.refresh(s, db)
            if action == "pilot" and affordable and result.get("calibration_id") and "feasibility" in result:
                quote = result["feasibility"] = source.feasibility_quote(s, task, result)
                if quote["status"] == "estimated_insufficient":
                    result.update(complete=False, reason="estimated_insufficient_budget")
                    s.update(phase="budget_review", stop_reason=result["reason"])
            if s["phase"] in TERMINAL:
                needs_report = True
                s.update(report_due=s["revision"], ended=time.time())
            exact.reconcile(s, db)
            meter.tick(meter.last)
            event.update(phase=s["phase"], result=_public(result, action),
                         wall_seconds=meter.wall - meter_start, cpu_seconds=meter.cpu - meter_cpu)
            db.execute("UPDATE events SET packet=? WHERE revision=?", (encoded(event), s["revision"]))
            _save(db, s)
            db.commit()
    if needs_report and invocation_id is None:
        from agenticdd.core import deadline
        from agenticdd.marvin.figures import ensure

        if s["phase"] in TERMINAL:
            deadline.finalize(root)
        ensure(root)
    return inspect(root)


def reconcile_ordinary(db, state, wall, cpu, *, expired):
    """The search event already exists. Settle only its unpaid verification interval."""
    pending = state.pop("ordinary_check")
    event = state["history"][-1]
    if (event["invocation_id"] != pending["invocation_id"] or event["revision"] != state["revision"]):
        raise ValueError("unmatched exact check reservation")
    wall, cpu = charge_unsettled_time(db, pending, event["action"], "exact", wall, cpu,
                                      state["contract"]["budget"]["gpu_count"])
    if not expired:
        state["interruption"] = dict(phase=state["phase"], action=event["action"], revision=state["revision"])
    state.update(phase="budget_review" if expired else "interrupted", pending=None,
                 stop_reason="hard_wall_deadline" if expired else "interrupted during exact checks",
                 report_due=state["revision"], ended=time.time(), cpu_complete=False)
    exact.refresh(state, db)
    exact.reconcile(state, db)
    event.update(phase=state["phase"], wall_seconds=wall, cpu_seconds=cpu)
    db.execute("UPDATE events SET packet=? WHERE revision=?", (encoded(event), state["revision"]))
    _save(db, state)
    db.commit()


def recover(root, revision):
    with _writer(root), _connect(root, write=True) as db:
        s = _read(db)
        if revision == s["revision"] and s.get("ordinary_check"):
            elapsed = max(0.0, time.time() - s["ordinary_check"]["started"])
            reconcile_ordinary(db, s, elapsed, 0, expired=False)
            return inspect(root)
        if (
            revision == s["revision"]
            and not s["pending"]
            and s["phase"] == "interrupted"
        ):
            interruption = s.get("interruption", {})
            if lifecycle.version(s) and interruption.get("revision") == revision:
                from agenticdd.marvin.tools import record

                if "exact_timing" in s:
                    # An older interruption may have had no report opening.
                    exact.refresh(s, db)
                s.update(phase=interruption["phase"], stop_reason=None)
                s.pop("interruption")
                if "exact_timing" in s:
                    exact.reconcile(s, db)
                if s["phase"] not in TERMINAL:
                    s.pop("ended", None)
                record(
                    db,
                    s,
                    "recover",
                    dict(preserved_failed_revision=revision, resume_phase=s["phase"]),
                )
                db.commit()
                return inspect(root)
            last = s["history"][-1] if s["history"] else {}
            if (
                last.get("result", {}).get("reason") == "OperationalError"
                and last.get("result", {})
                .get("detail", "")
                .startswith("no such table: ")
                and last["action"] in FLOW | SOURCE
            ):
                s.update(phase=last["action"], stop_reason=None, revision=revision + 1)
                s.pop("ended", None)
                _save(db, s)
                db.execute(
                    "INSERT INTO events VALUES(?,?,?)",
                    (
                        s["revision"],
                        "recover",
                        encoded(
                            {
                                "preserved_failed_revision": revision,
                                "resume_phase": s["phase"],
                            }
                        ),
                    ),
                )
                db.commit()
                return inspect(root)
        if revision != s["revision"] or not s["pending"]:
            raise ValueError("no unsettled action at that revision")
        pending = s["pending"]
        if lifecycle.version(s):
            s["interruption"] = dict(
                phase=s["phase"], action=pending["action"], revision=revision + 1
            )
        seconds = max(0.0, time.time() - pending["started"])
        result = dict(
            action=pending["action"],
            reason="interrupted before settlement",
            measured_elapsed_to_reconciliation=seconds,
            cpu_consumption="unknown",
        )
        if "capture_allocation" in pending:
            result["capture_allocation"] = pending["capture_allocation"]
        charge_unsettled_time(
            db,
            pending,
            pending["action"],
            "interrupted",
            seconds,
            0,
            s["contract"]["budget"]["gpu_count"],
        )
        s.update(
            pending=None,
            phase="interrupted",
            cpu_complete=False,
            ended=time.time(),
            stop_reason=result,
            revision=revision + 1,
        )
        if pending.get("confirmed_stop"):
            s.update(phase="target_reached", stop_reason=pending["confirmed_stop"])
            s.pop("interruption", None)
        if "exact_timing" in s:
            exact.reconcile(s, db)
        db.execute(
            "INSERT INTO events VALUES(?,?,?)",
            (s["revision"], "recover", encoded(result)),
        )
        _save(db, s)
    return inspect(root)


def verify(root, index):
    with _connect(root) as db:
        db.execute("BEGIN")
        s = _read(db)
        item = db.execute(
            "SELECT packet,objkey FROM certificates ORDER BY id LIMIT 1 OFFSET ?", (index,)
        ).fetchone()
        if index < 0 or not item:
            raise ValueError("unknown certificate")
        cert = json.loads(item[0])
        stored = (s["contract"]["discovery_protocol"] == 6 and
                  exact.stored(db, cert, item[1], s["contract"]))
        db.commit()  # Independent replay may take much longer than the SQLite writer timeout.
        s["codec"] = cert.get("codec", "native")
        task = _task(s)
        raw = (
            cert["raw_object"]
            if cert["stage"] == "propose_design"
            else _raw_object(task, cert["raw"])
        )
        initial = cert["origin"]["object"] if cert["stage"] == "prior" else raw
        initial_verdict = _verification(task, initial, s)
        if (
            initial != cert["raw_object"]
            or initial_verdict["valid"] != cert["raw_valid"]
        ):
            raise ValueError("certificate raw replay disagrees")
        obj = (
            initial
            if cert["stage"] in ("enumerate", "prior", "pilot", "propose_design")
            else task.repair(
                cert["raw"], artifacts.repair_settings(task), cert["repair_seed"]
            )
        )
        check = artifacts.independent(s["contract"], s["admission"], task, obj)
        if exact.enabled(task, s["contract"]["discovery_protocol"]):
            observed = _verification(task, obj, s)
            if (cert.get("contract_sha256") != digest(s["contract"])
                    or not stored or observed["valid"] is not True
                    or observed["key"] != cert["key"] or observed["score"] != cert["score"]
                    or exact.verdict(observed, check)[0] != "confirmed"):
                raise ValueError("certificate disagrees with checked reward")
        changed = obj != initial
        expected_change = dict(before=initial, after=obj) if changed else None
        if (
            obj != cert["object"]
            or check != cert["independent"]
            or changed != cert["repair_changed"]
            or expected_change != cert["change"]
        ):
            raise ValueError("certificate or repair replay disagrees")
        return dict(cert, verified=True)


def advice(root, action, revision):
    from agenticdd.core import flow

    with _connect(root) as db:
        s = _read(db)
        if s["revision"] != revision or action not in actions(s):
            raise ValueError("stale or out-of-stage advice request")
        _hydrate(db, s, action)
        suggestion = flow.advise(action, s, _task(s))
        if lifecycle.version(s):
            suggestion["advice_id"] = lifecycle.advice_id(s, action, suggestion)
        return suggestion


def waive(root, payload, signature, revision):
    with _writer(root), _connect(root, write=True) as db:
        s = _read(db)
        if revision != s["revision"] or s["pending"]:
            raise ValueError("cannot waive at this revision")
        verify_signature(
            payload,
            signature,
            operator=True,
            version=s["contract"]["discovery_protocol"],
        )
        if (
            set(payload)
            != {"campaign", "profile_digest", "floor", "bound", "scope", "reason"}
            or payload["campaign"] != s["campaign"]
            or payload["profile_digest"] != s["profile_digest"]
            or payload["scope"] != "campaign"
            or not payload["reason"]
        ):
            raise ValueError("operator waiver does not bind this campaign and profile")
        if lifecycle.version(s):
            from agenticdd.marvin import tools, numeric

            tools.approve_waiver(s, payload)
            section, name = tools.waiver_path(s, payload["floor"])
            s["floors"][section][name] = payload["bound"]
            projected = numeric.project(s["floors"])
            # A waiver changes a floor, preserving the campaign's registered recipe schema.
            s["profile"] = {key: projected[key] for key in s["registered_profile"]}
            s["waivers"].append(dict(payload=payload, signature=signature))
            s["revision"] += 1
            event = dict(
                action="waive",
                revision=s["revision"],
                phase=s["phase"],
                result=dict(
                    approved=True,
                    floor=payload["floor"],
                    proposed_value=payload["bound"],
                ),
            )
            db.execute(
                "INSERT INTO events VALUES(?,?,?)",
                (s["revision"], "waive", encoded(event)),
            )
            s["history"].append(event)
            _save(db, s)
            db.commit()
            return inspect(root)
        name = payload["floor"]
        v = payload["bound"]
        if (
            name not in s["profile"]
            or name == "version"
            or type(v) not in (int, float)
            or not math.isfinite(v)
            or v <= 0
            or type(s["profile"][name]) is int
            and type(v) is not int
        ):
            raise ValueError("invalid waiver bound")
        if type(s["profile"][name]) is float and v > 1:
            raise ValueError("fractional bound exceeds one")
        s["profile"][name] = v
        s["waivers"].append(dict(payload=payload, signature=signature))
        s["revision"] += 1
        _save(db, s)
    return inspect(root)
