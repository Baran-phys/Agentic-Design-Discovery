"""Write the two host-owned diagnostics from scored observations only."""

import csv
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from agenticdd.contract import digest, score_value
from agenticdd.core import exact, ledger

NAMES = {
    "capture": ("heldout_elite", "capture"),
    "boosting": ("training_elite", "chance", "first", "middle", "last"),
}
LABEL = {
    "heldout_elite": "Held-out elite",
    "capture": "Flow samples",
    "training_elite": "Training elite",
    "chance": "Chance",
    "first": "First block",
    "middle": "Middle block",
    "last": "Last block",
}
FIELDS = (
    "figure",
    "series",
    "lower",
    "upper",
    "sample_count",
    "reference_count",
    "sample_fraction",
    "reference_fraction",
    "sample_sigma",
    "reference_sigma",
    "pull",
)


def _scores(rows):
    return np.array([float(score_value(r["score"])) for r in rows])


def _bins(values, reference, minimum, exposure):
    if not values.size:
        return np.array([-0.5, 0.5])
    unique = np.unique(values)
    if len(unique) == 1:
        return np.array([unique[0] - 0.5, unique[0] + 0.5])
    if np.all(values == np.floor(values)):
        # Empty integer bins coalesce automatically, even across a large score gap.
        inner = unique[1:] - 0.5
        raw = np.r_[unique[0] - 0.5, inner, unique[-1] + 0.5]
    else:
        raw = np.unique(
            np.quantile(values, np.linspace(0, 1, min(41, len(unique) + 1)))
        )
    counts, _ = np.histogram(reference if len(reference) else values, raw)
    expected_scale = min(1.0, exposure / len(reference)) if len(reference) else 1.0
    edges = [raw[0]]
    carry = 0
    for end, n in zip(raw[1:], counts):
        carry += n
        if carry * expected_scale >= minimum:
            edges.append(end)
            carry = 0
    if len(edges) == 1:
        edges.append(raw[-1])
    else:
        edges[-1] = raw[-1]
    return np.asarray(edges)


COLOR = {
    "heldout_elite": "#4c78a8",
    "capture": "#f58518",
    "training_elite": "#e45756",
    "chance": "#9d9d9d",
    "first": "#b6c93b",
    "middle": "#2bb5c7",
    "last": "#8a4fd3",
}


def display_edges(scores, *, outside, marks):
    """Equal-width bins for the picture a person reads.

    The axis covers the bulk of every series except those named in ``outside``
    (the chance sample, which would otherwise stretch it), up to the largest
    value of any series and any mark. The statistics use their own bins.
    """
    inside = [np.asarray(v, dtype=float) for k, v in scores.items() if k not in outside and len(v)]
    everything = [np.asarray(v, dtype=float) for v in scores.values() if len(v)]
    if not inside:
        inside = everything
    if not inside:
        return np.array([-0.5, 0.5])
    low = min(np.quantile(v, 0.005) for v in inside)
    high = max([max(v.max() for v in everything), *[m for m in marks if m is not None]])
    low = min(low, high)
    span = high - low
    if span <= 0:
        pad = max(abs(high) * 0.01, 0.5)
        return np.linspace(low - pad, high + pad, 3)
    count = int(np.clip(2 * np.sqrt(min(len(v) for v in inside)), 20, 80))
    return np.linspace(low - 0.02 * span, high + 0.04 * span, count + 1)


def legend_label(label, values):
    if not len(values):
        return f"{label} [0 samples]"
    return f"{label} (max = {float(np.max(values)):.6g}) [{len(values)} samples]"


def _draw_top(top, names, scores, scale, counts, marks, outside):
    """Overlaid translucent histograms on shared equal-width bins, as in the FlowBoost figures."""
    shown = {k: np.asarray(scores[k], dtype=float) / scale for k in names}
    edges = display_edges(shown, outside=outside, marks=[m for _, m, _ in marks])
    width = edges[1] - edges[0]
    for k in names:
        values = shown[k]
        if not len(values):
            continue
        height = np.histogram(values, edges)[0].astype(float)
        if not counts:
            height /= len(values)
        below = float(np.mean(values < edges[0]))
        label = legend_label(LABEL[k], values)
        if below > 0.005:
            label += f", {100 * below:.0f}% left of the axis"
        top.bar(edges[:-1], height, width=width, align="edge", color=COLOR[k], alpha=0.42,
                edgecolor="black", linewidth=0.4, label=label)
    for mark, x, color in marks:
        if x is not None:
            top.axvline(x, ls="--", lw=1.2, color=color, label=f"{mark} = {x:.6g}")
    top.set_xlim(edges[0], edges[-1])
    top.set_ylim(bottom=0)


def _reference_sigma(rows, edges):
    runs = {}
    fixed = []
    for r in rows:
        origin = r.get("origin", {})
        key = r.get("root", origin.get("root") if isinstance(origin, dict) else None)
        if (
            key in ("marvin", "prior")
            or isinstance(origin, str)
            and origin in ("marvin", "prior")
        ):
            fixed.append(float(score_value(r["score"])))
            continue
        if key is not None:
            runs.setdefault(key, []).append(float(score_value(r["score"])))
    if len(runs) < 2 or sum(map(len, runs.values())) + len(fixed) != len(rows):
        return [None] * (len(edges) - 1)
    counts = np.asarray([np.histogram(values, edges)[0] for values in runs.values()])
    # Bootstrap whole independent runs, preserving their unequal sizes.
    static = np.histogram(fixed, edges)[0]
    rng = np.random.default_rng(6147)
    fractions = []
    for _ in range(512):
        sample = static + counts[rng.integers(len(counts), size=len(counts))].sum(
            axis=0
        )
        fractions.append(sample / sample.sum())
    return np.std(fractions, axis=0, ddof=1).tolist()


def write(folder, data, *, target, best, policy=None, capture_bins=None, display=None, best_label="Best certified"):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt
    from agenticdd.marvin import prompt

    policy = policy or json.loads((prompt.ROOT / "floors.json").read_text())["report"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    # The task may say in which unit a person reads the reward (label, divide_by).
    scale = float((display or {}).get("divide_by", 1)) or 1.0
    unit_label = (display or {}).get("label", "Verified reward")
    for name, names in NAMES.items():
        scores = {k: _scores(data.get(k, [])) for k in names}
        ref = names[0]
        exposure = min((len(seq) for seq in scores.values() if len(seq)), default=0)
        edges = _bins(
            np.concatenate(list(scores.values())),
            scores[ref],
            policy["bin_expected_count_min"],
            exposure,
        )
        settled = capture_bins if name == "capture" else None
        if settled:
            # The decision records inclusive score limits. Place visual boundaries
            # halfway between adjacent ranges and retain the exact limits in the CSV.
            lo = [float(score_value(r["lower"])) for r in settled]
            hi = [float(score_value(r["upper"])) for r in settled]
            padding = (
                0.5
                if np.all(np.equal(np.floor(lo + hi), lo + hi))
                else max((hi[-1] - lo[0]) * 0.01, 1e-12)
            )
            edges = np.array(
                [
                    lo[0] - padding,
                    *[(a + b) / 2 for a, b in zip(hi[:-1], lo[1:])],
                    hi[-1] + padding,
                ]
            )
        middle = (edges[:-1] + edges[1:]) / 2
        tab = []
        nref = len(scores[ref])
        rc = np.histogram(scores[ref], edges)[0]
        sigma = (
            [r["reference_sigma"] for r in settled]
            if settled
            else _reference_sigma(data.get(ref, []), edges)
        )
        for k in names[1:]:
            n = len(scores[k])
            for i, c in enumerate(np.histogram(scores[k], edges)[0]):
                a = c / n if n else None
                b = rc[i] / nref if nref else None
                se = math.sqrt(c) / n if n else None
                denom = (
                    math.hypot(sigma[i], se)
                    if se is not None and sigma[i] is not None
                    else 0
                )
                tab.append(
                    dict(
                        figure=name,
                        series=k,
                        lower=edges[i],
                        upper=edges[i + 1],
                        sample_count=int(c),
                        reference_count=int(rc[i]),
                        sample_fraction=a,
                        reference_fraction=b,
                        sample_sigma=se,
                        reference_sigma=sigma[i],
                        pull=(a - b) / denom if denom and b is not None else None,
                    )
                )
        if settled:
            tab = [dict(figure="capture", series="capture", **row) for row in settled]
        with (folder / f"{name}.csv").open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(tab)
        for counts in (False, True):
            fig, (top, low) = plt.subplots(
                2,
                1,
                sharex=True,
                figsize=(7.1, 5.6),
                gridspec_kw={"height_ratios": [3, 1], "hspace": 0.07},
                layout="constrained",
            )
            marks = [
                ("Target", None if target is None else float(score_value(target)) / scale, "#a34031"),
                (best_label, None if best is None else float(score_value(best)) / scale, "#247651"),
            ]
            _draw_top(top, names, scores, scale, counts, marks,
                      outside=("chance",) if name == "boosting" else ())
            missing = [LABEL[k] for k in names if not len(scores[k])]
            if missing:
                top.text(
                    0.02,
                    0.98,
                    "No observations: " + ", ".join(missing),
                    transform=top.transAxes,
                    va="top",
                    fontsize=8,
                    wrap=True,
                )
            selected = [r for r in tab if r["series"] == names[-1]]
            for band, color in zip(
                sorted(policy["pull_bands"], reverse=True), ("#e4e6eb", "#c9ced6")
            ):
                low.axhspan(-band, band, color=color)
            low.axhline(0, color="grey", lw=0.8)
            low.errorbar(
                middle / scale,
                [r["pull"] if r["pull"] is not None else np.nan for r in selected],
                xerr=np.diff(edges) / 2 / scale,
                fmt="k.",
                lw=0.8,
            )
            low.set_ylim(-4.5, 4.5)
            low.set(xlabel=unit_label, ylabel=f"Pull of {LABEL[names[-1]].lower()}\nagainst {LABEL[ref].lower()}")
            low.yaxis.label.set_size(7)
            top.set(
                ylabel="Designs per bin" if counts else "Frequency",
                title={"capture": "Capture: flow samples against the held-out elite",
                       "boosting": "Boosting: FlowTTD blocks against the training data"}[name],
            )
            if top.get_legend_handles_labels()[0]:
                top.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
            base = name + ("-counts" if counts else "")
            for ext in ("pdf", "png"):
                fig.savefig(folder / f"{base}.{ext}", dpi=130)
            plt.close(fig)
        result[name] = len(tab)
    return result


def _radius_sweep_report(db, state):
    """Keep control measurements available even if a later refit cleared the active screen."""
    screen = state["results"].get("screen", {})
    if not screen.get("radius_sweep"):
        for (packet,) in db.execute(
            "SELECT packet FROM events WHERE action='screen' ORDER BY revision DESC"
        ):
            screen = json.loads(packet).get("result", {})
            if screen.get("radius_sweep"):
                break
    sweep = screen.get("radius_sweep", {})
    if not sweep.get("cells"):
        return ""
    criterion = sweep["criterion"]
    lines = [
        "### AgenticDD radius sweep",
        "",
        f"The last measured sweep recorded `plausible={json.dumps(screen['plausible'])}` "
        f"at radius {screen['probe_radius']}. The control comparison is diagnostic.",
        "",
        f"| Checkpoint | Radius | Arm | {criterion} | Parent groups | Draws | Valid fraction | Parent-copy fraction |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    if "corruption" in screen:
        radii = {}
        for cell in sweep["cells"]:
            count = cell.get("corruption_count")
            suffix = f" ({count} selected sites)" if count is not None else ""
            radii[cell["radius"]] = f"{cell['effective_radius']}{suffix}"
        mapping = ", ".join(f"{r} → {effective}" for r, effective in radii.items())
        lines[4:4] = [f"Corruption `{screen['corruption']}`. Requested → effective radius for each launch is {mapping}.", ""]
    for cell in sweep["cells"]:
        for name, arm in cell["arms"].items():
            lines.append(
                f"| {cell['checkpoint']} | {cell['radius']} | {name} | {arm[criterion]} "
                f"| {arm.get('parents', '')} | {arm.get('draws', '')} | {arm.get('validity', '')} "
                f"| {arm.get('parent_copy_fraction', '')} |"
            )
    return "\n".join(lines)


def _display(state):
    """The unit in which the task wants its reward read, if it says so."""
    from agenticdd.core import runtime

    try:
        display = getattr(runtime._task(state), "reward_display", None)
    except Exception:  # a figure must never fail because a label is unavailable
        return None
    if isinstance(display, dict) and isinstance(display.get("divide_by"), (int, float)) and display["divide_by"] > 0:
        return {"label": str(display.get("label", "Verified reward")), "divide_by": display["divide_by"]}
    return None


class UnavailableFigures(ValueError):
    """The report remains usable when its private inputs or artifacts cannot be validated."""


class ExpiredFigures(UnavailableFigures):
    """The validated plots belong to an earlier revision and must not be shown."""


def _binding(state, excluded, receipt):
    from agenticdd.core import flow

    fit = flow._fit(state)
    return digest([receipt["revision"], fit.get("checkpoint"), fit.get("corpus"),
                   sorted(excluded), receipt, state.get("exact")])


def _check_root(root, state):
    if Path(root).resolve() != Path(state["root"]).resolve():
        raise UnavailableFigures("Figures withheld because the ledger belongs to a different directory.")


def check_receipt(root, state, excluded, blocked):
    """Validate the entire set before showing a path, bin or appendix."""
    _check_root(root, state)
    _training_rows(state)
    if "report_figures" not in state and "figure_exclusions" not in state:
        # A retired set still requires a safe directory and current corpus.
        return
    receipt = state.get("report_figures")
    revision = receipt.get("revision") if isinstance(receipt, dict) else None
    if type(revision) is not int or not 0 <= revision <= state["revision"]:
        raise UnavailableFigures("Invalid figure revision withheld.")
    # A legacy receipt without a binding can only establish the current revision.
    legacy = (not excluded and not blocked and "figure_exclusions" not in state
              and revision == state["revision"]
              and receipt.get("directory") == f"figures/revision-{state['revision']}"
              and isinstance(receipt.get("bins"), dict))
    if not legacy and state.get("figure_exclusions") != _binding(state, excluded | set(blocked), receipt):
        raise UnavailableFigures("Stale figure receipt withheld.")
    _files(state, receipt)
    if revision < state["revision"]:
        raise ExpiredFigures()


def can_retire(root, db, state):
    """Check the outgoing inputs while their binding can still be verified."""
    try:
        check_receipt(root, state, _publication_keys(db, state), ())
    except ExpiredFigures:
        return True
    except (UnavailableFigures, ledger.IneligibleCertificate):
        return False
    return True


def retire(state):
    """Drop only the pointer to valid old plots, never their files or a safety warning."""
    try:
        _files(state, state["report_figures"])
        _training_rows(state)
    except (UnavailableFigures, ledger.IneligibleCertificate):
        return
    state.pop("report_figures")
    state.pop("figure_exclusions", None)


def _files(state, receipt):
    root = Path(state["root"])
    directory = Path(receipt["directory"])
    if (directory.parent != Path("figures") or not directory.name.startswith("revision-")
            or (root / "figures").is_symlink() or (root / directory).is_symlink()):
        raise UnavailableFigures("Unsafe figure path withheld.")
    files = [directory / f"{name}.{ext}" for name in NAMES for ext in ("csv", "png", "pdf")]
    # Each histogram recorded in the receipt also has a pair of count plots.
    for name in NAMES:
        if name in receipt["bins"]:
            files.extend(directory / f"{name}-counts.{ext}" for ext in ("png", "pdf"))
    for field, name in (("capture_evidence", "capture-evidence.md"), ("radius_sweep", "radius-sweep.md")):
        if field in receipt:
            if receipt[field] != str(directory / name):
                raise UnavailableFigures("Unsafe figure appendix withheld.")
            files.append(directory / name)
    for path in files:
        if (root / path).is_symlink() or not (root / path).is_file():
            raise UnavailableFigures("Incomplete figure set withheld.")


def _publication_keys(db, state):
    _, blocked = ledger.certificate_overview(db, state)
    return ledger.historical_exclusions(db, state, blocked)


def _training_rows(state):
    data = state["results"].get("acquire", {})
    rows = data.get("training", [])
    fit = state["results"].get("refit") or state["results"].get("fit", {})
    if state["contract"].get("discovery_protocol") == 6:
        from agenticdd.core import flow

        try:
            active = flow.active_corpus(state)
        except (OSError, ValueError, KeyError) as error:
            raise UnavailableFigures("Figures withheld because the active corpus is unavailable or corrupt.") from error
        if active is not None:
            rows = active
    elif fit.get("corpus"):
        from agenticdd.core import flow

        rows = flow._corpus(state)
    if state["contract"].get("discovery_protocol") == 6:
        private = ledger.private_keys(data)
        if any(row.get("key") in private for row in rows):
            raise ledger.IneligibleCertificate()
    return rows


def generate(db, state):
    """Publish a complete immutable figure set before the ledger points to it."""
    data = state["results"].get("acquire", {})
    series = {
        "heldout_elite": data.get("elite_reference", []),
        "training_elite": _training_rows(state),
        "chance": [],
        "capture": [],
    }
    blocks = {}
    current = state.get("capture_attempts", 0)
    packets, blocked = ledger.certificate_overview(db, state)
    excluded = ledger.historical_exclusions(db, state, blocked)
    if excluded:
        series["training_elite"] = [row for row in series["training_elite"] if row.get("key") not in excluded]
    # Live observations carry their global iteration; separate blocks by each invocation.
    storage = state["contract"].get("ledger_storage")
    excluded_digests = {digest(k) for k in excluded} if storage else set()
    for stage, packet in ledger.figure_rows(db, storage):
        row = json.loads(packet)
        if stage != "capture" and (row.get("key") in excluded
                                   or row.get("exclusion_digest") in excluded_digests):
            continue
        origin = row.get("origin", {})
        val = {
            "score": row["score"]
            if row.get("valid") and (stage == "capture" or not row.get("sealed"))
            else state["invalid_reward"]
        }
        if stage == "pilot":
            series["chance"].append(val)
        elif (
            stage == "capture"
            and origin.get("arm") == "learned"
            and origin.get("attempt", current) == current
        ):
            series["capture"].append(val)
        elif stage == "live" and row["recipe"].rsplit("/", 1)[-1] == "learned":
            blocks.setdefault(
                origin.get("block_revision", origin.get("revision", 0)), []
            ).append(val)
    if blocks:
        groups = list(blocks.values())
        series.update(
            first=groups[0], middle=groups[(len(groups) - 1) // 2], last=groups[-1]
        )
    best = None
    display = _display(state)
    labels = {}
    if "exact" in state and state["contract"]["discovery_protocol"] == 6:
        status = exact.summary(db, excluded=excluded) if excluded else state["exact"]
        cached = status.get("best") or {}
        key = cached.get("key")
        if key is not None:
            private = ledger.private_keys(data)
            ledger.require_public_key(db, key, private)
            if db.execute("SELECT 1 FROM certificates WHERE objkey=?", (key,)).fetchone():
                ledger.check_certificate(db, key, private)
        best = cached.get("exact")
        unit = (display or {}).get("label")
        numerical = state.get("fast_numerical", unit and unit.endswith("(numerical)"))
        labels["best_label"] = "Best confirmed computed value" if numerical else "Best confirmed value"
        display = dict(display or {}, label="Fast reward" + (f" in {unit}" if unit else ""))
    else:
        for packet in packets:
            if "error" in packet:
                continue
            score = packet["score"]
            if best is None or score_value(score) > score_value(best):
                best = score
    root = Path(state["root"]) / "figures"
    if state["contract"].get("discovery_protocol") == 6 and root.is_symlink():
        raise UnavailableFigures("Unsafe figure path withheld.")
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "plots"
        result = write(
            stage,
            series,
            target=state["contract"]["target"],
            best=best,
            policy=state["floors"]["report"],
            capture_bins=state["results"].get("capture", {}).get("bin_pulls"),
            display=display, **labels,
        )
        final = root / f"revision-{state['revision']}"
        if state["contract"].get("discovery_protocol") == 6 and (final.exists() or final.is_symlink()):
            final = root / (final.name + "-" + Path(tmp).name)
        extras = {}
        if "capture" in state["contract"]:
            from agenticdd.core.ledger import capture_records
            from agenticdd.marvin.reporting import capture_report

            records = capture_records(db)
            if records:
                name = "capture-evidence.md"
                (stage / name).write_text(capture_report(records) + "\n", encoding="utf-8")
                extras["capture_evidence"] = str((final / name).relative_to(state["root"]))
        if state["profile"].get("plausibility_role") == "report_only":
            sweep = _radius_sweep_report(db, state)
            if sweep:
                (stage / "radius-sweep.md").write_text(sweep + "\n", encoding="utf-8")
                extras["radius_sweep"] = str(
                    (final / "radius-sweep.md").relative_to(state["root"])
                )
        if not final.exists():
            os.replace(stage, final)
    return {
        **extras,
        "directory": str(final.relative_to(state["root"])),
        "bins": result,
        "revision": state["revision"],
    }


def history(root, offset, limit):
    from agenticdd.core import runtime

    with runtime._connect(root) as db:
        db.execute("BEGIN")
        state = runtime._read(db)
        if "report_figures" in state and state["contract"].get("discovery_protocol") == 6:
            try:
                check_receipt(root, state, _publication_keys(db, state), ())
            except (UnavailableFigures, ledger.IneligibleCertificate):
                state.pop("report_figures", None)
        location = state.get("report_figures", {}).get("directory")
    rows = []
    if location:
        for name in NAMES:
            with (Path(root) / location / f"{name}.csv").open() as src:
                for r in csv.DictReader(src):
                    for key in FIELDS[2:]:
                        if not r[key]:
                            r[key] = None
                        elif key in ("lower", "upper"):
                            # Preserve fractional reward endpoints in their exact wire format.
                            if "/" not in r[key]:
                                r[key] = float(r[key])
                        else:
                            r[key] = float(r[key])
                    rows.append(r)
    return {
        "stage": "report",
        "offset": offset,
        "total": len(rows),
        "rows": rows[offset : offset + limit],
        "next_offset": offset + limit if offset + limit < len(rows) else None,
    }


def ensure(root):
    """Cover terminal paths where an interrupted worker cannot finish the plots."""
    import time
    from agenticdd.core import runtime

    with runtime._writer(root), runtime._connect(root, write=True) as db:
        state = runtime._read(db)
        v6 = state["contract"].get("discovery_protocol") == 6
        excluded = _publication_keys(db, state) if v6 else set()
        receipt = state.get("report_figures")
        if isinstance(receipt, dict) and receipt.get("revision") == state["revision"]:
            try:
                if v6:
                    check_receipt(root, state, excluded, ())
                return state["report_figures"]
            except (UnavailableFigures, ledger.IneligibleCertificate):
                pass
        if v6 and "exact_timing" in state and state["phase"] == "interrupted":
            return {"report_warning": "Figures withheld while the action is interrupted."}
        started, cpu = time.monotonic(), time.process_time()
        try:
            if v6:
                _check_root(root, state)
            receipt = generate(db, state)
            if v6:
                _files(state, receipt)
                state["figure_exclusions"] = _binding(state, excluded, receipt)
        except (UnavailableFigures, ledger.IneligibleCertificate) as error:
            if not v6:
                raise
            return {"report_warning": str(error) if isinstance(error, UnavailableFigures)
                    else "Figures withheld because the training corpus includes private evidence."}
        state["report_figures"] = receipt
        db.execute(
            "INSERT INTO charges VALUES(?,?,?,?,?)",
            (
                "report",
                "figures",
                time.monotonic() - started,
                time.process_time() - cpu,
                0,
            ),
        )
        runtime._save(db, state)
        return receipt
