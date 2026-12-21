"""Offline context resources and the protocol's reproducible token unit."""

import base64
import functools
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
FILES = ("MARVIN.md", "FLOWTTD_REFERENCE.md", "floors.json")
STAGES = {
    "prior": "B10",
    "pilot": "B2",
    "acquire": "B3",
    "enumerate": "B1",
    "learnability": "B4",
    "fit": "B5",
    "refit": "B5",
    "screen": "B6",
    "recipe": "B6",
    "capture": "B7",
    "capture_verdict": "B7",
    "group_probe": "B8",
    "live": "B8",
    "escalate": "B15",
    "report": "B17",
}


@functools.lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    raw = gzip.decompress((ROOT / "cl100k_base.tiktoken.gz").read_bytes())
    if (
        hashlib.sha256(raw).hexdigest()
        != "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
    ):
        raise ValueError("protocol tokenizer vocabulary checksum mismatch")
    ranks = {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in raw.splitlines())
    }
    return tiktoken.Encoding(
        name="cl100k_base",
        mergeable_ranks=ranks,
        special_tokens={},
        pat_str=r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s",
    )


def tokens(text):
    return len(_encoder().encode_ordinary(text))


def _capture_text(files, root, mode):
    """Render the opt-in instructions into the two documents the campaign freezes."""
    sheet = (root / "CAPTURE.md").read_text(encoding="utf-8")
    common, evidence, gate, report = re.split(r"(?m)^### (?:evidence|gate|report)\n", sheet)
    b7 = common.replace("{mode}", mode) + (evidence if mode == "evidence" else gate)
    rule = ("record a launch verdict with your reason before the group probe."
            if mode == "evidence" else "the sequential test must pass before the group probe.")
    replacements = {
        "- Stage order:": "- Stage order: contract → pilot → data → learnability → fit → sampling → capture → FlowTTD → report.",
        "- Capture is passed once.": f"- With capture={mode}, {rule} This applies in rehearsals too.",
        "**If capture does not pass:**": "If admission is pending, consult B7. Changing the data, model, encoding or recipe requires fresh capture. Scheduled buffer refits retain admission.",
        "**Figure 1, capture.**": report.strip(),
        "Each figure uses common bin boundaries": "The pulls are descriptive. See B7 for the admission rule.",
        "| Capture | `capture`": "| Capture | `capture` | Read B7 for the contract's admission rule |",
    }
    for name in ("MARVIN.md", "FLOWTTD_REFERENCE.md"):
        text = files[name].decode()
        if name == "FLOWTTD_REFERENCE.md":
            text = text[:text.index("## B7. ")] + b7 + text[text.index("## B8. "):]
        lines = []
        for line in text.splitlines():
            for prefix, replacement in replacements.items():
                if line.startswith(prefix):
                    line = replacement
                    break
            lines.append(line.replace("capture has passed", "the launch is admitted")
                         .replace("capture passes", "the launch is admitted")
                         .replace("capture pass,", "admission,"))
        files[name] = ("\n".join(lines) + "\n").encode()


def _files(root, floors, capture):
    files = {k: (root / k).read_bytes() for k in FILES}
    if floors is not None:
        files["floors.json"] = floors
    if capture is not None:
        _capture_text(files, root, capture)
    return files


def load(root=ROOT, *, floors=None, capture=None):
    files = _files(root, floors, capture)
    reference = files["FLOWTTD_REFERENCE.md"].decode()
    limits = json.loads(files["floors.json"])["marvin_llm"]
    start, end = reference.index("# Part A ("), reference.index("# Part B (")
    text = (
        files["MARVIN.md"].decode().rstrip() + "\n\n" + reference[start:end].strip()
    )
    size = tokens(text)
    if size > limits["always_loaded_tokens_max"]:
        raise ValueError(
            f"always-loaded text is {size} tokens; limit {limits['always_loaded_tokens_max']}"
        )
    return text, {
        "always_loaded_tokens": size,
        "tokenizer": "cl100k_base",
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    }


def section(name, root=ROOT):
    text = (root / "FLOWTTD_REFERENCE.md").read_text()
    for part in re.split(r"(?m)(?=^## B\d+\. )", text)[1:]:
        title = part.splitlines()[0][3:]
        ident, heading = title.split(". ", 1)
        if name.casefold() in (title.casefold(), ident.casefold(), heading.casefold()):
            return part.strip()
    raise ValueError("unknown Part B section; choose B1 through B18")


def bounded(value, limit=2000):
    """Preserve complete JSON values. Return a navigable summary for large results."""

    def serial(obj):
        return json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

    if tokens(serial(value)) <= limit:
        return value
    if isinstance(value, dict):
        if isinstance(value.get("results"), list) and all(
            isinstance(row, dict) and "rewards" in row for row in value["results"]
        ):
            compact = dict(
                value,
                results=[
                    {
                        key: row[key]
                        for key in ("valid", "rewards", "rank", "cost_seconds")
                        if key in row
                    }
                    for row in value["results"]
                ],
                omitted=["class_key", "nearest"],
            )
            if tokens(serial(compact)) <= limit:
                return compact
        if isinstance(value.get("rows"), list):
            out = {k: v for k, v in value.items() if k != "rows"}
            out["rows"] = list(value["rows"])
            while out["rows"] and tokens(serial(out)) + 30 > limit:
                out["rows"].pop()
            out["next_offset"] = value.get("offset", 0) + len(out["rows"])
            if out["rows"] and tokens(serial(out)) <= limit:
                return out
        # The operator keeps full measurements. Avoid recursively returning large objects.
        keep = (
            "revision",
            "phase",
            "actions",
            "action",
            "settings",
            "decision",
            "passed",
            "complete",
            "stop_reason",
            "live_iterations",
            "measured_seconds",
            "public_certificate_count",
            "report_warning",
            "fast_numerical",
            "final_check_capacity",
            "pause",
            "reason",
            "protocol",
        )
        out = {
            k: value[k] for k in keep if k in value and tokens(serial(value[k])) < 350
        }
        # Keep the active recipe and bounded numerical decisions available after compaction.
        for key in ("exact", "launch_recipe", "frozen_recipe", "best_by_stage", "results"):
            if key in value and tokens(serial({**out, key: value[key]})) + 60 <= limit:
                out[key] = value[key]
        out.update(
            paged=True,
            detail="Use read_history, read_buffer or read_reference for a bounded page.",
        )
        return out
    return {"paged": True, "detail": "Result exceeds Marvin response limit."}


def freeze(campaign, receipt, assets=ROOT, *, floors=None, capture=None):
    folder = Path(campaign) / "marvin-reference"
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in _files(assets, floors, capture).items():
        if hashlib.sha256(content).hexdigest() != receipt["sha256"][name]:
            raise ValueError(f"{name} digest changed during creation")
        with (folder / name).open("xb") as out:
            out.write(content)
    return folder


def checked(campaign, receipt, name):
    folder = Path(campaign) / "marvin-reference"
    if (
        name not in FILES
        or hashlib.sha256((folder / name).read_bytes()).hexdigest()
        != receipt["sha256"][name]
    ):
        raise ValueError("campaign resource digest mismatch")
    return folder
