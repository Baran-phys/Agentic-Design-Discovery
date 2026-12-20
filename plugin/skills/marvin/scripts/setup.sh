#!/bin/sh
# Fallback: install or check the AgenticDD engine from the repository, in its own environment.
# The usual way is `pip install agenticdd` (see SKILL.md). Use this script only when the package index
# cannot be reached or a development version is wanted.
#
#   sh setup.sh            install if needed, then check
#   sh setup.sh --update   reinstall the engine from the repository
#
# Everything goes into ~/.agenticdd (or $AGENTICDD_HOME). Nothing else on the machine is changed,
# except that `uv` is installed for the user when no suitable Python (3.10 to 3.13) is found.
set -eu

HOME_DIR="${AGENTICDD_HOME:-$HOME/.agenticdd}"
VENV="$HOME_DIR/venv"
REF="${AGENTICDD_REF:-refs/heads/main}"
ARCHIVE="https://github.com/Baran-phys/Agentic-Design-Discovery/archive/$REF.zip"
# For development: AGENTICDD_SOURCE=/path/to/a/checkout installs from that folder instead.
SOURCE="${AGENTICDD_SOURCE:-}"

check() {
    [ -x "$VENV/bin/python" ] || return 1
    "$VENV/bin/python" -I - <<'PY' || return $?
import importlib.metadata as m
import re
import agenticdd

version = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+[\w.]+)?", agenticdd.__version__)
if not version or tuple(map(int, version.groups())) < (1, 2, 0):
    raise SystemExit(2)

import agenticdd_heilbronn, torch, nevergrad
assert any(e.name == "heilbronn-square" for e in m.entry_points().select(group="agenticdd.discovery_tasks"))
print("engine", agenticdd.__version__, "| torch", torch.__version__, "| CPUs", __import__("os").cpu_count())
PY
    [ -x "$VENV/bin/agenticdd-marvin" ]
}

if [ "${1:-}" != "--update" ]; then
    if check 2>/dev/null; then
        echo "AgenticDD engine ready: $VENV"
        exit 0
    elif [ "$?" -eq 2 ]; then
        echo "This plugin requires AgenticDD 1.2.0 or later. Ask before running setup.sh --update." >&2
        exit 1
    fi
fi

mkdir -p "$HOME_DIR"
PY=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null; then
        PY="$candidate"
        break
    fi
done

if [ -n "$PY" ]; then
    echo "Using $PY to create $VENV"
    [ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
    PIP="$VENV/bin/python -m pip install"
else
    echo "No Python 3.10 to 3.13 found: fetching one with uv"
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        export PATH
    fi
    [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
    PIP="uv pip install --python $VENV/bin/python"
fi

# On Linux the default PyTorch build carries GPU libraries of several gigabytes; the engine needs only the CPU build.
if [ "$(uname -s)" = "Linux" ]; then
    $PIP torch --index-url https://download.pytorch.org/whl/cpu || echo "The CPU build of PyTorch was not reachable; the default build is installed instead."
fi

echo "Installing the engine (about 300 MB of download when PyTorch is not there yet; about 1.2 GB on disk)"
# The Heilbronn problem first: the engine depends on it.
if [ -n "$SOURCE" ]; then
    $PIP "$SOURCE/examples/heilbronn"
    $PIP "$SOURCE"
else
    $PIP "agenticdd-heilbronn @ $ARCHIVE#subdirectory=examples/heilbronn"
    $PIP "agenticdd @ $ARCHIVE"
fi

if check; then
    echo "AgenticDD engine ready: $VENV"
else
    echo "The engine requires AgenticDD 1.2.0 or later and did not pass the check. Show this output to the person who set up the tutorial." >&2
    exit 1
fi
