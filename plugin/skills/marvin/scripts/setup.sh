#!/bin/sh
# A bare invocation only diagnoses the installation. Changes require consent.
set -eu

HOME_DIR="${AGENTICDD_HOME:-$HOME/.agenticdd}"
VENV="$HOME_DIR/venv"

fail() {
    echo "$*" >&2
    exit 1
}

isolated() {
    "$VENV/bin/python" -I -B -c 'import sys
from pathlib import Path
raise SystemExit(not (Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve()
                      and sys.prefix != sys.base_prefix))' "$VENV"
}

check() {
    [ -x "$VENV/bin/python" ] || return 1
    isolated || return 1
    "$VENV/bin/python" -I -B - <<'PY' || return $?
import importlib.metadata as m
import re, sys
if not (3, 10) <= sys.version_info[:2] <= (3, 13):
    raise SystemExit(2)
import agenticdd

version = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?(?:\+[\w.]+)?", agenticdd.__version__)
if not version or tuple(map(int, version.groups())) < (1, 3, 0):
    raise SystemExit(2)

import agenticdd_heilbronn, torch, nevergrad, numpy, scipy, networkx, tiktoken
import sklearn, smac, threadpoolctl, x_transformers, ConfigSpace, matplotlib
for group in ("agenticdd.discovery_tasks", "agenticdd.discovery_checkers"):
    if not any(e.name == "heilbronn-square" for e in m.entry_points().select(group=group)):
        raise SystemExit(1)
print("engine", agenticdd.__version__, "| torch", torch.__version__, "| CPUs", __import__("os").cpu_count())
PY
    [ -x "$VENV/bin/agenticdd" ] && [ -x "$VENV/bin/agenticdd-marvin" ]
}

if [ "$#" -eq 0 ]; then
    if check 2>/dev/null; then
        echo "AgenticDD engine ready: $VENV"
        exit 0
    fi
    fail "AgenticDD 1.3.0 or later is required. Ask before --install (new environment) or --update (existing)."
fi
action="$1"
shift
case "$action" in
    --install) [ ! -e "$VENV" ] && [ ! -L "$VENV" ] || fail "An environment already exists. Ask before --update." ;;
    --update) [ -x "$VENV/bin/python" ] || fail "No working environment to update. Check $VENV first." ;;
    *) fail "Use --install or --update, optionally followed by --development." ;;
esac

SOURCE="${AGENTICDD_SOURCE:-}"
REF="${AGENTICDD_REF:-}"
if [ "$#" -eq 1 ] && [ "$1" = "--development" ]; then
    if [ -n "$SOURCE" ]; then
        [ -z "$REF" ] && [ -d "$SOURCE/examples/heilbronn" ] || fail "Choose one valid development source."
        SOURCE=$(cd "$SOURCE" && pwd)
    else
        [ -n "$REF" ] || fail "Set AGENTICDD_SOURCE or AGENTICDD_REF for development."
    fi
elif [ "$#" -ne 0 ] || [ -n "$SOURCE$REF" ]; then
    fail "Source overrides require explicit --development after --install or --update."
fi
ARCHIVE="https://github.com/Baran-phys/Agentic-Design-Discovery/archive/${REF:-refs/tags/v1.3.0}.zip"

suitable() {
    "$1" -I -B -c 'import sys; raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 13)))' 2>/dev/null
}

if [ "$action" = "--install" ]; then
    PY=""
    for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && suitable "$candidate"; then
            PY="$candidate"
            break
        fi
    done
    [ -n "$PY" ] || fail "Install Python 3.10 to 3.13 separately before continuing."
    "$PY" -m venv "$VENV"
else
    suitable "$VENV/bin/python" || fail "The environment needs Python 3.10 to 3.13."
fi

isolated || fail "Python is outside the chosen virtual environment. Check $VENV before continuing."

install_package() {
    "$VENV/bin/python" -I -m pip install --upgrade "$@"
}

if [ "$(uname -s)" = "Linux" ]; then
    "$VENV/bin/python" -I -m pip --isolated install 'torch>=2.2' --index-url https://download.pytorch.org/whl/cpu ||
        fail "The CPU build of PyTorch is unavailable. Installation stopped."
fi

if [ -n "$SOURCE" ]; then
    install_package "$SOURCE/examples/heilbronn"
    install_package "$SOURCE"
else
    install_package "agenticdd-heilbronn @ $ARCHIVE#subdirectory=examples/heilbronn"
    install_package "agenticdd @ $ARCHIVE"
fi

check || fail "The installed engine did not pass the AgenticDD 1.3.0 check."
echo "AgenticDD engine ready: $VENV"
