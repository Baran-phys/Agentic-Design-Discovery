"""The plugin's manifests and skill files: they parse, agree with each other and name files that exist."""
import json
import os
import subprocess
import venv
from pathlib import Path

import pytest

from agenticdd import __version__

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugin"


def test_manifests_parse_and_agree():
    claude = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    codex = json.loads((PLUGIN / ".codex-plugin" / "plugin.json").read_text())
    assert claude["name"] == codex["name"] == "agenticdd" and claude["version"] == codex["version"]
    assert claude["version"] == __version__ == "1.3.1"
    assert (PLUGIN / codex["skills"]).is_dir()
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    entry = market["plugins"][0]
    assert market["name"] and market["owner"]["name"] and entry["name"] == claude["name"]
    assert ".." not in entry["source"] and (ROOT / entry["source"] / ".claude-plugin" / "plugin.json").is_file()
    shelf = json.loads((ROOT / ".agents" / "plugins" / "marketplace.json").read_text())
    item = shelf["plugins"][0]
    assert item["name"] == codex["name"] and item["source"]["source"] == "local" and item["policy"] and item["category"]
    assert (ROOT / item["source"]["path"] / ".codex-plugin" / "plugin.json").is_file()


def test_the_skill_names_its_files_and_the_commands_it_uses_exist():
    skill = PLUGIN / "skills" / "marvin"
    text = (skill / "SKILL.md").read_text()
    assert text.startswith("---\nname: marvin\ndescription: ") and "\n---\n" in text[4:]
    for file in ("contract.md", "own-problem.md", "campaign.md", "scripts/setup.sh"):
        assert (skill / file).is_file() and file.split("/")[-1] in text
    everything = "".join((skill / f).read_text() for f in ("SKILL.md", "contract.md", "own-problem.md", "campaign.md"))
    for command in ("contract families", "contract new", "problem new", "problem check", "problem freeze", "agenticdd create",
                    '--rehearsal --open-ended --floors tutorial --development --model "MODEL"'):
        assert command in everything, command
    for phrase in ("PYTHON -m pip install 'agenticdd>=1.3.1'", "PYTHON -m agenticdd doctor", "download.pytorch.org/whl/cpu"):
        assert phrase in everything, phrase
    assert "venv/bin/agenticdd" not in everything  # the commands are those of the environment the agent chose
    assert all(term in text for term in ("--ledger-storage", "compact-v1", "archive pack", "archive verify", "archive restore"))
    assert ">=1.3.1" in text and "v1.3.1" in text and "--update" in text
    assert "outside any source checkout" in text and "agenticdd doctor" in text
    for verb in ("next", "reply", "wait", "again", "answer", "summary"):
        assert f"M ROOT {verb}" in everything
    assert os.access(skill / "scripts" / "setup.sh", os.X_OK)
    assert subprocess.run(["sh", "-n", str(skill / "scripts" / "setup.sh")]).returncode == 0  # shell syntax


def test_the_campaign_rules_match_the_tutorial_file():
    rules = (PLUGIN / "skills" / "marvin" / "campaign.md").read_text()
    tutorial = (ROOT / "tutorial" / "MARVIN_AGENT.md").read_text()
    for sentence in ("Do not open the campaign folder", "Numbers come from the host", "stale campaign revision",
                     "Trust `preview_discovery`"):
        assert sentence in rules and sentence in tutorial


@pytest.mark.parametrize("version,launcher,ready", [
    ("1.1.0", True, False), ("1.1.0", False, False), ("1.3.0rc1", True, False),
    ("1.3.0", False, False), ("1.2.0", True, False), ("1.2.1", True, False), ("1.3.0", True, False),
    ("1.3.1rc1", True, False), ("1.3.1", False, False), ("1.3.1", True, True), ("1.10.0", True, True),
])
def test_setup_checks_installed_engine_without_installing(tmp_path, version, launcher, ready):
    # A disposable environment, stub imports and an empty tool path keep the fallback offline.
    env = tmp_path / "venv"
    venv.EnvBuilder(symlinks=True, with_pip=False).create(env)
    bin_dir = env / "bin"
    site = Path(subprocess.check_output(
        [bin_dir / "python", "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip())
    assert site.is_relative_to(env)
    if launcher:
        (bin_dir / "agenticdd-marvin").touch(mode=0o755)
    (bin_dir / "agenticdd").touch(mode=0o755)
    for name in ("agenticdd", "agenticdd_heilbronn", "torch", "nevergrad", "numpy", "scipy", "tiktoken",
                 "networkx", "matplotlib", "x_transformers", "sklearn", "threadpoolctl", "smac", "ConfigSpace"):
        (site / (name + ".py")).write_text(f"__version__ = {version!r}\n")
    # A newer source checkout must not disguise an older installed engine.
    (tmp_path / "agenticdd.py").write_text("__version__ = '1.3.1'\n")
    meta = site / "fixture-1.0.dist-info"
    meta.mkdir()
    (meta / "entry_points.txt").write_text("[agenticdd.discovery_tasks]\nheilbronn-square = fixture:main\n[agenticdd.discovery_checkers]\nheilbronn-square = fixture:check\n")
    result = subprocess.run(
        ["/bin/sh", str(PLUGIN / "skills/marvin/scripts/setup.sh")], cwd=tmp_path,
        env={**os.environ, "PATH": str(bin_dir), "PYTHONPATH": str(tmp_path),
             "AGENTICDD_HOME": str(tmp_path), "PIP_NO_INDEX": "1"},
        text=True, capture_output=True,
    )
    if ready:
        assert result.returncode == 0 and "engine ready" in result.stdout, result.stderr
    else:
        assert result.returncode != 0 and "engine ready" not in result.stdout
        assert "1.3.1" in result.stderr and "--update" in result.stderr
    assert "Installing" not in result.stdout
    if ready:
        (site / "tiktoken.py").write_text("raise ImportError('broken dependency')")
        broken = subprocess.run(["/bin/sh", PLUGIN / "skills/marvin/scripts/setup.sh"],
                                env=dict(PATH=str(bin_dir), HOME=str(tmp_path), AGENTICDD_HOME=str(tmp_path)),
                                text=True, capture_output=True)
        assert broken.returncode != 0 and "engine ready" not in broken.stdout

@pytest.mark.parametrize("flags,existing,python,ok", [
    ([], False, True, False), ([], True, True, False), (["--unknown"], False, True, False),
    (["--update", "--install"], True, True, False), (["--install"], True, True, False),
    (["--update"], False, True, False), (["--install"], False, False, False),
    (["--update"], True, False, False), (["--install"], False, True, True),
    (["--update"], True, True, True),
])
def test_setup_requires_explicit_consent(tmp_path, flags, existing, python, ok):
    env, log = installer(tmp_path, existing, python)
    run = subprocess.run(["/bin/sh", PLUGIN / "skills/marvin/scripts/setup.sh", *flags],
                         env=env, text=True, capture_output=True)
    records = log.read_text()
    assert "curl" not in records and "uv" not in records and "main" not in records
    if ok:
        assert run.returncode == 0, run.stderr
        assert records.count("refs/tags/v1.3.1.zip") == 2
        assert "download.pytorch.org/whl/cpu" in records
    else:
        assert run.returncode != 0 and not records
        assert existing == (tmp_path / "venv").exists()


def installer(root, existing, python):
    tools = root / "tools"
    tools.mkdir()
    log = root / "calls"
    log.touch()
    def stub(name, script):
        p = tools / name
        p.write_text("#!/bin/sh\n" + script + "\n")
        p.chmod(0o755)
    stub("python3", """
case "$*" in
  *" -c "*|-c*) exit "$BAD" ;;
  *"-m venv"*) echo venv >> "$LOG"
     /bin/mkdir -p "$AGENTICDD_HOME/venv/bin"
     /bin/ln -s "$0" "$AGENTICDD_HOME/venv/bin/python" ;;
  *"-m pip"*) echo "$*" >> "$LOG"
     case "$*" in
       *torch*) exit "$CPU" ;;
       *agenticdd*) /bin/ln -sf "$0" "$AGENTICDD_HOME/venv/bin/agenticdd-marvin"
                     /bin/ln -sf "$0" "$AGENTICDD_HOME/venv/bin/agenticdd" ;;
     esac ;;
  *) test -x "$AGENTICDD_HOME/venv/bin/agenticdd-marvin" ;;
esac
""")
    for name in ("curl", "uv", "sh", "pip"):
        stub(name, 'echo "$0" >> "$LOG"\nexit 1')
    stub("uname", "echo Linux")
    (tools / "mkdir").symlink_to("/bin/mkdir")
    if existing:
        path = root / "venv/bin"
        path.mkdir(parents=True)
        (path / "python").symlink_to(tools / "python3")
    return dict(PATH=str(tools), AGENTICDD_HOME=str(root), LOG=str(log), CPU="0",
                BAD=str(int(not python)), HOME=str(root)), log


def test_setup_cpu_failure_and_development_override(tmp_path):
    env, log = installer(tmp_path, False, True)
    script = PLUGIN / "skills/marvin/scripts/setup.sh"
    for extra in (dict(AGENTICDD_SOURCE="/dev"), dict(AGENTICDD_REF="refs/heads/main")):
        assert subprocess.call(["/bin/sh", script, "--install"], env={**env, **extra})
        assert not log.read_text()
    assert subprocess.call(["/bin/sh", script, "--install"], env={**env, "CPU": "1"})
    assert "torch" in log.read_text() and "agenticdd @" not in log.read_text()
    assert not subprocess.call(["/bin/sh", script, "--update", "--development"],
                               env={**env, "AGENTICDD_REF": "refs/heads/fixture"})
    assert "refs/heads/fixture.zip" in log.read_text()



def test_setup_damaged_environment_cannot_upgrade_base_interpreter(tmp_path):
    import sys
    env, log = installer(tmp_path, True, True)
    # This interpreter resolves to the base prefix, like a missing pyvenv.cfg.
    # The stub intercepts every pip command, including a mistaken install.
    (tmp_path / "tools/python3").write_text(
        '#!/bin/sh\ncase "$*" in *"-m pip"*) echo pip >> "$LOG"; exit 1 ;; esac\n'
        f'exec "{sys.executable}" "$@"\n')
    assert subprocess.call(["/bin/sh", PLUGIN / "skills/marvin/scripts/setup.sh", "--update"], env=env)
    assert log.read_text() == ""
