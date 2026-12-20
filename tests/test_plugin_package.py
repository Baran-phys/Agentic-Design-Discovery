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
    assert claude["version"] == __version__ == "1.2.0"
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
    for phrase in ("PYTHON -m pip install 'agenticdd>=1.2.0'", "PYTHON -m agenticdd doctor", "download.pytorch.org/whl/cpu"):
        assert phrase in everything, phrase
    assert "venv/bin/agenticdd" not in everything  # the commands are those of the environment the agent chose
    assert ">=1.2.0" in text and "--update" in text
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
    ("1.1.0", True, False), ("1.1.0", False, False), ("1.2.0rc1", True, False),
    ("1.2.0", True, True), ("1.10.0", True, True),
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
    for name in ("agenticdd", "agenticdd_heilbronn", "torch", "nevergrad"):
        (site / (name + ".py")).write_text(f"__version__ = {version!r}\n")
    # A newer source checkout must not disguise an older installed engine.
    (tmp_path / "agenticdd.py").write_text("__version__ = '1.2.0'\n")
    meta = site / "fixture-1.0.dist-info"
    meta.mkdir()
    (meta / "entry_points.txt").write_text("[agenticdd.discovery_tasks]\nheilbronn-square = fixture:main\n")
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
        assert "1.2.0" in result.stderr and "--update" in result.stderr
    assert "Installing" not in result.stdout
