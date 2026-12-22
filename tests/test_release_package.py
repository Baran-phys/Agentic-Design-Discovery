"""Build the two distributions offline from a disposable source tree."""
from configparser import ConfigParser
from email.parser import BytesParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

from agenticdd import __version__
from agenticdd.core import profile
from test_core_host import brief


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ("ledger_archive", "lineage_analysis", "lineage_rehearsal",
           "lineage_replay", "rehearsal_storage", "storage_budget")
STORAGE_TESTS = ("archive_cli", "archive_stream", "campaign_archive", "compact_ledger",
                 "compact_runtime", "compact_replay", "occurrence_codec")
RESOURCES = {
    "core/occurrence_codec.py", "core/compact_ledger.py", "core/archive_stream.py",
    "core/campaign_archive.py", "archive_cli.py",
    "core/certificates.py", "core/exact.py", "flow/discrete.py", "marvin/capture_panel.py",
    "marvin/capture_process.py", "sampling/parent_selection.py",
    "marvin/CAPTURE.md", "marvin/MARVIN.md", "marvin/FLOWTTD_REFERENCE.md",
    "marvin/cl100k_base.tiktoken.gz", "marvin/floors.json", "marvin/floors.tutorial.json",
    "core/floors.json", "core/MARVIN.md", "sampling/floors.json", "llm/vendored/LICENSE",
    "llm/prompts/CODING.md", "llm/prompts/FLOWBOOST_REF.md", "llm/prompts/OPTIONAL_NFT.md",
    "llm/prompts/SYSTEM.md", "llm/prompts/TYPED.md",
}


@pytest.fixture(scope="module")
def distributions(tmp_path_factory):
    base = tmp_path_factory.mktemp("distribution")
    for name in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"):
        if (ROOT / name).is_file():
            shutil.copyfile(ROOT / name, base / name)
    shutil.copytree(ROOT / "src/agenticdd", base / "src/agenticdd",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("tests/test_discrete_golden.py", "tests/test_discrete_campaign_golden.py",
                 "tests/test_certificate_eligibility.py", "tests/test_exact_interruption.py", "tests/test_report_recovery.py"):
        (base / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, base / name)
    for test in STORAGE_TESTS:
        path = f"tests/test_{test}.py"
        shutil.copyfile(ROOT / path, base / path)
    # Exercise exclusions even in a publication tree where the originals are absent.
    private = ["docs/superpowers/reports/internal.md", "runs/example.db",
               "scripts/measure_active_ledger.py", "tests/test_compact_measurements.py",
               "study.agenticdd-archive/receipt.json"]
    private += [f"tests/test_{key}.py" for key in PRIVATE] + [f"scripts/{key}.py" for key in PRIVATE]
    for name in private:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("private fixture")
    subprocess.run(
        [sys.executable, "-c", "from setuptools.build_meta import build_sdist, build_wheel\n"
         "build_sdist('dist')\nbuild_wheel('dist')"],
        cwd=base, env={**os.environ, "PYTHONPATH": "", "PIP_NO_INDEX": "1"}, check=True,
    )
    wheel, = (base / "dist").glob("*.whl")
    source, = (base / "dist").glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as binary, tarfile.open(source) as archive:
        yield binary, {p.name.split("/", 1)[1]: p for p in archive if p.isfile()}, archive


def test_engine_version_and_commands(distributions):
    wheel, files, archive = distributions
    metadata, = (p for p in wheel.namelist() if p.endswith(".dist-info/METADATA"))
    info = metadata.rsplit("/", 1)[0]
    for data in (wheel.read(metadata), archive.extractfile(files["PKG-INFO"]).read()):
        package = BytesParser().parsebytes(data)
        assert package["Name"] == "agenticdd"
        assert package["Version"] == __version__ == "1.3.0"
    scripts = ConfigParser()
    scripts.read_string(wheel.read(info + "/entry_points.txt").decode())
    assert dict(scripts["console_scripts"]) == {
        "agenticdd": "agenticdd.__main__:main", "agenticdd-marvin": "agenticdd.agent_bridge:main",
    }


def test_resources_in_both_distributions(distributions):
    wheel, files, archive = distributions
    for name in RESOURCES:
        path = "agenticdd/" + name
        expected = (ROOT / "src" / path).read_bytes()
        assert wheel.read(path) == archive.extractfile(files["src/" + path]).read() == expected
    for test in (*STORAGE_TESTS, "discrete_golden", "discrete_campaign_golden", "certificate_eligibility", "exact_interruption", "report_recovery"):
        assert f"tests/test_{test}.py" in files


def test_research_files_stay_local(distributions):
    wheel, files, _ = distributions
    for name in list(files) + wheel.namelist():
        assert not name.startswith(("docs/superpowers/", "runs/"))
        assert name not in {f"scripts/{key}.py" for key in PRIVATE}
        assert name not in {f"tests/test_{key}.py" for key in PRIVATE}
        assert "measure_active_ledger" not in name and "compact_measurements" not in name
        assert ".agenticdd-archive/" not in name
    assert not any(name.startswith(("tests/", "scripts/")) for name in wheel.namelist())


def test_public_contract_only_enables_storage_when_requested():
    contract = dict(brief(7), discovery_protocol=6)
    assert "ledger_storage" not in profile.validate_contract(contract)
    compact = dict(contract, ledger_storage="compact-v1")
    assert profile.validate_contract(compact) == compact
    with pytest.raises(ValueError, match="ledger_storage"):
        profile.validate_contract(dict(contract, ledger_storage="compact"))


def test_public_tree_excludes_only_the_named_research_tools():
    patterns = set((ROOT / ".gitignore").read_text().splitlines())
    assert {"/docs/superpowers/", "/scripts/measure_active_ledger.py",
            "/tests/test_compact_measurements.py", "*.agenticdd-archive/"} <= patterns
    assert {f"/scripts/{key}.py" for key in PRIVATE} <= patterns
    assert {f"/tests/test_{key}.py" for key in PRIVATE} <= patterns
    assert not patterns.intersection({"scripts/", "tests/", "docs/", "/scripts/", "/tests/", "/docs/"})


def test_release_documents_identify_the_engine_and_protocol_options():
    readme = (ROOT / "README.md").read_text()
    inventory = (ROOT / "MANIFEST.md").read_text()
    assert "1.3.0" in readme and "1.3.0" in inventory
    assert "1.2.0" in readme
    assert all(k in readme for k in ("compact-v1", "archive pack", "archive verify", "archive restore"))
    assert "1.2.1" in readme and "1.2.1" in inventory
    assert "125 Python modules" in inventory and "139 test modules" in inventory
    for setting in ("endpoint_skip", "exact-count", "capture_margin", "lineage-puct-v1"):
        assert setting in readme
