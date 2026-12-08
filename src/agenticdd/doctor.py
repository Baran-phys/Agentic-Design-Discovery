"""`agenticdd doctor`: is this Python environment ready for a campaign, and where are its commands?

An agent's shell starts fresh with every call, so an activated environment does not last. The doctor prints the
full paths of the two commands; use those paths in every later call.
"""
import os
import sys
from pathlib import Path

NEEDED = ("numpy", "scipy", "torch", "nevergrad", "smac", "sklearn", "matplotlib", "tiktoken", "x_transformers")


def command(name, module):
    """The installed command next to this Python, else the module form, which always works."""
    for folder in (Path(sys.executable).parent, Path(sys.argv[0]).resolve().parent):
        for candidate in (folder / name, folder / (name + ".exe")):
            if candidate.is_file():
                return str(candidate)
    return f"{sys.executable} -m {module}"


def main(argv=None):
    import importlib
    import importlib.metadata as metadata

    import agenticdd

    missing, versions = [], {}
    for name in NEEDED:
        try:
            versions[name] = getattr(importlib.import_module(name), "__version__", "")
        except Exception as error:  # a broken install counts as missing
            missing.append(f"{name} ({type(error).__name__})")
    problems = sorted(e.name for e in metadata.entry_points().select(group="agenticdd.discovery_tasks"))
    if "heilbronn-square" not in problems:
        missing.append("agenticdd-heilbronn (the Heilbronn problem)")
    if missing:
        print(f"AgenticDD {agenticdd.__version__} NOT READY in {sys.executable}\nmissing: " + ", ".join(missing))
        print(f"Install what is missing with:  {sys.executable} -m pip install agenticdd")
        return 1
    print(f"AgenticDD {agenticdd.__version__} ready | torch {versions['torch']} | Python {sys.version.split()[0]} | "
          f"{os.cpu_count()} CPUs")
    print(f"python:           {sys.executable}")
    print(f"agenticdd:        {command('agenticdd', 'agenticdd')}")
    print(f"agenticdd-marvin: {command('agenticdd-marvin', 'agenticdd.agent_bridge')}")
    print("problems:         " + ", ".join(problems))
    return 0
