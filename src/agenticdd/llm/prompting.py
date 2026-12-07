"""Assemble Marvin instructions used in new v2 host sessions."""
from pathlib import Path
from typing import Optional


PROMPT_DIR = Path(__file__).with_name("prompts")
_MODE_FILES = {
    "off": ("CODING.md",),
    "optional-nft": ("CODING.md", "OPTIONAL_NFT.md", "FLOWBOOST_REF.md"),
    "full-nft": ("CODING.md", "FLOWBOOST_REF.md"),
    "typed": ("TYPED.md", "FLOWBOOST_REF.md"),
}


def marvin_prompt(mode: str, *, task_reference: Optional[str] = None) -> str:
    """Render the system prompt. Pass the shared mathematical brief as user text.

    task_reference, when supplied, is trusted documentation for an installed
    task adapter, such as its checker command and accepted candidate format.
    """
    if mode not in _MODE_FILES:
        raise ValueError(f"unknown marvin mode: {mode}")
    files = ("SYSTEM.md", *_MODE_FILES[mode])
    parts = [(PROMPT_DIR / name).read_text(encoding="utf-8").strip() for name in files]
    if task_reference:
        parts.append(task_reference.strip())
    return "\n\n".join(parts)
