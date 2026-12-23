# AgenticDD 1.3.1 release contents

The public source tree contains 125 Python modules under `src/agenticdd` and 139 test modules. The engine and both plugin manifests use version 1.3.1. The contract format remains `"agenticdd": 1`. The independently packaged Heilbronn example remains at 1.0.5.

| Area | Contents |
|---|---|
| Engine wheel | Python package, floor profiles, Marvin's instructions, capture supplement, reference sheet, tokenizer data, provider prompts and licence notices |
| Source distribution | Engine sources, build metadata, README, licences and public tests |
| Public repository | Also includes plugin files, examples, tutorial, reference fixtures, documentation and source checks used by the full suite |
| Local research | Design notes, internal reports, rehearsal and storage utilities, their tests, campaign ledgers and experimental storage code stay outside the release |

## Maintenance in 1.3.1

Protocol 6 distinguishes expired figures from evidence that cannot be published. A proposal replay timeout follows the existing deadline and accounting rules. The ledger layouts, campaign instructions, floors and contract format are unchanged.

## Storage in 1.3.0

Protocol 6 supports the optional `ledger_storage` contract key. The engine includes `core/occurrence_codec.py`, `core/compact_ledger.py` and the operator commands in `archive_cli.py`, `core/campaign_archive.py` and `core/archive_stream.py`. Seven test modules cover the two layouts, replay and offline transport. The study drivers, measurement harness, local tests, archives and receipts stay outside the distributions.

## Maintenance in 1.2.1

Protocol 6 keeps private provenance for direct target proposals and validates figure receipts. For declared fast rewards, private ledger tables also retain pending target inputs and individual completed check times. These tables belong to each campaign. No campaign records are distributed.

## Changes since 1.1.0

- Protocol 6 supports a categorical endpoint correction, a shared discrete path and an optional fixed number of corrupted sites.
- Optional capture modes support a recorded decision or a sequential test. A separate contract choice enables parent selection based on ancestry.
- Problems with declared fast rewards have an independent exact check and a final reserve within the clock.
- Certificate creation and publication respect final public class ownership and private splits. Historical certificate indices remain stable. The occurrence format is unchanged. Fast rewards use a separate table for exact checks.

## Original extraction

The original distribution was extracted by `build_v1.sh` from private development commit `5dbbc14f`. The following notes describe that extraction and subsequent additions. Their counts refer to the extraction.

## Left out

- The backends, prompts and data of other research projects.
- Past reports, slides and papers.
- 211 test files that test code which was left out.
- The command-line routes of the earlier task-specific campaigns, with session reconciliation for them (`reconcile_session`) and the old search controller.

## Tests that were left out

- 40 test files of kept code were left out because they read unpublished material or use an entry point that is not part of this release.
- 10 single tests were removed from kept files for the same reasons.

## Written for the original release

- `src/agenticdd/__main__.py`: the command-line entry.
- `src/agenticdd/llm/recovery.py`: only the atomic write that repairs a torn journal is carried over from the module of that name.
- `src/agenticdd/public_contract.py` and `tests/test_contract_field.py`: the contract field `"agenticdd": 1`.
- `src/agenticdd/marvin/MARVIN.md`: Marvin's prompt.
- `src/agenticdd/__init__.py`, `pyproject.toml`.
- `examples/contracts/cube21.json` and `docs/marvin-drafts/contract-cube21.md`: an example contract and its brief.
- Small guards: an unsupported contract version is a usage error; the recipe study says that it is not part of this release.

## Added after the extraction

These parts were written in this tree.

- `examples/heilbronn/`: the Heilbronn triangle problem as an installable example (task, independent checker, contract, brief), with `tests/test_heilbronn_example.py`.
- `src/agenticdd/marvin/programs.py`: Marvin's programs as a data source in the data stage, with `tests/test_marvin_programs.py`. `marvin/data_stage.py`, `core/source.py` and `core/runtime.py` were changed for it.
- `src/agenticdd/marvin/floor_profiles.py` and `floors.tutorial.json`: floor sets for development campaigns (`--tutorial`, `--floors`), with `tests/test_floor_overrides.py`.
- `marvin/figures.py`: histograms on equal-width bins with the maximum and the sample count in the legend, and the reward shown in the problem's own unit; `tests/test_figures_display.py`.
- `marvin/capture_classes.py`: the near-copy guard applies to any problem whose designs are point sets.
- `marvin/data_stage.py`, `take_split`: a held-out or reference set that must be cut to size is a fair sample of the designs above the threshold, no longer the best of them.
- `src/agenticdd/agent_bridge.py` (the command `agenticdd-marvin`) and `tutorial/MARVIN_AGENT.md`: a coding agent such as Claude Code or Codex plays Marvin; `tests/test_agent_bridge.py`.
- Data stage: Nevergrad is Marvin's choice (`"optimizer": "none"`); the stage stops early and names what is missing when Nevergrad cannot fill a set (`program_runs_needed`); a failed program call stops after its first run and is named (`program_failed`).
- Euler PCFM: Marvin sets the values of the sampler constraints that a problem offers (`sampler_constraints`); contract constraints keep the contract's values.
- Run loop: a model's reply without a tool call is answered with a reminder and the run goes on (`tests/test_marvin_provider_text_reply.py`); the recipe step is checked against the grid that the sweep measured.
- `README.md`, `tutorial/AgenticDD_tutorial.ipynb`, `MANIFEST.md`.
- Removed: the provenance file of the copied client code and its test. The licence notice of that code stays in `src/agenticdd/llm/vendored/LICENSE`.

## What does not carry over from the private repository

- Ledgers, signatures and seeded draws: the ledger file name, the schema tags, the signature namespaces and the strings from which seeds are derived contain the package name, which changed.
- One test pins a digest of the session format (`tests/test_host_limit_messages.py`); it was recomputed for the new schema tag.
- Marvin's prompt differs from the private one by one added paragraph (a design of Marvin's own that meets the target does not end the campaign) and one reworded sentence.

## Known leftovers

- Inside the code the engines are still told apart by `discovery_protocol` (4, 5, 6), and some identifiers and test names carry `v4`, `v5`, `v6` or `protocol`. A contract for this release says `"agenticdd": 1`.
- `admission.py` and `core/artifacts.py` keep inert special cases for one example package that is not published; `verification/instances.py` names instances of earlier studies.
- The h-vector example (`examples/discovery/packages/h-vector`, two-variable staircases) is kept as the small discrete example that many tests use; `core/source.py` and `core/runtime.py` have special cases for it.
- The recipe-study commands (`discovery recipe-init`, `suggest`, `predict`, `evaluate-recipe`, `recipe-recover`) belong to an earlier study; their worker script is not published and they stop with a message.
- `docs/marvin-drafts/` holds the copies of the prompt and the reference sheet that the build script checks, and the prototype and calibration of the capture decision.
- Some docstrings and the prompts of the earlier engines (`llm/prompts/`) still describe the private repository.
- `agenticdd --help` prints only the three-line usage; the options of `create` show with `create --contract FILE --help`.
