# AgenticDD: Agentic Design Discovery

*Marvin the paranoid Agentic Android for Design Discovery*

AgenticDD searches for mathematical designs (point sets, packings, matrices, codes) that score well under an exact verifier. An LLM, **Marvin**, runs the campaign as a researcher would: it reads the problem, writes its own programs, decides what to run next and reports what it found. A flow model trained on good designs, and then post-trained while it searches (**FlowTTD**), proposes new ones. Nothing counts unless the verifier you supplied accepts it.

## The pipeline

0. You supply a **contract**: the design type, an exact verifier, the reward, the constraints, a target and a budget.
1. **Marvin** orchestrates and decides. The backend executes, keeps the ledger and enforces the floors.
2. Prior data are optional.
3. **Nevergrad and Marvin's own programs** produce the data. Runs are split into training, held-out and sealed reference sets.
4. A flow model is fitted to the elite designs (continuous or discrete conditional flow matching). Marvin chooses its settings, with **SMAC3** as adviser.
5. The sampler is checked (integration steps) and a radius sweep compares the learned field with two controls: the field switched off, and an undirected edit of the same size.
6. **Capture** compares flow samples with the sealed reference and checks for copies. The default rule requires the distribution check to pass.
7. Only then **FlowTTD**: the model proposes children of good parents, the verifier scores them, and the model is post-trained on the outcome.
8. A certified design, or a re-plan; and Marvin's report with the two histograms.

## Maintenance update 1.3.1

In protocol 6, an ordinary action after FlowTTD can leave the figures a revision behind. The backend omits expired plots and their appendix while keeping Marvin's accepted text available. Reading `inspect`, `status` or `summary` adds no charges and generates no figures. The next FlowTTD call or report opening refreshes the plots. If the backend cannot validate the evidence or the figure receipt, it still warns and withholds the affected report.

If the independent replay of an ordinary proposal times out, `propose_design` reports the timeout and releases the reservation. The backend charges the attempt once. You can retry if the stage and budget still allow it. For a declared fast reward, the existing deferred check keeps a pending target claim.

With approval, upgrade the engine in your chosen environment with `python -m pip install --upgrade 'agenticdd>=1.3.1'` and run `python -m agenticdd doctor`. The plugin fallback `sh plugin/skills/marvin/scripts/setup.sh` only checks the environment. With explicit approval use `--install` for a new environment or `--update` for an existing one. It requires Python 3.10–3.13 and uses the pinned v1.3.1 archive. Python setup is separate.

## Ledger storage in 1.3.0

For a **new protocol 6 campaign**, add `--ledger-storage compact-v1` to `agenticdd contract new`, or set `"ledger_storage": "compact-v1"` in the contract before signing it. The choice is fixed for the campaign. Omit the key for the original SQLite layout. Existing campaigns keep their layout. Older engines cannot read compact databases.

Compact storage preserves occurrence IDs and the exact serialized observation, including copies. Each packet has its own checksum and a 64 MiB limit before compression. The backend still records every draw. Savings depend on the problem and apply to the occurrence table. Allow space for the remaining tables, checkpoints, fit corpora, SQLite journals and backups. Compression costs CPU time and can affect how much work fits on a clock.

For a **settled protocol 6 campaign**, stop all other processes using the folder. Both layouts support an offline database archive on macOS or Linux with POSIX locks and atomic no-replace rename support on a local filesystem.

```sh
agenticdd archive pack ROOT --out saved.agenticdd-archive
agenticdd archive verify saved.agenticdd-archive --campaign ROOT
# Only if the database is missing from its original folder
agenticdd archive restore saved.agenticdd-archive --campaign ROOT
```

Packing creates a new private directory with a compressed database and a receipt. It verifies a scratch restore and keeps the original database. The default codec is LZMA. Use `--codec gzip` for gzip. Allow room for the archive and an uncompressed verification copy. Verification also needs room for a full copy. Restore refuses to overwrite an existing database.

Keep the original folder at its original path, including its lock, frozen instructions, checkpoints, fit corpora, programs and source traces. The archive covers the database alone. Keep it private alongside a trusted receipt. It contains private records and provides neither encryption nor authentication against a person who replaces both files. Unsettled actions, interrupted campaigns, outstanding final checks and SQLite sidecars prevent archiving. There is no automatic deletion or migration.

## Maintenance update 1.2.1

Protocol 6 inspection remains available after an incomplete fit. A direct target proposal can keep its certificate after a later private draw if the ledger proves the earlier public origin. Private split membership always blocks publication. Historical reports preserve certificate indices and warn when evidence or plots are withheld. A recorded target stop can lack a public certificate. Old files and transcripts remain on disk, so use the current summary and its validated figure paths.

On a declared fast reward, the backend saves completed work before optional checks and keeps unconfirmed target candidates pending. The initial reserve must accommodate five checks. Later capacity follows the median completed time with the original estimate as a lower bound. A slower estimate can reduce the final allowance without ending the search. A timeout leaves work outstanding. The final pass runs at most once within the campaign clock. Report the highest checked score among confirmed designs, its fast reward and any outstanding checks. Numerical results are computed values.

## Changes in AgenticDD 1.2.0

The contract format stays at `"agenticdd": 1`. The following choices apply to protocol 6. Omit them to keep the existing search and capture rules.

- On a native categorical transformer with an independent uniform source, Marvin can set `"endpoint_skip": "source-posterior-v1"` at fit. This raises the logit of the symbol shown at low noise. Refits keep the same setting.
- A contract can set `"capture": "evidence"` to require Marvin's recorded launch decision or `"capture": "gate"` to require the sequential test to pass. Both modes require `capture_margin`. The backend keeps the reference private and reports validity and copies.
- A contract can set `"parent_selection": "lineage-puct-v1"` to count visits along a design's ancestry and retain them across live calls. The default selector restarts its counts each call.

For discrete tasks under protocol 6, you can ask Marvin to set `"corruption": "exact-count"` on `screen` and keep it in `recipe`. The default, `"bernoulli"`, selects each site independently with probability equal to the radius. With `"exact-count"`, a radius of 0.02 on 16 sites selects one site uniformly, so the sampler and FlowTTD use an effective radius of 1/16. The source can redraw the original symbol. Changing the law requires a fresh screen and capture.

Problems declaring a fast reward use it during search. The backend checks leading designs independently and reserves time for a final pass. An unchecked fast reward is provisional. The report distinguishes confirmed values from outstanding checks.

Only public classes can earn a certificate. A later draw of a private class cannot end discovery. An ineligible historical certificate is withheld at its original index. The ledger keeps its existing occurrence format. Large campaigns can still require several gigabytes of disk space.

## The quickest way: the plugin

With the plugin, you describe your problem in words in Claude Code or Codex. The agent, as Marvin, installs the engine, writes the contract with you, asks for your confirmation, runs the campaign and reports. You type no commands after the installation.

**Claude Code** (terminal or desktop app):

```
/plugin marketplace add Baran-phys/Agentic-Design-Discovery
/plugin install agenticdd@agentic-design-discovery
/reload-plugins
```

**Codex**:

```
codex plugin marketplace add Baran-phys/Agentic-Design-Discovery
```

Then open the plugin list (`/plugins` in the terminal, or Plugins in the app), choose the marketplace `agentic-design-discovery` and install `agenticdd`.

Then write, for example:

> Place 13 points in the unit square so that the smallest triangle spanned by any three of them is as large as possible.

What happens:

1. **Engine.** The 1.3.1 plugin requires AgenticDD 1.3.1 or later. Approve an upgrade before using an older installation with this plugin. On first use the agent looks for it in your Python environment and asks before installing it. With PyTorch already present the download is about 100 MB; otherwise about 300 MB (about 1.2 GB on disk, most of it PyTorch).
2. **Contract.** The agent studies your problem, asks what it needs, and shows you the contract in plain words: design, reward, target, time and CPUs. It proposes a clock of two hours and asks how long you want to give: the clock is the time Marvin has for the search. One pass through the pipeline takes 15 to 30 minutes for Heilbronn with 13 points in the measured campaigns; after that Marvin keeps improving the result until the clock ends. The host's pilot times your problem on your machine and says when the clock must be longer. No clock runs yet. The campaign starts only after your yes.
3. **Campaign.** The model you started the chat with plays Marvin through the host's channel. The campaign is open-ended: after one pass through the pipeline Marvin keeps improving the result until the clock you agreed on ends, until it judges that nothing more can be gained, or until you tell it to stop. The pipeline, the floors and the gates are those described below. Questions of Marvin's reach you in the chat.
4. **End.** You get Marvin's final report, the best value of each stage and two figures. Campaigns are kept in `~/AgenticDD/`.

**Your own problem.** If your problem is not a shipped family (Heilbronn points in the square, equal spheres in the cube), the agent first writes an exact verifier and an independent checker with you, tests them against designs whose value you know, runs a one-minute miniature campaign, and freezes the problem after your yes. Four kinds of design are supported: arrays of real numbers of fixed size (points, vectors), sequences over a small set of integers (signs, bits, codes), graphs on labelled vertices, and permutations (also subsets, as the first k entries). The reward is an exact integer by default; a floating-point reward is allowed and is then labelled numerical: computed, not certified. One verification must take at most about 20 ms, because the data stage calls it about 300,000 times. The report states that the verifier was written by the agent and confirmed by you.

The agent can read your files, and the campaign folder holds the sealed reference set that Marvin must never read. The plugin's instructions forbid it; the host cannot enforce it on this route.

## Install by hand

```bash
pip install 'agenticdd>=1.3.1'  # in your chosen Python 3.10+ environment
agenticdd doctor           # checks the installation and prints the paths of its commands
```

On Linux without PyTorch, install the CPU build first, or pip fetches the GPU build of about 2.5 GB: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

From a checkout, for development:

```bash
git clone https://github.com/Baran-phys/Agentic-Design-Discovery.git
cd Agentic-Design-Discovery
python -m venv .venv && source .venv/bin/activate
pip install ./examples/heilbronn          # the example problem (first: the engine depends on it)
pip install -e ".[providers,test]"
```

Python 3.10 or newer. A GPU is not needed for the tutorial.

## First run: Heilbronn's triangle problem

Place 13 points in the unit square so that the smallest triangle spanned by three of them is as large as possible. The contract is `examples/heilbronn/contract.json`.

```bash
# without an LLM: a fixed driver takes every stage in order
agenticdd create runs/heilbronn --contract examples/heilbronn/contract.json --tutorial --development --no-llm
agenticdd run runs/heilbronn
agenticdd inspect runs/heilbronn        # the state, as JSON
```

The figures are written to `runs/heilbronn/figures/revision-N/`: `capture.png` and `boosting.png`, each with a table of its bins.

`--tutorial` selects floors for a laptop run of roughly 15 to 30 minutes (see [Floors](#floors)). The notebook `tutorial/AgenticDD_tutorial.ipynb` walks through such a run; `tutorial/AgenticDD_tutorial_executed.ipynb` is a copy with the outputs of one run (2 CPUs, 28 minutes for both campaigns). `--development` is required for any campaign that is not signed by a mathematician.

## With Marvin

Marvin can be any model with tool calling.

```bash
# Anthropic (ANTHROPIC_API_KEY), OpenAI (OPENAI_API_KEY)
agenticdd create runs/h13 --contract examples/heilbronn/contract.json --brief examples/heilbronn/brief.md \
    --tutorial --development --model MODEL_NAME --provider anthropic
agenticdd run runs/h13

# a local model served by Ollama (OLLAMA_BASE_URL) or by any OpenAI-compatible server
agenticdd create runs/h13 ... --model MODEL_NAME --provider ollama
agenticdd create runs/h13 ... --model MODEL_NAME --provider openai-compatible
agenticdd run runs/h13 --base-url http://localhost:8000/v1 --context-window 32768
```

The clock is real time and also runs while the model thinks. On 2 CPUs a model-driven campaign at the tutorial floors took 26 minutes and two campaigns with a 30-minute clock ran out of time: with fewer than 4 CPUs set `wall_seconds` to 3600 or more. A campaign that runs out of time ends (state `budget_review`) and cannot be continued. The same holds when one stage runs out of its share of the clock. Keep the campaign folder on a local disk: the host records every verified design on disk at once, and on a network or parallel file system the data stage is several times slower. More CPUs or a GPU do not shorten the data stage. With `--rehearsal --floors tutorial` in place of `--tutorial`, a failed default capture check is recorded and the campaign goes on. Explicit capture modes still require a launch verdict or a passing test. A rehearsal ends when the minimum of FlowTTD is done; with `--open-ended` it stays open after that, and Marvin goes on (more FlowTTD, other settings, back to the data stage) until it ends the campaign with its report or the clock runs out.

### Claude Code or Codex as Marvin

Without `--provider`, the host does not call a model itself. It hands out each request and waits for the reply. A coding agent plays Marvin through the command `agenticdd-marvin`:

```bash
agenticdd create runs/agent --contract my-contract.json --brief examples/heilbronn/brief.md \
    --rehearsal --open-ended --floors tutorial --development --model coding-agent
```

Then open the agent in this folder and tell it:

> Read tutorial/MARVIN_AGENT.md and play Marvin for the campaign in runs/agent. Start now.

`tutorial/MARVIN_AGENT.md` holds the agent's instructions: the five commands (`next`, `reply`, `wait`, `again`, `answer`), the reply format and the rules. Questions of Marvin's to the mathematician reach you in the agent's chat. The agent has access to your files, and the campaign folder holds the sealed reference set; the instructions forbid reading it, but only the provider route above enforces that.

The exchange underneath is two commands, which any other program can use as well:

```bash
agenticdd request runs/agent > request.json     # system prompt, messages and tools
agenticdd respond runs/agent reply.json         # {"request_id": ..., "response": {"content": ..., "tool_calls": [...]}}
```

Marvin's prompt is `src/agenticdd/marvin/MARVIN.md`. Its tools are listed in `src/agenticdd/marvin/FLOWTTD_REFERENCE.md`, which is generated from real calls.

### Marvin's programs

In the data stage Marvin may write an optimizer of its own. It passes a program that defines `generate(seed)` with the settings of the data stage. The host runs it once per seed in a sandbox (numpy and scipy, no network, no files, a CPU limit), verifies every returned design and treats each run like an optimizer run: each run goes to the set (training, held-out, sealed reference) that still lacks most. Nevergrad is Marvin's choice: with `"optimizer": "none"` in the settings of the data stage, only program runs fill the sets. When runs are missing, the result says so (`program_runs_needed`).

## Your own problem

A problem is one Python file with a `Task` class and an independent checker, plus a contract. Copy `examples/heilbronn/` and change:

| In the file | What it says |
|---|---|
| `Task.__init__`, `specification` | the parameters of a design type (here: the number of points) |
| `prior`, `nevergrad_space` | a random design and the search space of the optimizer |
| `encode`, `decode` | between a design and the array the flow model works with |
| `verify` | the exact verdict: valid or not, the reward as an integer, and a key that is equal for designs you count as the same |
| `replay` | an independent check of validity, class key and score. For a declared fast reward the checked score may exceed the fast score. Otherwise the scores must agree. |
| `constraints`, `admissible` | hard constraints, if any |
| `sampler_constraints`, `check_sampler_constraints` | optional: named constraints by which Marvin may steer the Euler PCFM sampler, with values it chooses. They do not change what is valid |
| `features` | a few summary numbers of a design |
| `rms_points` (point sets only) | lets the host recognise near-copies of training designs |
| `reward_display` | the unit in which figures show the reward |

Then name the two entry points in `setup.cfg`, install the folder with `pip install ./my-problem`, write the contract and run it as above. Rewards must be exact (integers or fractions) and oriented so that larger is better.

## Floors

A floor is a minimum the host enforces: so many training designs, so many fit passes, so many FlowTTD iterations. The registered floors are in `src/agenticdd/marvin/floors.json`; they are sized for a cluster.

- `--tutorial` uses `src/agenticdd/marvin/floors.tutorial.json`. Every value there has a note. Every histogram still rests on at least 512 samples.
- `--floors FILE` uses your own file of the same shape. Only the values you name change; a name that is not a registered floor is refused.
- `--rehearsal` uses tiny floors by default and can continue after a failed default capture check. Explicit capture modes still apply. A rehearsal cannot certify a design.

Other floors than the registered ones are for development campaigns only, and the report states which set was used.

## Tests

Run the full suite from the source checkout. The offline package tests use the project's build tools, `setuptools` and `wheel`, in the test environment.

```bash
python -m pytest tests -q
```
