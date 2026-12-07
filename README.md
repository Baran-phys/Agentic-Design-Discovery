# AgenticDD: Agentic Design Discovery

*Marvin the paranoid Agentic Android for Design Discovery*

AgenticDD searches for mathematical designs (point sets, packings, matrices, codes) that score well under an exact verifier. An LLM, **Marvin**, runs the campaign as a researcher would: it reads the problem, writes its own programs, decides what to run next and reports what it found. A flow model trained on good designs, and then post-trained while it searches (**FlowTTD**), proposes new ones. Nothing counts unless the verifier you supplied accepts it.

## The pipeline

0. You supply a **contract**: the design type, an exact verifier, the reward, the constraints, a target and a budget.
1. **Marvin** orchestrates and decides. The host executes, keeps the ledger and enforces the floors.
2. Prior data are optional.
3. **Nevergrad and Marvin's own programs** produce the data. Runs are split into training, held-out and sealed reference sets.
4. A flow model is fitted to the elite designs (continuous or discrete conditional flow matching). Marvin chooses its settings, with **SMAC3** as adviser.
5. The sampler is checked (integration steps) and a radius sweep compares the learned field with two controls: the field switched off, and an undirected edit of the same size.
6. **Capture**: flow samples must reproduce the reward distribution of the sealed reference, without copying training designs.
7. Only then **FlowTTD**: the model proposes children of good parents, the verifier scores them, and the model is post-trained on the outcome.
8. A certified design, or a re-plan; and Marvin's report with the two histograms.

## Install

```bash
git clone https://github.com/Baran-phys/Agentic-Design-Discovery.git
cd Agentic-Design-Discovery
python -m venv .venv && source .venv/bin/activate
pip install -e ".[engine,providers,test]"
pip install ./examples/heilbronn          # the example problem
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

A model-driven campaign needs more time than the example contract's 30 minutes, because the clock is real time and also runs while the model thinks: set `wall_seconds` to 7200. With `--rehearsal --floors tutorial` in place of `--tutorial`, a failed gate is recorded and the campaign goes on.

### Claude Code or Codex as Marvin

Without `--provider`, the host does not call a model itself. It hands out each request and waits for the reply. A coding agent plays Marvin through the command `agenticdd-marvin`:

```bash
agenticdd create runs/agent --contract my-contract.json --brief examples/heilbronn/brief.md \
    --rehearsal --floors tutorial --development --model coding-agent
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
| `replay` | the same verdict by different code; a result is certified only if both agree |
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
- `--rehearsal` runs every stage in under a minute with tiny floors and never stops at a failed gate. It tests the plumbing, not the science.

Other floors than the registered ones are for development campaigns only, and the report states which set was used.

## Tests

```bash
python -m pytest tests -q
```

## Licence

MIT. `src/agenticdd/llm/vendored/` contains model-client code under its own MIT notice (see the `LICENSE` file there).
