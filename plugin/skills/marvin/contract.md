# Phase 2: the contract

No campaign exists yet and no clock runs. Take the time to understand the problem.

## 1. Understand the problem

Read everything the mathematician gave you: their text, an attached paper, a website, a local folder with data or code. Use your own tools for this. Then make sure you can state all of the following; ask the mathematician where you cannot.

1. **The design.** What object is searched, and its size (how many points, which dimension, which matrix order).
2. **The reward.** The exact quantity, and whether it is maximised or minimised.
3. **Constraints.** What makes a design invalid.
4. **Sameness.** Which designs count as the same (symmetries, relabeling).
5. **The target.** The best value known, with its source. Look it up if you can, show the source, and let the mathematician confirm it. If none is known, agree on a value that would be worth reporting.
6. **The budget.** How long the campaign may run and on how many CPUs. Propose **two hours** and the machine's CPUs (at most 8). Find the CPUs with `python3 -c "import os; print(os.cpu_count())"`; never name more CPUs than the machine has. More CPUs or a GPU do not shorten the data stage, which verifies and records one design at a time; the engine runs on the CPU. The clock is real time from the moment the campaign is created and also runs while you think. It is an upper bound, not the length of the campaign: a campaign ends by itself when capture and the minimum of FlowTTD are done, which for Heilbronn with 13 points took 15 to 30 minutes in the measured campaigns. Every stage may use only its share of the clock (the data stage 45%, the radius sweeps together 6%, the capture panels 5%), so a short clock does not make a campaign faster; it only leaves no room for a second sweep or panel. Propose less than two hours only when the mathematician asks for it, and never less than the clock check recommends.
7. **Prior knowledge.** Known good designs or structure the mathematician wants you to use.

## 2. Find the family

```bash
~/.agenticdd/venv/bin/agenticdd contract families
```

| Family | Problem | Parameter | Reward and target |
|---|---|---|---|
| `heilbronn-square` | n points in the unit square, largest smallest triangle | `--count n` (3 to 64) | reward = twice the smallest area in ticks squared, with 10^7 ticks to the side. A target area A is the integer `round(2 * A * 10**14)`. For n = 13 the best known value is built in |
| `unit-cube-packing` | n equal spheres in the unit cube, largest radius | `--count n` (2 to 64) | reward = radius in ticks, with 10^9 ticks to the side. A target radius r is `round(r * 10**9)` |

If the problem is one of these, go on with step 3. If it is not, tell the mathematician that the problem needs its own exact verifier, which you will write and test with them first, and read `own-problem.md`. Never bend a problem to fit a family it does not belong to.

## 3. Write the contract and the brief

```bash
mkdir -p ~/AgenticDD
~/.agenticdd/venv/bin/agenticdd contract new --family heilbronn-square --count 13 \
    --wall 7200 --cpus 8 --out ~/AgenticDD/NAME.contract.json \
    --brief-out ~/AgenticDD/NAME.brief.md --notes "the mathematician's own remarks, in their words"
```

- Add `--target INTEGER` when the family has no built-in target for this size.
- **The clock check.** The command ends with `CLOCK CHECK`: the host's pilot times this problem on this machine (a few seconds to a minute) and says how long the engine alone needs and how long the clock must be for the stages' shares. When it says `TOO SHORT` or `TIGHT`, run the command again with the `--wall` it recommends, and tell the mathematician why the campaign needs that long. Never start a campaign on a contract whose clock check said `TOO SHORT`: it would stop at its first stage.
- The command checks the contract with the host's own rules and prints it in plain words. If it refuses, read the message and correct the input.
- `--notes` carries what the mathematician told you beyond the standard brief: structure they expect, references, what they care about. Marvin reads the brief during the campaign.

## Where campaigns run

Campaigns run on this machine, in this chat, with their folder on a **local disk** (`~/AgenticDD` on a laptop). The host records every verified design on disk at once; on a network or parallel file system (a cluster's home or scratch) the data stage is several times slower and runs out of its share of the clock. If the mathematician asks for a cluster: say that this version has no batch route, that Marvin cannot be handed to a batch job, and that the only supported way is this chat running inside an interactive allocation, with the campaign folder on the node's local disk and copied away at the end. Do not improvise another route.

## 4. Get the confirmation

Show the mathematician the plain-word contract that the command printed, complete, and the notes you added. Then ask, in one sentence, whether this is the problem they want searched and whether the campaign may start.

- Start only after an explicit yes.
- If they correct something, write the contract again and show it again.
- From the moment the campaign is created, the contract and the verifier are fixed. Say so.

Then read `campaign.md`.
