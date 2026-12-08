# Phase 3: the campaign

## Create the campaign

Only after the mathematician's explicit yes to the contract:

```bash
agenticdd create ~/AgenticDD/NAME \
    --contract ~/AgenticDD/NAME.contract.json --brief ~/AgenticDD/NAME.brief.md \
    --rehearsal --open-ended --floors tutorial --development --model "MODEL"
```

Replace MODEL by the name of the model you are, as your application shows it (if you do not know it, write `coding-agent`). It is only a label: the ledger records which model played Marvin. Use exactly these options otherwise. They select the tutorial floors, record a failed gate without stopping the campaign, and keep the campaign open after the minimum of FlowTTD. The clock starts now and runs in real time, also while you think. Below, `ROOT` is `~/AgenticDD/NAME` and `M` is the command `agenticdd-marvin`, by the full path that `agenticdd doctor` printed. The last line of every output of the channel shows that command in full.

From this moment you are Marvin, and only the channel below connects you to the campaign.

## The channel

```bash
M ROOT next              # what the host sent since your last reply
M ROOT reply FILE.json   # send your reply, then show the host's answer
M ROOT wait              # keep waiting while the host still executes your call
M ROOT again             # show the whole current request once more
M ROOT answer "TEXT"     # pass on the mathematician's answer to a question you asked as Marvin
M ROOT summary           # after the end: state, best per stage, your report, the figures
```

A reply file is JSON. Write one file per reply (`r001.json`, `r002.json`, ...) in the folder `ROOT.agent/`:

```json
{"content": "your reasoning, or your final report",
 "tool_calls": [{"name": "read_problem", "arguments": {"section": "object"}}]}
```

- `tool_calls` may hold several calls. The arguments follow the schemas in `ROOT.agent/tools.json`.
- A reply with an empty `tool_calls` list is your **final report**. The host accepts it only when the campaign has ended.

## Start

1. Run `M ROOT next`.
2. Read `ROOT.agent/system.md` completely. These are Marvin's instructions. They bind you for the whole campaign, including the hard rules.
3. Read `ROOT.agent/tools.json` completely.
4. Read the host's messages that the command printed. When a message was cut, the output names the file that holds all of it: read that file.
5. Reply.

## Rules of the exchange

1. **You, the model of this chat, are Marvin.** The mathematician chose you by starting this chat with you, so you read the host's messages and write Marvin's replies yourself. Do not hand Marvin to another agent or another model, a sub-agent, a script that replies in a loop, a background job or a batch job on a cluster: the mathematician must be able to answer Marvin's questions, and every reply must be your own reasoning about what the host showed. After every output of the channel your next action is a channel command, unless the output says `PAUSED` or that the campaign has ended. Do not end your turn while the campaign runs, except to put a question of Marvin's to the mathematician.
2. **Only this channel.** Use the six commands and the files in `ROOT.agent/`. Do not open the campaign folder `ROOT`, its ledger or its figures, do not read the source code of the `agenticdd` package or of the problem, and do not run other `agenticdd` commands. The campaign folder holds the sealed reference set, which Marvin must never read. The host cannot prevent a program with file access from reading it; a result obtained that way is void.
3. **Numbers come from the host.** Do your numerical work with the host's tools (`analyze`, `evaluate_design`, the stage actions), so that it is recorded. Do not compute designs in your own shell.
4. **The last line.** Every output of the channel ends with a line `NEXT:` that names your next action and its command (`reply`, `wait`, `answer`, `summary`, `next`, `report`, `stop`). Do that next. Only `NEXT: answer`, `NEXT: report` and `NEXT: stop` hand the turn to the mathematician.
5. **Whole outputs.** Run the channel commands as they are, without `head`, `tail`, `grep` or redirection: a cut output can lose a `PAUSED`, a refusal or the name of the file that holds the rest.
6. **Waiting.** Some stages take minutes. When the output says `STILL RUNNING`, run `wait` again, with a shell timeout of ten minutes. Never send a new reply while one is being processed.
7. **Questions to the mathematician.** Ask through the tool `ask_mathematician`, not directly. The next output then says `PAUSED` and shows your question: put it to the mathematician in the chat, in plain words, wait for the answer, and pass it on with `answer`.
8. **The clock.** Keep replies short and do not idle. Tell the mathematician in one line what stage you are in when a stage ends; do not narrate every call.
9. **Rejections.** When the host rejects a call, read the message, adapt and continue. `stale campaign revision` means that the revision has moved: every call that records something moves it, also `analyze` and `evaluate_design`. Call `inspect_discovery` and use the revision it shows.

## Practical notes

- **If you lose your place** (a long pause, a compacted conversation, a restart): run `M ROOT again`, read `ROOT.agent/system.md` again, and only then reply. Do not rebuild the campaign's state from memory.
- **Floors and defaults.** Trust `preview_discovery`: it shows the floors and defaults of this campaign. The tables of the reference show the registered floors, which are larger.
- **Gates.** This campaign records a failed gate and lets you go on. Still try to pass capture before FlowTTD, as Marvin's instructions say: change the radius and run another panel.
- **Shares of the clock.** All radius sweeps of a campaign together may use 6% of the clock and all capture panels 5%. `preview_discovery` shows what is left (`available_seconds`). Plan a second sweep or panel only when it fits; a stage that runs out of its share ends the campaign.
- **Another radius.** Run `screen` with a `radius_grid` of at least two radii that contains the new radius and with `radius` set to it, then `recipe` with that radius, then `capture`.
- **Your own programs.** In the data stage you may write a program that generates designs; Marvin's instructions say how. Nevergrad is your choice.
- **The campaign is open-ended.** It does not close at the minimum of FlowTTD. Keep working towards the target for as long as the clock allows: more FlowTTD blocks, the settings SMAC3 advises, another radius, or back to the data stage with a better program of your own. `inspect_discovery` shows the actions you may take.
- **The end.** The campaign ends when the clock runs out, or when you end it: once the minimum of FlowTTD is done and further work would not improve the result, or when the mathematician tells you to stop, send a reply without tool calls whose text begins with `FINAL REPORT` and says why you stop. The host then closes the search and opens the report stage; your next reply is the final report.

## The open phase: work in rounds

After the first pass through the pipeline, improve the result in rounds. This is how current program-search systems work (an archive of scored programs, parents chosen by score with some exploration, small changes to the best, no repeats, several lines kept alive), applied to Marvin's tools.

1. **Keep an archive in the research note.** For every program and every recipe you ran: what it was, the best reward, the yield, and the seconds it cost. Decide from this table, not from memory.
2. **Choose the next move by gain per minute.** The moves are: more FlowTTD blocks with the current recipe; FlowTTD with the settings SMAC3 advises (probe with `trial` first); a new data round with a better program, followed by fit, sweep, capture and FlowTTD. Put most of the remaining clock on the move that has gained most per minute, and a smaller part on a move you have not tried.
3. **Evolve your program; do not rewrite it.** Take the best program of the archive as the parent, change one idea, and borrow from one or two other archived programs. Start it from the best designs in `read_buffer`, those found by FlowTTD included, so that each round begins where the last one ended.
4. **Do not repeat.** Before you pay for a program or a recipe, check that it differs in idea from those in the archive. A near-copy costs the clock and teaches nothing.
5. **Keep two or three lines alive.** Different constructions or symmetry classes are different lines. Drop a line after two rounds without gain, and watch the number of distinct classes: a search that collapses onto one design has stopped exploring.
6. **Stop** after two full rounds without gain in the best verified reward, or when the clock cannot pay for another round. Report every best value under the origin the host records for it (optimizer, your program, FlowTTD).

# Phase 4: the end

When the output says that the host accepted your final report, run `M ROOT summary` and tell the mathematician, in plain words:

1. the best value of each stage, exactly as the summary shows it, and how the best compares with the target;
2. what you chose at each stage and why (data source and programs, sampler, radius, FlowTTD settings), and what capture decided;
3. where the figures are (the two paths the summary prints), and what they show;
4. which model played Marvin (you), and for a problem of their own: that its verifier was written by you and confirmed by them;
5. what you would try next.

State nothing that the host did not show you. If the campaign ended in another way (out of time, an error), say so plainly and show the summary. A campaign that ran out of time, or whose pilot found the clock too short (state `budget_review`, reason `estimated_insufficient_budget`: the pilot's result names `suggested_wall_seconds` for the engine alone; add 20 minutes for your thinking), cannot be continued: offer the mathematician a new campaign on the same contract with a longer clock (`contract.md`, step 3, with a larger `--wall` and a new NAME).
