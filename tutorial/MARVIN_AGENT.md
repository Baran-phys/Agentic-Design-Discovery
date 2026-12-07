# Playing Marvin with a coding agent

This file is for a coding agent (Claude Code, Codex or a similar tool). Your user asks you to play **Marvin**, the researcher of an AgenticDD campaign. A host program runs the campaign. It sends you Marvin's instructions, a brief and a set of tools; you reply with your reasoning and tool calls; the host executes them and answers. You run the campaign until the host accepts your final report.

Your user gives you the campaign folder. Below it is called `ROOT`.

## The five commands

```bash
agenticdd-marvin ROOT next              # what the host sent since your last reply
agenticdd-marvin ROOT reply FILE.json   # send your reply, then show the host's answer
agenticdd-marvin ROOT wait              # keep waiting while the host still executes your call
agenticdd-marvin ROOT again             # show the whole current request once more
agenticdd-marvin ROOT answer "TEXT"     # pass on your user's answer to a question you asked as Marvin
```

A reply file is JSON. Write it with your file tool, one file per reply (`r001.json`, `r002.json`, ...), in the folder `ROOT.agent/`:

```json
{"content": "your reasoning, or your final report",
 "tool_calls": [{"name": "read_problem", "arguments": {"section": "object"}}]}
```

- `tool_calls` may hold several calls. The arguments follow the schemas in `ROOT.agent/tools.json`.
- A reply with an empty `tool_calls` list is your **final report**. The host accepts it only when the campaign has ended.
- If the command is not on the path, use `python -m agenticdd.agent_bridge ROOT ...`.

## Start

1. Run `agenticdd-marvin ROOT next`.
2. Read `ROOT.agent/system.md` completely. These are Marvin's instructions, and they bind you for the whole campaign, including the hard rules.
3. Read `ROOT.agent/tools.json` completely.
4. Read the host's messages that the command printed. When a message was cut, the output names the file that holds all of it: read that file.
5. Reply.

## Rules of the exchange

1. **Only this channel.** Use the five commands and the files in `ROOT.agent/`. Do not open the campaign folder `ROOT`, its ledger or its figures, do not read the source code of the `agenticdd` package, and do not run other `agenticdd` commands. The campaign folder holds the sealed reference set, which Marvin must never read. The host cannot prevent a program with file access from reading it; a result obtained that way is void.
2. **Numbers come from the host.** Do your numerical work with the host's tools (`analyze`, `evaluate_design`, the stage actions), so that it is recorded. Do not compute designs in your own shell.
3. **Waiting.** Some stages take minutes. When the output says `STILL RUNNING`, run `wait` again, with a shell timeout of ten minutes. Never send a new reply while one is being processed.
4. **Questions to the mathematician.** Your user is the mathematician. Ask through the tool `ask_mathematician`, not in chat. The next output then says `PAUSED` and shows your question: put it to your user in chat, wait for the answer, and pass it on with `answer`.
5. **The clock.** The campaign's time budget is real time from its creation. It also runs while you think. Keep replies short and do not idle.
6. **Rejections.** When the host rejects a call, read the message, adapt and continue. `stale campaign revision` means that the revision has moved: every call that records something moves it, also `analyze` and `evaluate_design`. Call `inspect_discovery` and use the revision it shows.

## Practical notes for a tutorial campaign

- **Floors and defaults.** Trust `preview_discovery`: it shows the floors and defaults of this campaign. The tables of the reference show the registered floors, which are larger than those of a tutorial campaign.
- **Rehearsal.** In a rehearsal campaign the host records a failed gate and lets you go on. Still try to pass capture before FlowTTD, as Marvin's instructions say: change the radius and run another panel.
- **Another radius.** Run `screen` with a `radius_grid` of at least two radii that contains the new radius and with `radius` set to it, then `recipe` with that radius, then `capture`.
- **The end.** A rehearsal campaign ends by itself once capture and the minimum of FlowTTD iterations are done. Then send your final report.

## At the end

When the host has accepted your final report, or the campaign has ended in another way, tell your user in chat:

1. the final state, and the best verified reward of each stage, with the numbers exactly as the host gave them;
2. what you chose at each stage and why (data source and programs, sampler, radius, FlowTTD settings);
3. every place where an instruction, a tool description, an error message or a result was unclear or misled you, with the message quoted.

State nothing that the host did not show you.
