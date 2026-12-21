# AgenticDD reference for Marvin

Protocol 6, December 2026. `MARVIN.md` says when to act; this file says what each tool and stage does.

- Floors and defaults come from `floors.json`. If this sheet and that file differ, the file wins.
- Blocks between `<!-- generated:NAME -->` and `<!-- /generated -->` are written by `scripts/build_reference.py` from the code and a fixture campaign. Do not edit them by hand. A test fails when they drift.
- The tool table is generated from the public registry.
- Part A is always in your context. The host shows you the Part B section for a stage when that stage opens. `read_reference(section)` returns any other section.

Notation: d = number of encoded coordinates or sites. The elite threshold is the lower score boundary of the top quarter of capped training-run designs.

---

# Part A (always loaded)

## A1. Tools

Every tool returns one JSON object. Parse it. On an error, read the message, fix the call, continue. These are all the tools you have.

<!-- generated:tool-signatures -->
| Tool | Arguments (optional arguments carry ?) | Purpose |
|---|---|---|
| `inspect_discovery` | none | Inspect stage, actions, resource limits and evidence |
| `read_yields` | none | Read measured stage and recipe outcomes without allocating work |
| `preview_discovery` | action string, expected_revision integer, settings? object | Validate a stage request and inspect the effective settings |
| `advance_discovery` | action string, expected_revision integer, settings? object | Execute one host-validated stage or block |
| `suggest_discovery_recipe` | expected_revision integer, action enum | Use SMAC3 on actual trial evidence |
| `read_certificate` | index integer | Read the independent check recorded at certification. |
| `evaluate_design` | object object/array, reason string | Verify one design or a list of up to sixteen. Format {"matrix": {"type": "int", "shape": [2, 2]}}. Example {"matrix":[[1,-1],[-1,-1]]} |
| `propose_design` | object object, reason string, source enum | Verify and propose a training design. Format {"matrix": {"type": "int", "shape": [2, 2]}}. Example {"matrix":[[1,-1],[-1,-1]]} |
| `read_buffer` | detail_cursor? object, limit? integer, offset? integer, origin? enum, sort? enum | Read public representatives and their origin by page. |
| `read_history` | stage string, limit? integer, offset? integer | Read stage actions, iterations, or report bins. |
| `read_reference` | section string, offset? integer | Read a Part B section; continue at next_offset if present. |
| `read_problem` | section enum, offset? integer | Read the mathematical adapter and verifier interface. |
| `analyze` | code string, reason string | Run a bounded Python calculation on the public buffer using numpy and scipy. |
| `ask_flow` | parent object/integer, radius number, limit? integer, offset? integer | Draw from the current flow without verification. Parent is a design or public buffer index. |
| `ask_mathematician` | question string, evidence string, default_if_no_answer string | Pause for a mathematician's answer. |
| `request_waiver` | floor string, proposed_value number, reason string | Pause to request a signed reduction of one floor. |
<!-- /generated -->

## A2. The three verbs

- **preview** proposes. It is a free read and records nothing.
- **advance** commits. It reserves time, runs the work and writes the ledger.
- **inspect** reads back what was recorded.

Design evaluations, proposals and `analyze` charge the other bucket and record their own ledger events. Questions, operator answers and waiver decisions also advance the revision. The read tools and `ask_flow` preserve it. `read_certificate` reads the recorded independent agreement. The operator’s `verify` command replays it.

```text
inspect_discovery                                  -> stage, revision R, legal actions
read_yields                                        -> what each recipe has produced so far
preview_discovery(action=A, expected_revision=R, settings={...})
                                                   -> effective settings, floors, price
advance_discovery(action=A, expected_revision=R, settings={...same...})
                                                   -> result; revision becomes R+1
```

`expected_revision` must equal the current revision. Settings names differ by action. Preview with empty settings to see every key, its default and its floor.

## A3. Probes and persistent changes

A **probe** measures and leaves the recipe as it was. A **persistent change** alters what later stages use, and invalidates what was measured with the old value.

Probes: `screen` at any radius or step count, `group_probe`, `trial`, `move_trial`, `evaluate_design`, `ask_flow`, `learnability`.

| Persistent change | Action | Invalidates | Keeps |
|---|---|---|---|
| New fit data | `acquire` | fitted model, sweep, capture | verified observations |
| Encoding | `codec` | fit, radius sweep, capture | data |
| Pre-capture weights | `fit`, `refit` | previous screen before admission | data, encoding |
| Launch recipe (radius, steps, sampler, constraints, local move) | `recipe` | capture | data, encoding, fit |
| NFT updates and scheduled buffer refits | `live` | — | capture pass, measured sweep and frozen recipe |

A probe at radius 0.10 does not set the radius. Only `recipe` does. The launch recipe is frozen when capture passes; changing it afterwards reopens capture.

## A4. Cheat sheet

- Current state → `inspect_discovery`.
- What has worked → `read_yields`.
- Defaults, floors and price → `preview_discovery` with empty settings.
- Run a stage → `advance_discovery`.
- Settings advice → `suggest_discovery_recipe`.
- See the best designs → `read_buffer(sort="reward")`.
- Inspect the object, verifier, constraints and encodings → `read_problem`.
- Test up to 16 designs → `evaluate_design`.
- Calculate on public designs and their features → `analyze(code, reason)`.
- Add your own design to the data → `propose_design` (prior and data stages).
- See what the flow would change → `ask_flow`.
- Per-iteration history → `read_history`.
- Another encoding → `codec`, then `learnability`.
- More or better data → `acquire`.
- A radius → `screen` sweep, then `recipe`.
- Check a witness → `read_certificate`.
- Histogram and pull numbers → `read_history(stage="report")`.
- Stuck, or a floor cannot be met → `ask_mathematician`, `request_waiver`.

---

# Part B (by section)

## B1. Actions by stage

| Stage | Actions | Purpose |
|---|---|---|
| Prior data | `prior`, `propose_design` | Verify supplied or constructed objects and add them |
| Small spaces | `enumerate` | Exact census when the whole space is small |
| Pilot | `pilot` | Measure costs and the chance level |
| Data | `acquire`, `propose_design` | Nevergrad runs that build the training set |
| Learnability | `learnability`, `codec` | Probe whether reward is predictable from the encoding |
| Fit | `fit`, `refit` | Train or continue training the flow |
| Sampling | `screen`, `recipe` | Radius sweep, step check, set the launch recipe |
| Capture | `capture` | Formal check against the held-out elite reference |
| FlowTTD | `group_probe`, `trial`, `live`, `move_trial` | Informative-group probe, SMAC3 trials, live post-training |

B16 gives the ledger of one CPU cube21 rehearsal. B2–B7 also use a small determinant example to explain individual actions at the production floors. `stage-examples` supplies component inputs for legal previews and the score probe. `known-witness` submits a known determinant. `census` enumerates a two-by-two example. `calibration` measures the pilot on a five-by-five example. The costs, sampled rewards and training curves in the retained cube21 ledger belong to that particular run. The reference builder replays the portable tool examples and regenerates the cube21 tables from its archived measurements. B14 lists rejected calls.

<!-- generated:example-opening -->
**Read the initial state.** Recorded call in `census`.

```json
{"arguments":{},"tool":"inspect_discovery"}
```

Response

```json
{"actions":["prior"],"best_by_stage":{},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":4,"draws":0,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":0,"allocated_cpu":0.08543896675109863,"allocated_gpu":0.0,"cpu":0,"cpu_complete":true,"gpu":0},"mode":"qualification","pause":null,"pending":null,"phase":"prior","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{},"revision":0,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |

**Read the glossary.** Recorded call in `census`.

```json
{"arguments":{"section":"B18"},"tool":"read_reference"}
```

Response

```json
{"next_offset":null,"offset":0,"section":"B18","text":"## B18. Glossary\n\n- Zero-field control: the sampler with the learned field switched off; it returns the corrupted start.\n- Random edit: a random change of the same number of sites as the learned proposal, from the same parent.\n- Best-of-k: the expected best reward among k independent draws.\n- Pull: the difference in a histogram bin divided by its combined uncertainty.\n- Probe: a measurement that leaves the recipe unchanged.\n- Launch recipe: the radius, integration steps, sampler, constraints and `local_move` used for capture and live sampling. The registered live sampler uses `local_move=\"none\"`.\n- Waiver: a signed statement from the mathematician that lowers a named floor to a stated value."}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | null | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `section` | string | Reference section |
| `text` | string | Requested reference text |

**Price the optional prior import.** Recorded call in `census`.

```json
{"arguments":{"action":"prior","expected_revision":0,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"prior","budget":{"available_seconds":72.0,"bucket":"other","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"capture_share":0.08,"data_share_default":0.18,"data_share_max":0.3,"data_share_min":0.1,"fit_share":0.15,"flowttd_share_min":0.5,"other_share":0.02,"pilot_share_max":0.01,"reserve_min_seconds":300,"reserve_share":0.02,"sampling_share_max":0.04},"revision":0,"settings":{},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |

**Close the prior stage.** Recorded call in `census`.

```json
{"arguments":{"action":"prior","expected_revision":7,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":["enumerate"],"best_by_stage":{"propose_design":{"score":0}},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":4,"draws":1,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":1.0651111459992535,"allocated_cpu":2.2587544918060303,"allocated_gpu":0.0,"cpu":0.9372209369999999,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"enumerate","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{"prior":{"complete":true}},"revision":8,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |

**Verify every labelled two-by-two matrix.** Recorded call in `census`.

```json
{"arguments":{"action":"enumerate","expected_revision":8,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":[],"best_by_stage":{"enumerate":{"score":2},"propose_design":{"score":0}},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":4,"draws":17,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":2.5524020419998124,"allocated_cpu":2.607940196990967,"allocated_gpu":0.0,"cpu":2.257801486,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"enumerated","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":8,"public_certificates":[{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"},{"flowttd_result":false,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate"}],"report_figures":{"bins":{"boosting":4,"capture":1},"directory":"figures/revision-9","revision":9},"results":{"enumerate":{"complete":true,"evaluations":16,"reason":"exhaustive"},"prior":{"complete":true}},"revision":9,"stop_reason":"exact_enumeration"}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | object | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | string | Reason the campaign ended |

**Read a certificate receipt.** Recorded call in `census`.

```json
{"arguments":{"index":0},"tool":"read_certificate"}
```

Response

```json
{"flowttd_result":false,"independently_checked":true,"index":0,"origin":"optimizer","raw_valid":true,"recipe":"exact","repair_changed":false,"repair_reason":"unchanged","revision":8,"score":2,"stage":"enumerate","verified":true}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `flowttd_result` | boolean | A learned live draw produced the certificate |
| `independently_checked` | boolean | Recorded independent checker agreement |
| `index` | integer | Index of the certificate |
| `origin` | string | Producer of the design |
| `raw_valid` | boolean | Validity before repair |
| `recipe` | string | Generating recipe |
| `repair_changed` | boolean | Repair changed the submitted design |
| `repair_reason` | string | Recorded repair description |
| `revision` | integer | Committed campaign revision |
| `score` | integer | Verified primary reward |
| `stage` | string | Stage of the observation |
| `verified` | boolean | The stored certificate matches its independent check |

**Read measured yields.** Recorded call in `census`.

```json
{"arguments":{},"tool":"read_yields"}
```

Response

```json
{"streams":[{"best_of_k":null,"best_of_k_cs":null,"complete_blocks":0,"cpu_seconds":0.10861575099999998,"draws":1,"gpu_seconds":0.0,"k":8,"partial_block_draws":1,"recipe":"direct","seconds":0.10937578799985204,"stage":"propose_design","top_entries":1,"top_entries_per_second":9.142791272976728,"top_fraction":1.0,"yield_cs":[0.0,1.0]},{"best_of_k":2,"best_of_k_cs":[-1,100000],"complete_blocks":2,"cpu_seconds":0.187788605,"draws":16,"gpu_seconds":0.0,"k":8,"partial_block_draws":0,"recipe":"exact","seconds":0.3477558080003291,"stage":"enumerate","top_entries":15,"top_entries_per_second":43.13371525339356,"top_fraction":0.9375,"yield_cs":[0.31962400488517706,1.0]},{"best_of_k":null,"best_of_k_cs":null,"complete_blocks":0,"cpu_seconds":0.6199505299999999,"draws":0,"gpu_seconds":0.0,"k":8,"partial_block_draws":0,"recipe":"direct","seconds":0.7414390789999743,"stage":"analyze","top_entries":0,"top_entries_per_second":0.0,"top_fraction":null,"yield_cs":null},{"best_of_k":null,"best_of_k_cs":null,"complete_blocks":0,"cpu_seconds":0.11473834399999999,"draws":0,"gpu_seconds":0.0,"k":8,"partial_block_draws":0,"recipe":"direct","seconds":0.11823776799974439,"stage":"evaluate_design","top_entries":0,"top_entries_per_second":0.0,"top_fraction":null,"yield_cs":null},{"best_of_k":null,"best_of_k_cs":null,"complete_blocks":0,"cpu_seconds":0.093916312,"draws":0,"gpu_seconds":0.0,"k":8,"partial_block_draws":0,"recipe":"44136fa355b3678a","seconds":0.09605851099968277,"stage":"prior","top_entries":0,"top_entries_per_second":0.0,"top_fraction":null,"yield_cs":null},{"best_of_k":null,"best_of_k_cs":null,"complete_blocks":0,"cpu_seconds":1.1327919440000003,"draws":0,"gpu_seconds":0.0,"k":8,"partial_block_draws":0,"recipe":"figures","seconds":1.1395350880002297,"stage":"report","top_entries":0,"top_entries_per_second":0.0,"top_fraction":null,"yield_cs":null}]}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `streams` | array | Measured outcomes by stage and recipe |

**Close the empty prior for the eight-by-eight example.** Measured action on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"prior","expected_revision":0,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":["pilot","codec"],"best_by_stage":{},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":64,"draws":0,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":0.09804920200076594,"allocated_cpu":0.14630842208862305,"allocated_gpu":0.0,"cpu":0.095795454,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"pilot","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{"prior":{"complete":true}},"revision":1,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |
<!-- /generated -->

## B2. pilot

<!-- generated:floors-pilot -->
| Component | Registered setting | Value |
|---|---|---|
| `pilot` | `evaluations_min` | 200 |
| `pilot` | `chance_valid_min` | 1000 |
| `pilot` | `enumerate_multiple` | 10 |
<!-- /generated -->

For the eight-by-eight example, `preview_discovery(action="pilot", settings={}, expected_revision=R)` quotes at least 200 evaluations and 1,000 valid chance objects. One draw can count toward both requirements. The pilot measures verification, fitting, sampling and NFT update time on the allocated hardware. Its feasibility quote includes scheduled buffer refits and the FlowTTD updates. Compare the resulting forecast with the signed budget before acquiring data.

In the separate five-by-five calibration below, the worker recorded 1,000 observations and returned `estimated_insufficient_budget`. Stop there if your pilot gives that reason. A new allocation needs a new assessment. If random draws already meet the target, show the chance distribution to the mathematician.

<!-- generated:example-pilot -->
**Start the larger space.** Recorded call in `calibration`.

```json
{"arguments":{"action":"prior","expected_revision":0,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":["pilot","codec"],"best_by_stage":{},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":25,"draws":0,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":0.10430884499965032,"allocated_cpu":0.18590021133422852,"allocated_gpu":0.0,"cpu":0.096193442,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"pilot","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{"prior":{"complete":true}},"revision":1,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |

**Read the registered pilot settings and price.** Recorded call in `calibration`.

```json
{"arguments":{"action":"pilot","expected_revision":2,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"pilot","budget":{"available_seconds":36.0,"bucket":"pilot","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"chance_valid_min":1000,"enumerate_multiple":10,"evaluations_min":200},"revision":2,"settings":{"chance_objects":1000,"evaluations":200},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |

**Run the registered cost calibration.** Recorded call in `calibration`.

```json
{"arguments":{"action":"pilot","expected_revision":2,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":[],"best_by_stage":{"pilot":{"score":48}},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"adjacent-differences-v1","codecs":["native","adjacent-differences-v1"],"dimension":25,"draws":1000,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":11.40162146900002,"allocated_cpu":10.636535882949829,"allocated_gpu":0.0,"cpu":8.54608733,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"budget_review","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":{"bins":{"boosting":12,"capture":1},"directory":"figures/revision-3","revision":3},"results":{"codec":{"complete":true},"pilot":{"complete":false,"evaluations":1000,"reason":"estimated_insufficient_budget"},"prior":{"complete":true}},"revision":3,"stop_reason":"estimated_insufficient_budget"}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | object | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | string | Reason the campaign ended |

**Quote the chance sample for the eight-by-eight example.** Legal preview on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"pilot","expected_revision":1,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"pilot","budget":{"available_seconds":36.0,"bucket":"pilot","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"chance_valid_min":1000,"enumerate_multiple":10,"evaluations_min":200},"revision":1,"settings":{"chance_objects":1000,"evaluations":200},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |
<!-- /generated -->

## B3. acquire (data)

Nevergrad supplies independent optimization runs to build the flow’s training and validation data. Each verified object has a class key and a reward. For labelled sign matrices the key distinguishes the full matrix.

<!-- generated:floors-acquire -->
| Component | Registered setting | Value |
|---|---|---|
| `data_nevergrad` | `run_evaluations_min` | 200 |
| `data_nevergrad` | `run_evaluations_per_site` | 20 |
| `data_nevergrad` | `elite_fraction` | 0.25 |
| `data_nevergrad` | `elite_fraction_fixed` | true |
| `data_nevergrad` | `training_min` | 10000 |
| `data_nevergrad` | `training_per_site` | 200 |
| `data_nevergrad` | `elite_reference_min` | 2000 |
| `data_nevergrad` | `train_per_run_max` | 10 |
| `data_nevergrad` | `reference_per_run_max` | 2 |
| `data_nevergrad` | `elite_reference_runs_min` | 1000 |
| `data_nevergrad` | `holdout_min` | 500 |
| `data_nevergrad` | `holdout_fraction` | 0.1 |
| `data_nevergrad` | `chance_quantile` | 0.9 |
| `data_nevergrad` | `run_fraction_max` | 0.1 |
<!-- /generated -->

The data share bounds the time available. Acquisition stops as soon as the requested size and the quality, diversity and split floors are met. Marvin can request more training data by setting `training_size` in the preview and advance. Each worker runs an independently seeded Nevergrad optimizer. `cpu_count` bounds the parallelism.

Rank distinct proposals within each training or validation run and retain at most its best 10. A reference run supplies at most its best two. Compute the upper-quarter threshold on the retained training-run designs. For example, with scores 0, 0, 128, 256, 256, 384, 512 and 768, the top quarter starts at 512. The same threshold admits a validation or reference score of 512 and excludes 384. A split can require additional independent runs even after its candidate count appears sufficient.

The 64-site determinant example requests 12,800 training designs, 1,280 validation designs and 2,000 reference designs. The reference needs at least 1,000 different optimizer runs. After acquisition, read `split_run_counts` and the object counts for training, validation, the sealed elite reference and the held-out learnability probe. Compare the elite median against the measured chance distribution.

<!-- generated:example-acquire -->
**Quote the training and held-out sets in a supplied data phase.** Legal preview on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"acquire","expected_revision":1,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"acquire","budget":{"available_seconds":648.0,"bucket":"data","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"chance_quantile":0.9,"elite_fraction":0.25,"elite_fraction_fixed":true,"elite_reference_min":2000,"elite_reference_runs_min":1000,"holdout_fraction":0.1,"holdout_min":500,"reference_per_run_max":2,"run_evaluations_min":200,"run_evaluations_per_site":20,"run_fraction_max":0.1,"train_per_run_max":10,"training_min":10000,"training_per_site":200},"revision":1,"settings":{"elite_reference_size":2000,"evaluations_per_root":1280,"holdout_size":1280,"optimizer":"OnePlusOne","share":0.18,"training_size":12800},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |
<!-- /generated -->

## B4. learnability and codec

The score probe fits a small regressor to the matrix encoding and asks whether it ranks scores correctly on other runs. Optimizer runs and class keys are disjoint between the two sets. The host repeats the fit with shuffled training rewards and bootstraps the held-out runs for the ranking interval. The action consumes time in the `other` budget and makes no new verifier calls.

The component example starts with an eight-by-eight matrix that has −1 on its diagonal and +1 elsewhere. Its absolute determinant is 768. Copying its first row into its second makes the score zero. Column sign changes preserve each score while giving different labelled matrices. Each of 32 constructed groups contains one example of each score. The probe trains on 16 groups and evaluates eight fresh groups from the remaining 16. The row pattern predicts which of the two scores appears. A high correlation here establishes that the probe detects this pattern. A campaign needs its own independent optimizer runs and shuffled comparison.

Call `advance_discovery(action="learnability", settings={}, expected_revision=R)` on acquired data. Check `correlation`, `interval`, `shuffled_correlation` and `warning`. If the interval includes zero, try another registered `codec` or record a reason for proceeding with that uncertainty.

<!-- generated:example-learnability -->
**Change encoding before the pilot.** Recorded call in `calibration`.

```json
{"arguments":{"action":"codec","expected_revision":1,"settings":{"name":"adjacent-differences-v1"}},"tool":"advance_discovery"}
```

Response

```json
{"actions":["pilot","codec"],"best_by_stage":{},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"adjacent-differences-v1","codecs":["native","adjacent-differences-v1"],"dimension":25,"draws":0,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":0.21971413499977643,"allocated_cpu":0.3117339611053467,"allocated_gpu":0.0,"cpu":0.209467884,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"pilot","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{"codec":{"complete":true},"prior":{"complete":true}},"revision":2,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |

**Measure score ranking on two constructed matrix families.** Measured action on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"learnability","expected_revision":1,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":["fit","codec"],"best_by_stage":{},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":64,"draws":0,"driver":"marvin","frozen_recipe":null,"launch_recipe":null,"live_iterations":0,"measured_seconds":{"actions_wall":1.9669431400016038,"allocated_cpu":3.0621337890625,"allocated_gpu":0.0,"cpu":1.9383915739999997,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"fit","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{"acquire":{"complete":true},"learnability":{"complete":true,"correlation":1.0,"heldout_rows":16,"interval":[1.0,1.0],"shuffled_correlation":0.06901970379677909,"train_rows":32,"warning":null},"prior":{"complete":true}},"revision":2,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | null | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |
<!-- /generated -->

## B5. fit and refit

For native categorical tasks declaring `categorical_source="independent-uniform"`, set `{"endpoint_skip":"source-posterior-v1"}` at fit to add the log likelihood ratio to the shown symbol's logit. The setting is off by default and fixed across refits.

<!-- generated:floors-fit -->
| Component | Registered setting | Value |
|---|---|---|
| `flow_model` | `backend` | "transformer" |
| `flow_model` | `positional_encoding.ordered` | true |
| `flow_model` | `positional_encoding.set` | false |
| `flow_model` | `width_min` | 256 |
| `flow_model` | `depth_min` | 2 |
| `flow_model` | `heads_min` | 8 |
| `flow_model` | `width_default` | 256 |
| `flow_model` | `depth_default` | 2 |
| `flow_model` | `heads_default` | 8 |
| `fit` | `lr_default` | 0.0001 |
| `fit` | `batch_default` | 128 |
| `fit` | `batch_min` | 64 |
| `fit` | `batch_fraction_max` | 0.1 |
| `fit` | `fit_passes` | 10000 |
| `fit` | `refit_passes` | 1000 |
| `fit` | `validation_block_min` | 64 |
| `fit` | `checkpoint_selection` | ["heldout_loss","small_probe"] |
| `smac3` | `trial_iterations` | 50 |
| `smac3` | `trusted_trials` | 8 |
| `smac3` | `apply_by` | "advice_id" |
<!-- /generated -->

The fit quote is a cost decision. In the example the host receives 12,800 distinct labelled matrices, obtained by changing row and column signs on the score-768 matrix. They provide a real corpus size for pricing. At batch size 128, a pass takes 100 updates and 10,000 passes take 1,000,000 updates. The preview also shows the transformer width, depth, heads and learning rate. Compare the update count times the pilot’s time per update with the fit allocation.

For a funded run, call `advance_discovery(action="fit", settings={}, expected_revision=R)`. Check `results.fit.complete`, `training_rows` and `updates` before screening. After each validation block, the host measures held-out loss on matrices from independent validation runs. It retains checkpoints with minimum held-out loss and compares those candidates using a small paired probe during the screen. Before capture, use SMAC3 to choose settings when further training is needed. After admission the host refits on the buffer at the registered interval inside `live`. A scheduled refit retains the original sweep, capture receipt and frozen launch recipe.

<!-- generated:example-fit -->
**Quote a fit on the constructed corpus.** Legal preview on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"fit","expected_revision":2,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"fit","budget":{"available_seconds":540.0,"bucket":"fit","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"batch_default":128,"batch_fraction_max":0.1,"batch_min":64,"checkpoint_selection":["heldout_loss","small_probe"],"fit_passes":10000,"lr_default":0.0001,"refit_passes":1000,"validation_block_min":64},"revision":2,"settings":{"backend":"transformer","batch_size":128,"block_updates":64,"depth":2,"heads":8,"lr":0.0001,"model":"sequence_attention","updates":1000000,"width":256},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |
<!-- /generated -->

## B6. screen and recipe (sampling)

Do the radius sweep first, before any other check.

**Discrete tasks.** The optional setting `corruption` accepts `"bernoulli"` (default) or `"exact-count"`. With `"exact-count"`, the backend selects exactly \(k=\max(1,\lfloor rn+0.5\rfloor)\) of the \(n\) sites uniformly without replacement, where \(r\) is the radius. A selected site may retain its original symbol. The sampler and FlowTTD use effective radius \(k/n\). Consider this option when small radii produce too many copies. Changing the law requires a fresh screen and capture.

<!-- generated:floors-screen -->
| Component | Registered setting | Value |
|---|---|---|
| `sampling` | `steps_min` | 64 |
| `sampling` | `steps_default_max` | 100 |
| `sampling` | `step_check.rule` | "point_estimate" |
| `sampling` | `step_check.histogram_distance_max` | 0.02 |
| `sampling` | `step_check.draws_min` | 2048 |
| `sampling` | `radius_sweep_required` | true |
| `sampling` | `radius_grid` | [0.05,0.1,0.15,0.2,0.3,0.45,0.65] |
| `sampling` | `radius_sweep_parents` | 200 |
| `sampling` | `radius_sweep_children` | 8 |
| `sampling` | `radius_sweep_arms` | ["learned","zero_field","random_edit"] |
| `sampling` | `radius_criterion` | "novel_best_child_at_least_parent" |
| `sampling` | `probe_draws` | 32 |
| `sampling` | `local_move_default` | "none" |
<!-- /generated -->

Hold the parent fixed, draw eight children and look at the best verified score among them. Count one success if a new child attains that best score and it is at least the parent's score. Repeat for 200 parents at each radius. The zero-field arm uses the same corrupted starts and seeds. The random-edit arm changes as many sites as the learned draw, on the same parent. `read_history(stage="radius_sweep", offset=0, limit=20)` returns the individual cells. Follow `next_offset` for more.

For a **conditional example**, suppose the learned arm has 74, 98, 112, 102, 80, 52 and 30 successes across the seven radii in increasing order for the selected checkpoint. Radius 0.15 wins with 112/200. If the controls there have 74/200 and 68/200, the differences on those parents are 19 and 22 percentage points. Marvin receives `plausible` and the three arm fractions even when the learned sampler trails either control. The comparison informs the next experiment. A completed fit, a measured and committed recipe, a passing step check and sufficient field activity admit the capture panel. The resolution test compares 64 and 128 integration steps on at least 2,048 paired draws. With more than 64 distinct reward values the host uses shared bins, including for integer tick rewards. It compares exact reward levels only when integer support is small. A histogram distance of 0.0156 would be below the 0.02 limit. For the discrete (categorical) sampler the number of steps is fixed: at least 64 at these floors. Its jumps are random, so draws at k and at 2k steps are independent and their distance is sampling noise at any step count. The host therefore reports that distance beside its noise level (`rule: fixed_steps_reported_only`, `noise_median`, `noise_95th`, `decides: false`), and it does not decide; a screen with fewer steps than the fixed number is rejected.

`screen` records the probe. `advance_discovery(action="recipe", settings={}, expected_revision=R)` commits its measured radius, steps, sampler, constraints and `local_move`. The empty settings inherit the measured geometry. Confirm `launch_recipe` on the reply. The receipt below exercises the commit with 0.15 supplied as fixture input. It measures the commit only. A changed geometry must be screened before capture.

<!-- generated:example-screen -->
**Quote the radius sweep in a supplied screen phase.** Legal preview on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"screen","expected_revision":2,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"screen","budget":{"available_seconds":144.0,"bucket":"sampling","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"local_move_default":"none","probe_draws":32,"radius_criterion":"novel_best_child_at_least_parent","radius_grid":[0.05,0.1,0.15,0.2,0.3,0.45,0.65],"radius_sweep_arms":["learned","zero_field","random_edit"],"radius_sweep_children":8,"radius_sweep_parents":200,"radius_sweep_required":true,"step_check":{"draws_min":2048,"histogram_distance_max":0.02,"rule":"point_estimate"},"steps_default_max":100,"steps_min":64},"revision":2,"settings":{"children":8,"constraints":{},"draws":32,"local_move":"none","parents":200,"radius":null,"radius_grid":[0.05,0.1,0.15,0.2,0.3,0.45,0.65],"resolution_draws":2048,"sampler":"categorical","steps":64},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |

**Commit the supplied screen geometry.** Measured action on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"recipe","expected_revision":2,"settings":{}},"tool":"advance_discovery"}
```

Response

```json
{"actions":["capture","refit","codec","recipe"],"best_by_stage":{},"budget":{"cpu_count":1,"gpu_count":0,"wall_seconds":3600},"capture_attempts":0,"codec":"native","codecs":["native","adjacent-differences-v1"],"dimension":64,"draws":0,"driver":"marvin","frozen_recipe":null,"launch_recipe":{"constraints":{},"local_move":"none","radius":0.15,"sampler":"categorical","steps":64},"live_iterations":0,"measured_seconds":{"actions_wall":3.183685248000984,"allocated_cpu":4.955162048339844,"allocated_gpu":0.0,"cpu":3.1289203089999997,"cpu_complete":true,"gpu":0.0},"mode":"qualification","pause":null,"pending":null,"phase":"capture","prompt_receipt":{"always_loaded_tokens":4000,"sha256":{"FLOWTTD_REFERENCE.md":"88d505ffa1ff84ed9dbb93cf503c644971422f3276e1215da1db880afa7fb4c8","MARVIN.md":"aaba66f21e212bf8570e3bd0aa8eba5e7e13e0c34b609f6bf3eccf31af408599","floors.json":"23461282f1020c7dc15159d4b8c1c79ec72bb95c9628bb5d329968990ed7aa96"},"tokenizer":"cl100k_base"},"protocol":6,"public_certificate_count":0,"public_certificates":[],"report_figures":null,"results":{"acquire":{},"fit":{"complete":true},"learnability":{"complete":true,"correlation":1.0,"heldout_rows":16,"interval":[1.0,1.0],"shuffled_correlation":0.06901970379677909,"train_rows":32,"warning":null},"prior":{"complete":true},"recipe":{"complete":true},"screen":{"activity_fraction":0.75,"plausible":true,"probe_radius":0.15,"resolution_pass":true,"sampler":{"constraints":{},"local_move":"none","sampler":"categorical","steps":64}}},"revision":3,"stop_reason":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `actions` | array | Legal numerical actions at this revision |
| `best_by_stage` | object | Best verified public score at each reached stage |
| `budget` | object | Signed allocation or stage quote |
| `capture_attempts` | integer | Purchased capture panels |
| `codec` | string | Active representation |
| `codecs` | array | Available representations |
| `dimension` | integer | Number of encoded coordinates or sites |
| `draws` | integer | Public verification occurrences |
| `driver` | string | Campaign driver |
| `frozen_recipe` | null | Capture-admitted launch settings |
| `launch_recipe` | object | Committed sampler settings |
| `live_iterations` | integer | Completed live iterations |
| `measured_seconds` | object | Physical costs measured so far |
| `mode` | string | Qualification or discovery |
| `pause` | null | Pending operator question or waiver |
| `pending` | null | Reserved operation awaiting settlement |
| `phase` | string | Current numerical stage |
| `prompt_receipt` | object | Hashes of the fixture’s pinned text and token count |
| `protocol` | integer | Discovery protocol version |
| `public_certificate_count` | integer | Total public certificate receipts |
| `public_certificates` | array | Bounded public certificate summaries |
| `report_figures` | null | Artifact directory and bin counts |
| `results` | object | Recorded numerical stage summaries |
| `revision` | integer | Committed campaign revision |
| `stop_reason` | null | Reason the campaign ended |
<!-- /generated -->

## B7. capture

Does a fresh launch at the committed geometry reproduce the held-out elite reward distribution, or improve its upper tail? The host freezes the checkpoint and recipe only after a passing panel. The panel combines a histogram shape test, maximum mean discrepancy (MMD) on rewards, and validity, copy and diversity checks.

<!-- generated:floors-capture -->
| Component | Registered setting | Value |
|---|---|---|
| `capture` | `activity_fraction` | 0.5 |
| `capture` | `plausibility_role` | "report_only" |
| `capture` | `panel_draws` | 512 |
| `capture` | `statistics` | ["binned_rewards","mmd_rewards","upper_tail_deficit"] |
| `capture` | `mmd_features` | "rewards" |
| `capture` | `reference` | "heldout_elite_same_threshold" |
| `capture` | `parent_sampling` | "uniform_without_replacement" |
| `capture` | `or_better.rule` | "resampled_upper_tail_deficit" |
| `capture` | `or_better.description` | "The upper-tail deficit is within the reference resampling range and the excess exceeds the deficit." |
| `capture` | `validity_min` | 0.9 |
| `capture` | `copy_fraction_max` | 0.2 |
| `capture` | `distinct_class_fraction_min` | 0.2 |
| `capture` | `escalation_after_failed_panels` | 2 |
| `capture` | `alpha` | 0.05 |
| `capture` | `resamples` | 400 |
| `capture` | `bins_max` | 12 |
| `capture` | `bin_expected_count_min` | 5 |
| `capture` | `reference_runs_min` | 20 |
| `capture` | `packing_rms.tolerance` | "1/1000" |
| `capture` | `packing_rms.metric` | "minimum_rms_per_sphere" |
| `capture` | `packing_rms.symmetry` | "sphere_permutations_and_signed_axis_permutations_about_cube_center" |
| `capture` | `packing_rms.boundary` | "inclusive" |
| `capture` | `packing_rms.copy_against` | "all_training_designs" |
| `capture` | `packing_rms.distinct` | "greedy_representatives_in_ascending_verified_key_order" |
| `capture` | `packing_rms.denominator` | "all_panel_draws" |
<!-- /generated -->

For a formal capture panel, AgenticDD draws 512 distinct parents uniformly without replacement from the designs used in the fit. Each parent produces one child under the committed recipe. The capture receipt gives `parent_selection_seed`, `parent_mean_reward` and `training_mean_reward`. To replay the selection, pass the recorded seed to Python’s `random.Random` and call `sample` on the fitted designs’ sorted class keys. FlowTTD uses its reward-prioritized launch selector during live search. Reference optimizer runs and panel parents are the sampling units. Up to 12 quantile-based bins share at least five expected panel entries per bin. A separate Gaussian-kernel maximum mean discrepancy compares rewards on a fixed grid.

The host splits reference runs in half 400 times. In each resample one half supplies the reference, and the other supplies a pseudo-panel with the observed parent and child counts. The same resamples calibrate the histogram statistic, MMD and maximum upper-tail deficit. At a nominal level of 0.05, `pass` requires both the histogram and MMD p-values to be at least 0.025. Otherwise `pass_shift_reported` requires an upper-tail deficit p-value of at least 0.05 and an observed upper-tail excess larger than the deficit. Both routes require validity of at least 90%, a copy fraction of at most 20% and a distinct-class fraction of at least 20%. Inspect the receipt's pre-guard decision and observed class fractions. For sphere packings, the host matches sphere centers by minimum total squared Euclidean displacement over permutations and cube isometries. A sample is a training copy when the resulting root-mean-square displacement to any training design is at most 0.001 of the cube side. For distinctness, the host visits children in verified-key order and keeps each as a representative if it falls outside this tolerance of every earlier representative. This order matters because proximity within a tolerance is not transitive. An `inconclusive` decision names the missing information, such as fewer than 20 reference runs. It adds no failed-panel strike. Per-bin pulls help locate discrepancies.

**Prototype calibration.** Each row of the supplied calibration study contains 150 independent simulated panels. The two-level score distribution has between-run standard deviation 1 and within-run noise 0.3. Rows without a size override use 1,000 reference runs with two designs each and 512 panel parents with one child each. The 100-panel release test is a separate execution at these registered sizes.

<!-- generated:capture-calculation -->
| Scenario | pass | pass, shift reported | fail |
|---|---|---|---|
| Perfect model | 150 | 0 | 0 |
| Perfect, 21 reward levels | 150 | 0 | 0 |
| Perfect, reference of 200 runs × 10 | 150 | 0 | 0 |
| Perfect, panel of 64 parents × 8 children | 148 | 1 | 1 |
| Shift down 0.2 | 81 | 0 | 69 |
| Shift down 0.3 | 12 | 0 | 138 |
| Shift down 0.5 | 0 | 0 | 150 |
| Shift up 0.3 | 11 | 139 | 0 |
| Shift up 1 | 0 | 150 | 0 |
| Half the spread (collapse) | 0 | 0 | 150 |
| 1.5 times the spread | 0 | 15 | 135 |
<!-- /generated -->

A second calibration exercised the formal parent selector itself. In each of 100 simulations, 1,260 runs supplied 10 training designs each. An independent reference held 2,000 designs from 1,000 runs. Every sampled child had a new design key. With reward equal to its parent, all 100 panels passed. Subtracting half a between-run standard deviation from every child reward made all 100 panels fail. The two conditions used the same 512 parents within each simulation.

The separate call below quotes a real panel after a supplied screen and a real recipe commit in the component fixture. A quote charges no sampling time and contains no panel outcome.

<!-- generated:example-capture -->
**Quote a panel at the committed geometry.** Legal preview on fixture inputs in `stage-examples`.

```json
{"arguments":{"action":"capture","expected_revision":3,"settings":{}},"tool":"preview_discovery"}
```

Response

```json
{"action":"capture","budget":{"available_seconds":288.0,"bucket":"capture","pilot_kernel_estimate":null,"unit":"seconds"},"floors":{"activity_fraction":0.5,"alpha":0.05,"bin_expected_count_min":5,"bins_max":12,"copy_fraction_max":0.2,"distinct_class_fraction_min":0.2,"escalation_after_failed_panels":2,"mmd_features":"rewards","or_better":{"description":"The upper-tail deficit is within the reference resampling range and the excess exceeds the deficit.","rule":"resampled_upper_tail_deficit"},"packing_rms":{"boundary":"inclusive","copy_against":"all_training_designs","denominator":"all_panel_draws","distinct":"greedy_representatives_in_ascending_verified_key_order","metric":"minimum_rms_per_sphere","symmetry":"sphere_permutations_and_signed_axis_permutations_about_cube_center","tolerance":"1/1000"},"panel_draws":512,"parent_sampling":"uniform_without_replacement","plausibility_role":"report_only","reference":"heldout_elite_same_threshold","reference_runs_min":20,"resamples":400,"statistics":["binned_rewards","mmd_rewards","upper_tail_deficit"],"validity_min":0.9},"revision":3,"settings":{"draws":512},"smac3":null}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `action` | string | Requested numerical action |
| `budget` | object | Signed allocation or stage quote |
| `floors` | object | Applicable registered policy |
| `revision` | integer | Committed campaign revision |
| `settings` | object | Effective numerical settings |
| `smac3` | null | Optional advisor result |
<!-- /generated -->

## B8. group_probe, trial, live (FlowTTD)

<!-- generated:floors-live -->
| Component | Registered setting | Value |
|---|---|---|
| `flowttd` | `informative_fraction_min` | 0.3 |
| `flowttd` | `children` | 8 |
| `flowttd` | `groups` | 16 |
| `flowttd` | `live_iterations_min` | 10000 |
| `flowttd` | `block_default` | 250 |
| `flowttd` | `block_tuning` | 50 |
| `flowttd` | `block_max` | 500 |
| `flowttd` | `refit_interval` | 250 |
| `flowttd` | `collapse_window_children` | 1280 |
| `flowttd` | `collapse_distinct_class_fraction_min` | 0.2 |
<!-- /generated -->

First measure whether sibling rewards vary at the frozen launch recipe. For instance, if six of sixteen parents have children with distinct rewards, the informative fraction is 6/16 = 0.375, above the 0.30 floor. Only the informative groups contribute a learning signal. If the probe fails, inspect the refit options. A changed radius requires screening, committing, capture and probing at that radius.

When `live` is legal, preview the next block. Iterations label sibling rewards and update the field through NFT. At every refit boundary the same action fits the model on the updated buffer and records its checkpoint, training size, passes and update count. The original capture receipt and frozen recipe remain available across these updates. New fit data, a codec change or a new recipe reopen capture. Use `read_history(stage="live", offset=0, limit=20)` to inspect iterations. Inspect the live action settlement for its scheduled refits. Trial iterations belong to the trial history.

The rows below were read from the completed cube21 CPU rehearsal in B16. The ordinary sampler uses `local_move="none"`. A random edit used to calibrate a sweep and an explicitly requested `move_trial` carry their own provenance.

<!-- generated:example-live -->
**Read the first live rows from the cube21 rehearsal.** Public history read from the recorded CPU rehearsal in `cube21-rehearsal`.

```json
{"arguments":{"limit":2,"offset":0,"stage":"live"},"tool":"read_history"}
```

Response

```json
{"next_offset":2,"offset":0,"rows":[{"applied":true,"best":57179965.0,"best_of_k":55504431.5,"collapse":false,"distinct_classes":16,"groups":4,"informative_groups":4,"iteration":0,"k":4,"mean_best_child_gain":12742517.5,"recent_children":16,"recent_distinct_class_fraction":1.0,"relative_weight_change":0.0009130815067873914,"update_over_exploration":0.025039822721499492,"withheld_groups":0},{"applied":true,"best":73857764.0,"best_of_k":66773670.25,"buffer_refit":{"complete":true,"completed_passes":1,"corpus":"d9c6a18d24f4687e51caedb09e6b5cbcbdd5837ad9b4286ef3b3fd63366611b6","updates":32},"collapse":false,"distinct_classes":16,"groups":4,"informative_groups":4,"iteration":1,"k":4,"mean_best_child_gain":5607331.25,"recent_children":32,"recent_distinct_class_fraction":1.0,"relative_weight_change":0.0008522948293212853,"update_over_exploration":0.02691933341245734,"withheld_groups":0}],"total":5}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | integer | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `rows` | array | Records on this page |
| `total` | integer | Number of records available |
<!-- /generated -->

## B9. move_trial

A move you wrote is tested against the current recipe at equal cost. It is optional.
Read: paired best rewards; whether each raw proposal was valid; what the repair changed.
A gain counts for the move only when the raw proposal is valid. Gains produced by the repair are reported separately.

## B10. Your own designs and questions

<!-- generated:floors-designs -->
| Component | Registered setting | Value |
|---|---|---|
| `marvin_designs` | `stages` | ["prior","data"] |
| `marvin_designs` | `training_fraction_max` | 0.1 |
| `marvin_designs` | `in_heldout_reference` | false |
| `marvin_designs` | `same_elite_threshold` | true |
| `waivers` | `rule` | "signed_waiver" |
| `waivers` | `expensive_verifier_scales` | ["training_min","elite_reference_min","fit_passes","live_iterations"] |
| `waivers` | `not_waivable` | ["stage_order","capture"] |

The operator can lower these named minima by signature: `budget.data_share_min`, `budget.flowttd_share_min`, `budget.reserve_min_seconds`, `pilot.evaluations_min`, `pilot.chance_valid_min`, `data_nevergrad.run_evaluations_min`, `data_nevergrad.run_evaluations_per_site`, `data_nevergrad.training_min`, `data_nevergrad.training_per_site`, `data_nevergrad.elite_reference_min`, `data_nevergrad.holdout_min`, `data_nevergrad.holdout_fraction`, `flow_model.width_min`, `flow_model.depth_min`, `flow_model.heads_min`, `fit.batch_min`, `fit.fit_passes`, `fit.refit_passes`, `fit.validation_block_min`, `flowttd.live_iterations_min`, `flowttd.informative_fraction_min`. The four expensive-verifier scales also have flat aliases. `steer 'decline: reason'` declines a request.
<!-- /generated -->

The opening message includes the mathematician’s Markdown brief when `create --brief FILE` supplies one. `read_problem(section)` pages through `object`, `verifier`, `constraints` or `encodings`. The object section shows a valid and an invalid design. Black-box contracts withhold the verifier source.

`evaluate_design(object, reason)` accepts one design or an array of up to 16. It is legal in every stage. A single evaluation returns the fields below. A batch retains a result for each submitted design.

| Field | Meaning |
|---|---|
| `valid` | Whether the object passes every constraint |
| `rewards` | The contract's reward keys and values |
| `class_key` | The symmetry class of the object |
| `rank` | Where the reward would stand in the buffer |
| `nearest` | Up to three closest buffer designs: index, distance, reward |
| `cost_seconds` | Time charged |

`analyze(code, reason)` runs Marvin’s Python calculations with NumPy and SciPy on the exported public buffer. `buffer.json` and `buffer.npz` include encodings, rewards, features, origin, class key and run ID. For example, count the rows or compare feature distributions across the top and bottom reward quartiles. The host charges the other bucket and records the program and bounded output. The result is labelled “computed, not certified”. Use `evaluate_design` to verify any reward claim. Read `features` directly from a public `read_buffer` row to interpret its coordinates.

Rank uses competition ranking by reward among eligible public representatives. Nearest-neighbor distances use the fraction of different encoded tokens for a categorical design and the Euclidean norm in encoded coordinates for a continuous design. Both calculations exclude sealed and target designs.

`propose_design` returns the same, plus `added` and, when not added, the reason (below the elite threshold, duplicate class, the 10% cap, wrong stage). `source` is "pattern" or "recalled".
Before an optimizer threshold exists a valid, distinct proposal is staged for later selection. The result distinguishes staging from training admission. In qualification mode Marvin design that meets the target is certified and labelled "proposed by Marvin". It is never counted as a FlowTTD result.

`ask_flow(parent, radius)` returns, with no verification:
- Discrete objects return the empirical change probability per site and the three most frequent token values in 32 children. A site with fewer than three legal values lists all of them.
- Continuous objects return the mean displacement and its sample standard deviation in each encoded coordinate over 32 children.

Questions wait for an operator answer unless the signed budget supplies a positive `mathematician_timeout_seconds`. When that timeout expires, the host records and applies Marvin's stated default. A floor change requires the operator’s detached signature.

`read_buffer` returns public representatives. For a single oversized design, repeat the same page with its `next_detail_cursor` as `detail_cursor`. Concatenate the returned `json_fragment` strings, decode the complete JSON row, then follow `next_offset` to the next design. The cursor is checked against the public representative on every request.

<!-- generated:example-designs -->
**Score two equal rows.** Recorded call in `census`.

```json
{"arguments":{"object":{"matrix":[[1,1],[1,1]]},"reason":"Equal rows should be singular."},"tool":"evaluate_design"}
```

Response

```json
{"class_key":"1,1;1,1","cost_seconds":0.11823776799974439,"nearest":[],"rank":1,"rewards":{"absolute_determinant":0},"valid":true}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `class_key` | string | Verifier equivalence class |
| `cost_seconds` | number | Time charged |
| `nearest` | array | Public neighbors, distances, and rewards |
| `rank` | integer | Rank by descending reward among public buffer designs |
| `rewards` | object | Rewards in the contract’s units |
| `valid` | boolean | The verifier accepted the submitted object |

**Stage this design for comparison.** Recorded call in `census`.

```json
{"arguments":{"object":{"matrix":[[1,1],[1,1]]},"reason":"Use equal rows as a singular baseline.","source":"pattern"},"tool":"propose_design"}
```

Response

```json
{"added":false,"class_key":"1,1;1,1","cost_seconds":0.10937578799985204,"nearest":[],"rank":1,"reason":"elite threshold unavailable; staged for data selection","rewards":{"absolute_determinant":0},"staged":true,"valid":true}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `added` | boolean | Entered the verified training selection |
| `class_key` | string | Verifier equivalence class |
| `cost_seconds` | number | Time charged |
| `nearest` | array | Public neighbors, distances, and rewards |
| `rank` | integer | Rank by descending reward among public buffer designs |
| `reason` | string | Explanation of the recorded outcome |
| `rewards` | object | Rewards in the contract’s units |
| `staged` | boolean | Retained for future elite selection |
| `valid` | boolean | The verifier accepted the submitted object |

**Inspect its public representative.** Recorded call in `census`.

```json
{"arguments":{"limit":1,"offset":0,"sort":"reward"},"tool":"read_buffer"}
```

Response

```json
{"next_offset":null,"offset":0,"rows":[{"class_key":"1,1;1,1","features":[1.0,1.6773522257026126e-17],"index":1,"object":{"matrix":[[1,1],[1,1]]},"origin":"marvin","reward":0,"stage":"propose_design"}],"total":1}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | null | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `rows` | array | Records on this page |
| `total` | integer | Number of records available |

**Read the public object format.** Recorded call in `census`.

```json
{"arguments":{"section":"object"},"tool":"read_problem"}
```

Response

```json
{"next_offset":null,"offset":0,"section":"object","text":"{\n  \"format\": {\n    \"matrix\": {\n      \"type\": \"int\",\n      \"shape\": [\n        2,\n        2\n      ]\n    }\n  },\n  \"valid_example\": {\n    \"matrix\": [\n      [\n        1,\n        -1\n      ],\n      [\n        -1,\n        -1\n      ]\n    ]\n  },\n  \"invalid_example\": {}\n}"}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | null | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `section` | string | Reference section |
| `text` | string | Requested reference text |

**Compute the number of exposed design rows.** Recorded call in `census`.

```json
{"arguments":{"code":"import json\nwith open(\"buffer.json\") as f: rows = json.load(f)\nprint(len(rows))","reason":"Measure the size of the public buffer."},"tool":"analyze"}
```

Response

```json
{"backend":"isolated Python / Landlock and seccomp","cost_seconds":0.7414390789999743,"label":"computed, not certified","ok":true,"output":"1\n","truncated":false}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `backend` | string | backend |
| `cost_seconds` | number | Time charged |
| `label` | string | label |
| `ok` | boolean | ok |
| `output` | string | output |
| `truncated` | boolean | truncated |

**Pause for a decision.** Recorded call in `census`.

```json
{"arguments":{"default_if_no_answer":"Keep the target.","evidence":"The planned census has sixteen labelled matrices.","question":"Keep the census target?"},"tool":"ask_mathematician"}
```

Response

```json
{"asked_at":1796657660.4563634,"deadline":null,"default_if_no_answer":"Keep the target.","evidence":"The planned census has sixteen labelled matrices.","kind":"question","paused":true,"prior_phase":"prior","question":"Keep the census target?"}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `asked_at` | number | Unix timestamp of the operator question |
| `deadline` | null | Unix timestamp of an authorized default, if supplied |
| `default_if_no_answer` | string | Recorded default answer |
| `evidence` | string | Reason for asking the mathematician |
| `kind` | string | Operator decision requested |
| `paused` | boolean | Campaign is awaiting the operator |
| `prior_phase` | string | Stage at which the request was opened |
| `question` | string | Question addressed to the operator |

**Inspect the recorded answer.** Recorded call in `census`.

```json
{"arguments":{"limit":1,"offset":1,"stage":"ask_mathematician"},"tool":"read_history"}
```

Response

```json
{"next_offset":null,"offset":1,"rows":[{"action":"ask_mathematician","phase":"prior","result":{"answer":"Keep the target.","default_applied":false,"paused":false,"question":"Keep the census target?"},"revision":5}],"total":2}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | null | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `rows` | array | Records on this page |
| `total` | integer | Number of records available |

**Request a signed floor decision.** Recorded call in `census`.

```json
{"arguments":{"floor":"fit_passes","proposed_value":9000,"reason":"Demonstrate the operator decision path."},"tool":"request_waiver"}
```

Response

```json
{"asked_at":1796657660.4608045,"deadline":null,"floor":"fit_passes","kind":"waiver","paused":true,"payload":{"bound":9000,"campaign":"e2c673fde59a787ce962a1ebf14ea9acde3217c73c3f1bf56380eb1a22996ccc","floor":"fit_passes","profile_digest":"f9ae1b5f7bc34cdd992909ab5b63b2c1db9c685efcd2663ac58112770e95aa24","reason":"Demonstrate the operator decision path.","scope":"campaign"},"prior_phase":"prior","proposed_value":9000,"reason":"Demonstrate the operator decision path."}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `asked_at` | number | Unix timestamp of the operator question |
| `deadline` | null | Unix timestamp of an authorized default, if supplied |
| `floor` | string | Requested policy bound |
| `kind` | string | Operator decision requested |
| `paused` | boolean | Campaign is awaiting the operator |
| `payload` | object | Exact document that the operator would sign |
| `prior_phase` | string | Stage at which the request was opened |
| `proposed_value` | integer | Requested reduced bound |
| `reason` | string | Explanation of the recorded outcome |

**Submit the known Sylvester matrix in a separate prior phase.** Recorded call in `known-witness`.

```json
{"arguments":{"object":{"matrix":[[1,1,1,1,1,1,1,1],[1,-1,1,-1,1,-1,1,-1],[1,1,-1,-1,1,1,-1,-1],[1,-1,-1,1,1,-1,-1,1],[1,1,1,1,-1,-1,-1,-1],[1,-1,1,-1,-1,1,-1,1],[1,1,-1,-1,-1,-1,1,1],[1,-1,-1,1,-1,1,1,-1]]},"reason":"The rows of the order-eight Sylvester matrix are orthogonal.","source":"recalled"},"tool":"propose_design"}
```

Response

```json
{"added":false,"certificate":{"attribution":"proposed by Marvin","flowttd_result":false,"origin":"marvin","raw_valid":true,"recipe":"direct","repair_changed":false,"repair_reason":"unchanged","revision":1,"score":4096,"source":"recalled","stage":"propose_design"},"class_key":"1,1,1,1,1,1,1,1;1,-1,1,-1,1,-1,1,-1;1,1,-1,-1,1,1,-1,-1;1,-1,-1,1,1,-1,-1,1;1,1,1,1,-1,-1,-1,-1;1,-1,1,-1,-1,1,-1,1;1,1,-1,-1,-1,-1,1,1;1,-1,-1,1,-1,1,1,-1","cost_seconds":0.1226121570007308,"nearest":[],"rank":1,"reason":"elite threshold unavailable; staged for data selection","rewards":{"absolute_determinant":4096},"staged":true,"valid":true}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `added` | boolean | Entered the verified training selection |
| `certificate` | object | certificate |
| `class_key` | string | Verifier equivalence class |
| `cost_seconds` | number | Time charged |
| `nearest` | array | Public neighbors, distances, and rewards |
| `rank` | integer | Rank by descending reward among public buffer designs |
| `reason` | string | Explanation of the recorded outcome |
| `rewards` | object | Rewards in the contract’s units |
| `staged` | boolean | Retained for future elite selection |
| `valid` | boolean | The verifier accepted the submitted object |

**Read the marvin-proposed determinant witness.** Recorded call in `known-witness`.

```json
{"arguments":{"index":0},"tool":"read_certificate"}
```

Response

```json
{"attribution":"proposed by Marvin","flowttd_result":false,"independently_checked":true,"index":0,"origin":"marvin","raw_valid":true,"recipe":"direct","repair_changed":false,"repair_reason":"unchanged","revision":1,"score":4096,"source":"recalled","stage":"propose_design","verified":true}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `attribution` | string | attribution |
| `flowttd_result` | boolean | A learned live draw produced the certificate |
| `independently_checked` | boolean | Recorded independent checker agreement |
| `index` | integer | Index of the certificate |
| `origin` | string | Producer of the design |
| `raw_valid` | boolean | Validity before repair |
| `recipe` | string | Generating recipe |
| `repair_changed` | boolean | Repair changed the submitted design |
| `repair_reason` | string | Recorded repair description |
| `revision` | integer | Committed campaign revision |
| `score` | integer | Verified primary reward |
| `source` | string | source |
| `stage` | string | Stage of the observation |
| `verified` | boolean | The stored certificate matches its independent check |
<!-- /generated -->

## B11. Component notes

**Nevergrad.** Runs the first optimization and produces the training data. Each run starts from its own seed and reports every verified object. Runs are the unit of independence: the training set, the validation split and the held-out reference come from different runs. The acquire preview names the optimizer, minimum evaluations per run, data requirements and time share. The host adds independently seeded runs until the data requirements or budget determine the outcome.

**SMAC3.** A surrogate over numeric settings (learning rate, batch size, radius within the swept range, children per parent). It models the yield measured by trials at equal cost. Its advice carries an advice ID and the number of trials behind it. Trust it from 8 trials at the current stage. Before that, use the defaults or your own reasoned value. It does not choose the encoding, the data or the sampler; you do.

**FlowTTD labels and updates.** Each iteration takes parents from the buffer, corrupts each at the radius, and lets the flow produce a sibling group. Siblings are labelled relative to one another by reward. A group whose siblings all tie carries no signal and is skipped. The weights are updated on the labelled groups; better children enter the buffer. The share of informative groups therefore bounds the learning signal.

**Parent selection.** By default each group takes the parent with the highest priority: its best child's reward (its own before the first visit) plus a bonus that shrinks with its visits. Counts restart at every call. A contract with `parent_selection: "lineage-puct-v1"` changes four things: a visit also counts for every ancestor; within an iteration a parent, its ancestors and its descendants are chosen once; each group adds its two best new children; and a state that is not a launch design stays only while it is among the 1,000 best of the whole archive. Counts then persist across `live` calls. The setting is the mathematician's, not yours.

**Fast reward.** If declared, the verifier supplies a cautious reward for search. The backend checks public target candidates independently. When time permits, it checks leading designs after completed actions and once at the end within the reserve. A timeout leaves the check pending. Read `exact` for the highest checked score among confirmed designs and its fast reward. Report both, the number refuted and whether any checks remain owed. Refuted designs cannot be results or future parents.

**Samplers.** Discrete objects: categorical flow with Euler jumps. Continuous objects: midpoint CFM, or Euler PCFM when constraints must hold along the path. At least 64 integration steps. For categorical designs, the default `bernoulli` law selects each site independently with probability equal to the radius. The `exact-count` law selects exactly \(k\) sites uniformly without replacement, as described in B6. Its effective radius is \(k/n\), where \(n\) is the number of sites. A selected site may retain its original symbol.

**PCFM constraints.** You choose what is projected during sampling: contract constraints, at the contract's values, and the problem's sampler constraints (`read_problem`, section `constraints`), at values that you set and adapt between blocks. A sampler constraint only steers sampling; what is valid stays with the contract and the verifier. Projection is not repair: read the residual before repair. A floor on the reward makes the projection act as an optimizer, so report such a result together with the zero-field control. Euler PCFM costs far more time per sample than midpoint: preview before you choose it.
<!-- generated:pcfm-format -->
For a packing contract with `min_radius_ticks=10`, the Euler PCFM recipe uses the following sampler fields. The registered residual on two interior points has 9 entries. Available constraint keys depend on the adapter.

```json
{"constraints":{"min_radius_ticks":10},"sampler":"pcfm"}
```
<!-- /generated -->

**Encodings.** The encoding fixes what a site or coordinate is. A good encoding puts the structure you believe in into few sites.
<!-- generated:codec-list -->
The registered codecs for the labelled sign-matrix fixture are `native`, `adjacent-differences-v1`. Read `inspect_discovery.codecs` for the campaign's adapter.
<!-- /generated -->

**Move programs.** Optional. A move maps a valid object to a candidate.
<!-- generated:move-format -->
The interpreter validates this single scalar edit with a bound of 10 work units. It negates the first entry of the decoded proposal.

```json
{"edits":[{"path":["matrix",0,0],"value":["mul",-1,["get","candidate","matrix",0,0]]}]}
```
<!-- /generated -->

**Verifier and checker.** The contract defines the verifier. A public target certificate requires the verifier to reach the target and the independent checker to confirm validity and class. The scores must agree unless a fast reward is declared, in which case the checked score must be at least as high. Report numerical values as computed, never as exact. `read_certificate` checks the contract digest and recorded agreement. The operator can replay the object with `verify`. Read both implementations before spending the budget. Never edit them.

## B12. Reading the evidence

| Quantity | Meaning | Trust it when |
|---|---|---|
| Held-out loss | Fit quality on unseen elite objects | Compared across checkpoints of one fit, not across encodings |
| Learnability correlation | Whether reward is predictable from the encoding | The interval excludes zero and the shuffled value is near zero |
| Copy share | Samples equal to a training object | Always; high values mean memorization |
| Zero-field arm | What the corrupted start alone gives | Paired seeds with the learned arm |
| Random-edit arm | What undirected change of the same size gives | Same parents and same number of sites changed |
| Best-of-k | Expected best reward among k draws | k equals the planned children per parent |
| Pull | (generated − reference) / combined uncertainty per bin | Describes a merged bin with at least 5 expected counts |
| Binned statistic | Sum of squared fraction differences divided by reference fractions | Read its run-resampled p-value beside MMD and the upper-tail deficit (B7) |
| Informative groups | Sibling groups whose rewards differ | Measured at the radius you will run |
| SMAC3 advice | Predicted setting quality | At least 8 trials at this stage |
| `ask_flow` change probabilities | Where the model wants to edit | The model passed the activity check |

## B13. Limits

Marvin has up to 400 turns per campaign, 200 in FlowTTD and 40 per other stage. The last campaign turn is reserved for reporting. A live call defaults to 250 iterations and caps at 500. A deterministic campaign stops and reports an unchanged unsuccessful screen. An operator can inspect an interrupted worker’s traceback and use `recover` at the recorded revision to reopen that stage. The replay retains the failed attempt and its spent time.

<!-- generated:floors-limits -->
| Component | Registered setting | Value |
|---|---|---|
| `budget` | `pilot_share_max` | 0.01 |
| `budget` | `data_share_min` | 0.1 |
| `budget` | `data_share_default` | 0.18 |
| `budget` | `data_share_max` | 0.3 |
| `budget` | `fit_share` | 0.15 |
| `budget` | `sampling_share_max` | 0.04 |
| `budget` | `capture_share` | 0.08 |
| `budget` | `other_share` | 0.02 |
| `budget` | `flowttd_share_min` | 0.5 |
| `budget` | `reserve_share` | 0.02 |
| `budget` | `reserve_min_seconds` | 300 |
| `marvin_llm` | `turns_max` | 400 |
| `marvin_llm` | `turns_per_stage_max` | 40 |
| `marvin_llm` | `turns_flowttd_max` | 200 |
| `marvin_llm` | `identical_rejected_action_max` | 3 |
| `marvin_llm` | `tool_response_tokens_max` | 2000 |
| `marvin_llm` | `always_loaded_tokens_max` | 4000 |
| `marvin_llm` | `buffer_page_max` | 20 |
<!-- /generated -->

## B14. Common errors

| Error | Fix |
|---|---|
| Stale revision | `inspect_discovery`, then retry with the current revision |
| Below floor: `<name>` | Raise that setting to the floor shown, or `request_waiver` |
| Action not legal in this stage | Read the legal actions from `inspect_discovery` |
| Unknown tool | Use only the tools in A1 |
| Unaffordable | Reduce the size, or stop and report |
| Advice mismatch | Apply SMAC3 advice by advice ID |
| Capture blocked: nothing changed | Change data, model, encoding or recipe first |
| Field inactive | Learned draws equal zero-field draws; go back to the radius sweep or the fit |
| Proposal not added | Read the reason; do not resubmit the same object |

**Recorded diagnostics.** These calls were made before their prerequisites. They illustrate the corresponding error messages. Return to the legal actions in `inspect_discovery()` before retrying.

<!-- generated:example-recovery -->
| Fixture | Rejected Marvin call | Recorded error |
|---|---|---|
| census | `{"arguments":{"parent":{"matrix":[[1,1],[1,1]]},"radius":0.1},"tool":"ask_flow"}` | `ValueError: ask_flow requires a fitted model` |
| calibration | `{"arguments":{"action":"fit","expected_revision":2},"tool":"suggest_discovery_recipe"}` | `ValueError: stale or out-of-stage advice request` |
| calibration | `{"arguments":{"action":"acquire","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit acquire` |
| calibration | `{"arguments":{"action":"learnability","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit learnability` |
| calibration | `{"arguments":{"action":"fit","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit fit` |
| calibration | `{"arguments":{"action":"refit","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit refit` |
| calibration | `{"arguments":{"action":"screen","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit screen` |
| calibration | `{"arguments":{"action":"recipe","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit recipe` |
| calibration | `{"arguments":{"action":"capture","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit capture` |
| calibration | `{"arguments":{"action":"group_probe","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit group_probe` |
| calibration | `{"arguments":{"action":"trial","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit trial` |
| calibration | `{"arguments":{"action":"move_trial","expected_revision":2,"settings":{}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit move_trial` |
| calibration | `{"arguments":{"action":"live","expected_revision":2,"settings":{"iterations":250}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit live` |
| calibration | `{"arguments":{"action":"live","expected_revision":2,"settings":{"iterations":250}},"tool":"advance_discovery"}` | `ValueError: stage pilot does not permit live` |
<!-- /generated -->

## B15. Recovery

- Stale revision: inspect, then retry with the new revision.
- After an interruption a reservation may be pending. Inspect before anything else.
- Never re-issue a paid action without inspecting first; it may already have run.
- If a reservation stays pending, `ask_mathematician`; the operator runs `recover`.
- After your context is compacted, reread the research note, then inspect.

## B16. Walk-through

This historical CPU rehearsal ran on the PR #162 host, which selected formal capture parents by launch priority. B7 describes the uniform parent selection registered for new campaigns. Every numerical stage entered through the ordinary deterministic driver. The deliberately injected pilot exception exercised operator recovery. The analytical and privacy checks also used the public tool handlers.

<!-- generated:walkthrough -->
AgenticDD ran cube21 on CPU with the built-in deterministic driver, seed 162, and the development rehearsal floors. Its contract asks for 21 equal spheres in the unit cube in three dimensions. The verifier measures their radius in billionths of the cube side. The target was 177,162,268 ticks. The run started at the optional prior, reached `qualified`, and logged 5 FlowTTD iterations in 27.9 seconds. Rehearsal mode records gate outcomes and can exercise the next stage after a failed gate. It cannot certify a target or establish production admission.

The table gives Marvin's equivalent calls at the recorded revisions. For each SMAC3-guided action, obtain the displayed advice ID with `suggest_discovery_recipe` at that revision. The other actions use the rehearsal defaults unless a reason is shown. Nevergrad supplied the data. Its training, validation and reference counts come from disjoint optimizer runs.

| Revision | Stage and equivalent call | Resulting phase | Measured evidence |
|---:|---|---|---|
| 1 | `advance_discovery(action="prior", settings={}, expected_revision=0)` | `pilot` | `{"rows":0}` |
| 2 | `pilot` | `interrupted` | `{"exception":"injected acceptance-test worker fault","reason":"ArithmeticError"}` |
| 3 | `recover` | `pilot` | `{"preserved_failed_revision":2,"resume_phase":"pilot"}` |
| 4 | `advance_discovery(action="pilot", settings={}, expected_revision=3)` | `acquire` | `{"evaluations":24,"reason":"measured","valid_objects":24}` |
| 5 | `advance_discovery(action="acquire", settings={}, expected_revision=4)` | `learnability` | `{"actual_min_run_evaluations":16,"completed_roots":83,"elite_reference_count":40,"evaluations":1328,"holdout_objects":16,"split_run_counts":{"elite_reference":27,"holdout":9,"probe_holdout":8,"training":29},"training_median":21089212,"training_objects":64,"workers":2}` |
| 6 | `analyze` | `learnability` | `{"label":"computed, not certified","ok":true}` |
| 7 | `analyze` | `learnability` | `{"label":"computed, not certified","ok":false}` |
| 8 | `learnability` | `learnability` | `{"correlation":0.086626006722291,"interval":[-0.002444990542602275,0.4359698681732579],"shuffled_correlation":-0.07423745538172502,"warning":"score not learnable in this encoding: the held-out probe did not establish positive ranking"}` |
| 9 | `advance_discovery(action="learnability", settings={"reason":"Finite score probe is inconclusive; evaluate the generative reward law independently."}, expected_revision=8)` | `fit` | `{"correlation":0.086626006722291,"interval":[-0.002444990542602275,0.4359698681732579],"shuffled_correlation":-0.07423745538172502,"warning":"score not learnable in this encoding: the held-out probe did not establish positive ranking"}` |
| 10 | `advance_discovery(action="fit", settings={"advice_id":"af8428f786041013b27552f94096dea1c8c30ab5136baf68e033d436b77bb913"}, expected_revision=9)` | `screen` | `{"completed_passes":2,"training_rows":64,"updates":32}` |
| 11 | `advance_discovery(action="screen", settings={}, expected_revision=10)` | `recipe` | `{"activity_fraction":1.0,"plausible":true,"probe_radius":0.1,"resolution_pass":true}` |
| 12 | `advance_discovery(action="recipe", settings={}, expected_revision=11)` | `capture` | `{"launch_recipe":{"constraints":{},"local_move":"none","radius":0.1,"sampler":"midpoint","steps":2}}` |
| 13 | `advance_discovery(action="capture", settings={}, expected_revision=12)` | `group_probe` | `{"binned_p":1.0,"class_rule":"sphere-rms-0.001-matched-cube-isometries","copy_fraction":0.0,"decision":"pass_shift_reported","distinct_class_fraction":1.0,"draws":32,"guards_passed":true,"mmd_p":0.024390243902439025,"packing_rms":{"boundary":"inclusive","copy_against":"all_training_designs","denominator":"all_panel_draws","distinct":"greedy_representatives_in_ascending_verified_key_order","metric":"minimum_rms_per_sphere","symmetry":"sphere_permutations_and_signed_axis_permutations_about_cube_center","tolerance":"1/1000"},"parent_groups":32,"passed":true,"reference_runs":27,"score_decision":"pass_shift_reported","upper_tail_deficit_p":1.0,"validity":1.0}` |
| 14 | `advance_discovery(action="group_probe", settings={}, expected_revision=13)` | `live` | `{"informative_fraction":1.0,"passed":true}` |
| 15 | `advance_discovery(action="live", settings={"advice_id":"1817a2b2611e45d1f22194f7971bc22b5b685eacefc0fb5299aac20a1f68888f"}, expected_revision=14)` | `live` | `{"buffer_refit_count":1,"iterations":3,"updates":3}` |
| 16 | `live` | `qualified` | `{"buffer_refit_count":1,"iterations":2,"updates":2}` |

Buffer refits inside the live blocks:

| Iteration | Updates | Training rows | Completed passes |
|---:|---:|---:|---:|
| 2 | 32 | 128 | 1 |
| 4 | 32 | 128 | 1 |

The host wrote the capture and boosting figures and their bin tables. A certifying campaign exposes its first certificate through `read_certificate(index=0)`. This rehearsal recorded zero certificates.
<!-- /generated -->

## B17. Report figures

The host draws both figures at the report stage and after every FlowTTD block. You do not plot. You read the bin table with `read_history(stage="report")` and interpret it.

<!-- generated:floors-report -->
| Component | Registered setting | Value |
|---|---|---|
| `report` | `figures` | ["capture_histogram_with_pulls","boosting_histogram_with_pulls"] |
| `report` | `binning` | "shared across all curves in a figure; one bin per value for integer rewards" |
| `report` | `bin_expected_count_min` | 5 |
| `report` | `normalisation` | "unit area; a counts version is saved alongside" |
| `report` | `uncertainties` | "Capture resamples optimizer runs for reference and clusters by parent for generated children. Boosting uses run resampling and Poisson errors." |
| `report` | `pull` | "(sample - reference) / sqrt(sigma_sample^2 + sigma_reference^2)" |
| `report` | `pull_bands` | [1,2] |
| `report` | `boosting_snapshots` | ["chance","training_elite","flowttd_first_block","flowttd_mid","flowttd_last_block"] |
| `report` | `boosting_pull_reference` | "training_elite" |
| `report` | `marks` | ["target","best_certified"] |
| `report` | `outputs` | ["pdf","png","csv"] |
<!-- /generated -->

The host includes the measured radius sweep in the final report. The table gives the learned, zero-field and random-edit outcomes for each checkpoint and radius, and records the plausibility comparison at the chosen launch. Large tables accompany the report as `radius-sweep.md`.

**Figure 1, capture.** The upper panel compares the held-out elite reward histogram with generated samples. The lower panel shows per-bin pulls with bands at ±1 and ±2. A negative pull in an upper reward bin means the generated fraction there fell below the reference fraction. Read the neighboring bins and their counts to locate the discrepancy. Admission uses the reference-resampled histogram and MMD p-values or the upward-shift route in B7, together with all three guards. An isolated pull crossing a plotted band does not veto a panel. The upward-shift route measures the largest excess and deficit on the registered reward grid.

**Figure 2, boosting.** The upper panel compares chance, training elites, and children from the first, middle and last blocks using shared bins. The lower panel compares the last block with the training elites. Report the fractions and counts in high-reward bins for each observed block, and use the iteration history to check whether the improvement spans multiple blocks. A reward bin absent from training identifies a different observed reward, while class keys identify distinct designs. The target and best certified score have separate marks.

Each figure uses common bin boundaries, merges sparse bins using the expected count floor, and has both normalized and count versions. Reference uncertainty resamples whole optimizer runs. The plotted pulls use reference-run and sampled-parent uncertainty. The gate uses the resampled p-values in B7.

<!-- generated:example-report -->
**Read the first available report bin.** Recorded call in `calibration`.

```json
{"arguments":{"limit":1,"offset":0,"stage":"report"},"tool":"read_history"}
```

Response

```json
{"next_offset":1,"offset":0,"rows":[{"figure":"capture","lower":-0.5,"pull":null,"reference_count":0.0,"reference_fraction":null,"reference_sigma":null,"sample_count":0.0,"sample_fraction":null,"sample_sigma":null,"series":"capture","upper":0.5}],"stage":"report","total":13}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | integer | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `rows` | array | Records on this page |
| `stage` | string | Stage of the observation |
| `total` | integer | Number of records available |

**Read the first report rows from the cube21 rehearsal.** Public history read from the recorded CPU rehearsal in `cube21-rehearsal`.

```json
{"arguments":{"limit":2,"offset":0,"stage":"report"},"tool":"read_history"}
```

Response

```json
{"next_offset":2,"offset":0,"rows":[{"figure":"capture","lower":15938573.0,"pull":null,"reference_count":40.0,"reference_fraction":1.0,"reference_sigma":0.0,"sample_count":32.0,"sample_fraction":1.0,"sample_sigma":0.0,"series":"capture","upper":50188450.0},{"figure":"boosting","lower":187117.5,"pull":3.5815749876881227,"reference_count":14.0,"reference_fraction":0.21875,"reference_sigma":0.052060753458381646,"sample_count":23.0,"sample_fraction":0.9583333333333334,"sample_sigma":0.1998263134713633,"series":"chance","upper":18162282.5}],"stage":"report","total":17}
```

| Response field | JSON type | Meaning |
|---|---|---|
| `next_offset` | integer | Cursor for the next page |
| `offset` | integer | Cursor of this page |
| `rows` | array | Records on this page |
| `stage` | string | Stage of the observation |
| `total` | integer | Number of records available |
<!-- /generated -->

## B18. Glossary

- Zero-field control: the sampler with the learned field switched off; it returns the corrupted start.
- Random edit: a random change of the same number of sites as the learned proposal, from the same parent.
- Best-of-k: the expected best reward among k independent draws.
- Pull: the difference in a histogram bin divided by its combined uncertainty.
- Probe: a measurement that leaves the recipe unchanged.
- Launch recipe: the radius, integration steps, sampler, constraints and `local_move` used for capture and live sampling. The registered live sampler uses `local_move="none"`.
- Waiver: a signed statement from the mathematician that lowers a named floor to a stated value.
