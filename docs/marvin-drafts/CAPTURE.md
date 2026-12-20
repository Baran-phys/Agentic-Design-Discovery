## B7. capture

The contract selects `capture={mode}` and supplies `capture_margin`. Preview `capture` with empty settings. Its draw count is a ceiling. The backend owns the clock, exact verification, the sealed reference population, validity and copy counts.

Each draw samples a fitted parent and a reference design independently, uniformly with replacement. One child at the committed radius earns +1 for beating that reference, 0 for tying it and −1 for losing. An invalid design receives the contract's invalid reward. The backend stops at the first pass, worse finding or exhausted budget (inconclusive). Purchase j receives alpha 1/(20 j (j+1)). These shares sum to 0.05 over the campaign. Retries and interruptions count as purchases. The first two thresholds are 40 and 120.

The pass test challenges a mean sign at or below minus the margin. The worse test challenges a nonnegative mean sign. Both are conditional on this reference population. Noise is the sample standard deviation of net wins across 200 fixed-seed splits by whole reference run. A margin below twice that noise is refused before purchase.

Use `read_history(stage="capture_evidence", offset=0)`. Follow `next_offset` and join the content fragments for each purchase. Compare the three reward histograms with the reference, the net wins against all reference rewards and the wins, ties and losses against each child's own parent. Inspect valid draws, training copies and distinct classes. The full-noise prior samples and random changes matched to the learned child's edit distance are diagnostics only.

### evidence

At `capture_verdict`, give a verdict even if the process passed. Preview and then advance with the current revision, for example `advance_discovery(action="capture_verdict", expected_revision=R, settings={"panel_id": P, "verdict": "launch", "reason": "..."})`. Use the latest panel ID and explain your judgment using its measurements. Only `launch` opens the group probe. Other choices are `refit`, `change_radius`, `acquire`, `change_encoding` and `change_network`. They record your choice and leave the next action to you.

### gate

Only a pass opens the group probe, including in a rehearsal. A worse finding or an inconclusive panel leaves FlowTTD closed. Inspect the available actions before deciding what to change.

### report

**Figure 1, capture.** Read the learned and reference histograms alongside the pulls. Report each panel's stopping decision, margin, noise, counts and diagnostic arms. Distinguish the process decision from any recorded verdict and give the reason for launch. The backend includes the evidence at launch in the report.
