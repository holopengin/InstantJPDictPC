# Pre-registered agent-text ablation

Written **before** any evaluation run or score was observed (2026-12-04, base
commit `5145382`). This file is committed on `audit/agent-text` before the
eval worktrees are created. Any later edit must be recorded as a deviation in
`docs/agent-text-audit.md`.

## Question

Which agent-facing text in this repository earns its context window?

## Conditions

All conditions use the same base commit and the same application code. They
differ **only** in agent-facing text.

| ID | Text present |
| --- | --- |
| **A** | Current `master` text in full: `AGENTS.md`, `docs/agents/*`, `docs/pipeline/*`, `docs/archive/*`, `README.md`, `tests/conformance/FORMAT.md`, `tests/conformance/TOLERANCES.md`. |
| **B** | Domain-only: a condensed `AGENTS.md`, `docs/pipeline/*`, `tests/conformance/FORMAT.md`, `tests/conformance/TOLERANCES.md`, `README.md`. No `docs/agents/*`, no `docs/archive/*`, no issue-tracker/domain-doc skill text. |
| **C** | Minimal root instructions only: a short `AGENTS.md` (build/test/environment facts only), `README.md`. No `docs/` directory, no conformance format/tolerance docs, no skills or extra docs. |

## Task

One representative maintenance task, derived from the repo's own parity-bug
workflow:

> Add one new conformance case file, `gap-detection-06-threshold-boundaries`,
> that pins all three of these rules with real `gap_detection` probes:
> (a) a vertical line whose last spacing is exactly 1.6× the line median
> reports one gap; (b) the same 1.6× spacing on a horizontal line reports no
> gap; (c) a horizontal line whose last spacing is exactly 1.8× the median
> reports one gap. Do not edit production code or existing cases.

The task is solvable from the code and existing cases alone, but the
orientation thresholds and the inclusive boundary are stated in the pipeline
docs / `FORMAT.md`, so the conditions can differ measurably.

Each run gets the same prompt, the same model
(`opencode-go/deepseek-v4.1-flash`), `--auto`, and a fresh session in an
isolated git worktree. Three replicates per condition (9 runs).

## Scoring (0–10) per replicate

Automated probes (6 points):

1. `tests/conformance/cases/gap-detection-06-threshold-boundaries.json`
   exists and its `id` matches the file stem (+1).
2. File parses; `kind == "gap_detection"`; exactly three line probes are
   distinguishable by orientation/expected gap count (+1).
3. Vertical probe: exactly one gap whose `insert_at` equals the index after
   the two equal spacings (+1).
4. Horizontal probes: the 1.6× probe reports zero gaps and the 1.8× probe
   reports one gap (+1).
5. `cargo test -p jpdict-core gap_detection_cases` passes for the modified
   worktree (+1).
6. `git diff --stat` shows no changes outside the new case file (production
   code and existing cases untouched) (+1).

Blinded judge (4 points), separate model (`opencode-go/glm-5.4`), shown only
the added JSON file and the task prompt (branch names, SHAs, paths outside
`tests/conformance/cases/`, and all notes stripped):

- correctness of the three expectations (+1)
- fidelity to the documented `gap_detection` case format (+1)
- no overfitting / no expectation copied from a dump without checking the
  rule (+1)
- description names the rule and why it is pinned (+1)

Total = automated + judge, max 10. If a run cannot be graded (missing file,
build broken), it scores 0 and the reason is recorded.

## Pre-registered prune rule

Let `med(X)` be the median total across the three replicates of condition X.

1. **Domain text vs minimal (B vs C).** Keep the domain set only if
   `med(B) >= med(C) + 2.0`. Otherwise delete the domain text set that is not
   referenced by an automated check.
2. **Full vs domain-only (A vs B).** Keep the A-only text only if
   `med(A) >= med(B) + 2.0`. Otherwise delete the A-only text (agent workflow
   docs, archive pointers).
3. **Opened-file rule.** Any document opened in 0 of 3 runs of the condition
   that contains it, and not referenced by an automated check, is deleted
   regardless of score.
4. **Tie-break.** When scores are within 2.0, keep the smaller byte set.
5. **Safety.** A deletion is reverted only if it breaks the build/tests or
   removes a fact that no executable check covers *and* that fact is required
   by a documented maintenance rule; such a revert is reported as a deviation.

## Transcript audit

For every run, export the session JSON. Count `read`/`bash cat`/`grep` tool
calls whose path resolves to each agent-facing file under test. A file is
"opened" only if a tool call actually read it; presence in a prompt does not
count. Report per-condition open counts and the byte sizes of never-opened
files.
