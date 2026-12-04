# Agent text audit (2026-12-05)

Base: `master` `5145382`. Branch: `audit/agent-text`. Pre-registration:
`PRE_REGISTRATION.md` (commit `25275c4`, written before any run).

This was an audit of agent-facing prose, not of the Rust code. There was no
`skills/` directory and no `.cursor/` rules file in the repo; the text under
test was `AGENTS.md`, `docs/agents/`, `docs/pipeline/`, `docs/archive/`,
`README.md`, and `tests/conformance/{FORMAT,TOLERANCES}.md`.

> Merge note (2026-12-05): the `.github/workflows/agent-text.yml` workflow is on
> `audit/agent-text` but is not in this squashed merge because the pushing
> OAuth token lacks the `workflow` scope. Add it with a workflow-scoped token;
> `tools/check_agent_text.py` and the pre-commit hook are active meanwhile.

## Inventory and disposition

| file | before | after | classification |
|---|---:|---:|---|
| `AGENTS.md` | 1214 | 519 | Issue-tracker/triage/domain sections restated an absent workflow (`.scratch/`, `CONTEXT.md`, `docs/adr/` do not exist) → deleted. Sync/parity prose moved to the script/CI and a conformance rule; kept only commands, the case rule, and the known baseline failure. |
| `docs/agents/domain.md` | 1443 | 0 | Workflow prose for a skill set that is not in this repo; every referenced file is absent → deleted. |
| `docs/agents/issue-tracker.md` | 1810 | 0 | Describes a `.scratch/` tracker that does not exist; 4 dead paths → deleted. |
| `docs/agents/triage-labels.md` | 1045 | 0 | Maps labels to the same labels for an absent skill set → deleted. |
| `docs/archive/android-port-research.md` | 8251 | 0 | Historical research, 0/3 opens; git history is the archive → deleted from the agent-facing tree. |
| `docs/pipeline/*.md` (11 pages + index) | 58,598 | 0 | Rules are encoded in code and the conformance corpus. The one mechanically checkable part (test/case names) produced 48 dead references; the stale lists were removed, then the pages were deleted after the eval showed no correctness gain and a token cost. |
| `tests/conformance/FORMAT.md` | 17,978 | 0 | Case envelope/schema is now executable: `tools/check_agent_text.py` validates the envelope and per-kind required keys; the Rust runner validates kinds and provenance fields. Examples were redundant with the 48 case files. |
| `tests/conformance/TOLERANCES.md` | 4840 | 2683 | Kept, trimmed: numeric defaults and platform substitutions are irreducible judgment that no test encodes. |
| `README.md` | 2999 | 2957 | Human onboarding; kept. One layout line removed. |
| `jpdict-core/FEATURES.md` | 3631 | 3631 | Feature contract; kept (candidate for a future Cargo/manifest check). |
| `jpdict-core/UNIFFI_READINESS.md` | 4108 | 4108 | Design decision record; kept. |
| `native/ppocr_ncnn/README.md` | 4837 | 4837 | Native build/source notes; kept. |
| `tests/conformance/images/recognition/PROVENANCE.md` | 1573 | 1573 | Provenance data; kept, one dead `FORMAT.md` pointer fixed. |

Total for that set: **112,327 → 20,308 bytes (−82%)**. The 48 conformance
cases remain as the executable pipeline specification.

## What became executable

* `tools/check_agent_text.py` (new, CI + pre-commit) fails on:
  dead Markdown links, missing repo paths, out-of-range `path:line` refs,
  missing conformance case ids, dead `## Pinning tests` function names, a
  malformed case envelope, and missing per-kind required keys.
* `jpdict-core/src/conformance.rs` (`every_case_has_a_runner`) now fails a
  case that lacks a non-empty `description`, a `mobile_mirror` key, or an
  object `case` — the envelope fields the prose used to request.
* `jpdict-core/src/blank_gaps.rs` gains
  `the_horizontal_threshold_is_inclusive_at_1_8`, the missing mirror of the
  existing vertical-1.6 boundary test, so the deleted prose's "inclusive at
  both defaults" claim stays pinned.
* `.github/workflows/agent-text.yml` runs the checker on push/PR; the
  pre-commit hook runs it when `python3` is available.
* The stale test-name lists were the biggest source of rot: the checker found
  **48 dead references** on the unmodified tree (deleted test functions,
  `src/viewer.rs:4461` when the file had 2507 lines, missing
  `.scratch/`/`CONTEXT.md`/`map.md` paths). They were removed rather than
  updated; line numbers were stripped from code references because they
  drift.

## Ablation design

Pre-registered in `PRE_REGISTRATION.md` (commit before any score):

* Conditions, same code, only text differs:
  * **A** — original `master` text in full.
  * **B** — domain-only: condensed `AGENTS.md`, pruned `docs/pipeline/`,
    `FORMAT.md`, `TOLERANCES.md`, `README.md`; no `docs/agents/`, archive.
  * **C** — minimal root: short `AGENTS.md` + `README.md`; no `docs/`, no
    conformance format/tolerance docs.
* Task: add `gap-detection-06-threshold-boundaries` with three probes — a
  vertical 1.6× spacing fires, horizontal 1.6× does not, horizontal 1.8×
  fires. Do not edit production code or existing cases.
* 3 fresh replicates per condition, 9 isolated worktrees, model
  `opencode-go/deepseek-v4.1-flash`, fresh `opencode run` sessions.
* Score 0–10: 6 automated probes (file/id, three probe shapes, expectation
  math, suite green, only the new file changed) + 4 blinded judge points
  (`opencode-go/glm-5.4`, tool-less agent, only the candidate JSON attached).
* Prune rule: keep a larger set only if its median beats the smaller by ≥2.0;
  a doc opened 0/3 times and not covered by a check is deleted; ties go to
  the smaller set.

## Scorecard

| condition | automated (median) | judge (median) | total median | total input tokens (median) |
|---|---:|---:|---:|---:|
| A (full) | 6 | 4 | **10** | 34,681 |
| B (domain) | 6 | 4 | **10** | 30,206 |
| C (minimal) | 6 | 4 | **10** | 21,719 |

Per replicate: every one of the nine runs scored 6/6 automated and 4/4
judge. Every candidate used a five-character line with a 20 px median and
last spacings 32/32/36, producing `4@1.6000/32.00`, no gap, and
`4@1.8000/36.00`; all suites passed and only the new case file changed.
The judge's reasons were arithmetic checks, not prose comparisons.

**This is a ceiling effect, not evidence that the docs help.** The task was
solvable from `blank_gaps.rs`, the existing cases, and the harness. With all
conditions tied, the pre-registered tie-break selects the smaller set (C).
The token medians agree: C used ~37% fewer input tokens than A for the same
score, mostly because it made fewer exploratory reads.

## Transcript audit

Sessions were exported as JSON and each `read`/`grep`/`shell` tool input was
resolved against the worktree; failed `sed`/`grep` attempts on absent files
were excluded. Only these were actually opened:

| document | A | B | C |
|---|---:|---:|---:|
| `tests/conformance/FORMAT.md` | 3/3 | 3/3 | absent |
| `tests/conformance/TOLERANCES.md` | 2/3 | 0/3 | absent |
| `docs/pipeline/blank-gaps.md` | 2/3 | 1/3 | absent |
| every other `docs/pipeline/` page | 0/3 | 0/3 | absent |
| `docs/agents/*` | 0/3 | absent | absent |
| `docs/archive/android-port-research.md` | 0/3 | absent | absent |
| `README.md`, `FEATURES.md`, `UNIFFI_READINESS.md`, native README | 0/3 | 0/3 | 0/3 |

The only pipeline page ever opened was `blank-gaps.md`, the one relevant to
the task. That is why the rest were removed: an opt-in page that no run opens
is not earning its maintenance cost, even though this single task cannot
prove it would never be useful for another task.

## Deviations and limits

1. This is one task, not two. The automated rubric saturated at 6/6 for all
   conditions, so the judge carried no discriminating signal. The result
   supports "the minimal set is sufficient for this task", not "docs never
   help".
2. The judge was first run with tools enabled; it explored `/tmp/opencode`
   and saw condition names. That run was discarded. All reported judge scores
   are from a tool-less custom agent (`tools: false`) with only the candidate
   JSON attached.
3. The first C seed accidentally retained `tests/conformance/FORMAT.md`; that
   replicate was discarded and C was re-seeded with every non-root Markdown
   file removed, then all three C runs were redone.
4. The literal pre-registered rule would delete the domain set on a tie.
   I did that: `docs/pipeline/` and `FORMAT.md` are gone. `TOLERANCES.md` was
   kept because its platform-substitution policy is judgment not covered by
   any executable check, and deleting it would violate the rule's own safety
   clause. It was cut to the policy table.
5. There is no CI test workflow for Rust in this repo; the new Python check is
   wired into CI/pre-commit, while the Rust changes were verified locally with
   `cargo test -p jpdict-core every_case_has_a_runner gap_detection_cases`.
6. The ablation's new conformance case was **not** committed: the
   `shared-ocr-sync` workflow requires `tests/conformance/cases/` to be
   byte-identical to the Android repo, and this task forbade touching it. The
   threshold-boundary rule was added as a PC unit test instead.
7. The first automated pass used one shared `CARGO_TARGET_DIR`. The harness
   bakes `CARGO_MANIFEST_DIR` into the test binary, so that binary read cases
   from whichever checkout compiled it, not the replicate under test. All
   nine suites were re-run with a per-worktree target directory; the
   automated scores below are from that corrected run.

## Verification

* `python3 tools/check_agent_text.py` → `agent text: ok`
* `cargo test -p jpdict-core every_case_has_a_runner` and
  `cargo test -p jpdict-core gap_detection_cases` → both pass.
* `cargo test -p jpdict-core the_horizontal_threshold_is_inclusive_at_1_8` →
  passes (the new unit test).
* `cargo fmt --check` still reports pre-existing formatting drift in
  `cap_dump.rs`/`app_settings.rs`; the edited `conformance.rs` block follows
  the surrounding style.
* Known baseline `recognition-01-tategaki-fonts` remains the one failing
  conformance case; it was not re-pinned.
