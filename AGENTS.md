## Agent skills

### Issue tracker

Issues, specs, and triage state live as markdown files under `.scratch/` in this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles, using the default label strings. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one root `CONTEXT.md` plus `docs/adr/`. See `docs/agents/domain.md`.

### Shared OCR backend, assets, Rune UI and pins

`jpdict-core` is the shared Rust implementation of the OCR/dictionary/settings
pipeline and `jpdict-ui` is the shared Rune UI crate (ADR 0002/0003 in the
Android repo). `native/ppocr_ncnn/ppocr_ncnn_core.{h,cpp}`,
`native/kana_size/kana_size_core.{h,cpp}`, the model assets, shared pipeline
data, canonical `fonts/`, the bundled pitch dictionary
(`assets/dictionaries/`), the `assets/licenses/` tree and the Jitendex fixture
are mirrored byte-for-byte from the Android repo. Verify with
`tools/sync_ppocr_core.sh --check /path/to/InstantJPDict`; the
`.githooks/pre-commit` hook and the `shared-ocr-sync` workflow run the same
check, which also verifies the Android conformance cases/images and their
generated `PIN.txt` (the script's `--update` mirrors PC → mobile for those and
mobile → PC for the assets) and checks the shared Rune pin and zero-patch
rule via `tools/check_rune_pin.sh` (PC root and `jpdict-ui/Cargo.toml` vs
Android `rune_overlay/Cargo.toml`). The Android repo is the source of truth for the
native cores and shared assets; this repo is the source of truth for
`jpdict-core`, `jpdict-ui`, the Rune pin, the conformance corpus and the
pipeline docs.

### Pipeline parity (pipeline-sharing/01 + 02)

Pipeline invariant specs live under `docs/pipeline/` (index: `docs/pipeline/README.md`);
the shared conformance corpus (format, tolerances, cases) under
`tests/conformance/`. Maintenance rule: **a parity bug
fix updates the spec and adds a conformance case.** (Closes ticket 01's
AGENTS.md follow-up; see ticket 02.)
