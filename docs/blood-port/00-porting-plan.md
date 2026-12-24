# InstantJPDict on Blood — master porting plan

Status: **plan only** (no implementation started). This directory is the working dossier
for rewriting InstantJPDict (Android + PC) in **Blood** (`github.com/anomalyco/blood`,
pinned `v0.0.22` / release commit `0d07ddcf` at time of writing; installed CLI
`0.0.22 #22a8a91f`; 1373 commits since `v0.0.19`), deleting all Rust/Rune code,
and converging the Android and desktop apps into **one repository**.

> Baseline note: this dossier was first checked against dev commit `b2863773`, which is
> not an ancestor of `v0.0.22` and contains dev-only UI APIs. It is now verified against
> the `v0.0.22` release tag (`/tmp/opencode/blood` checked out detached at `v0.0.22`).
> Dev-only APIs absent from `v0.0.22` were removed from the plan: `Style.scale`/
> `anchor_x`/`anchor_y`/`direction`, `PaintText.scale`, `REQ_BACK_PREVIEW`/`EV_BACK`/
> `BACK_*`, `EV_IME`, `View.describe_heading`, `ui.Direction`/`View.rtl`, and newer
> accessibility-reader parent/scroll fields.

Read alongside:

- [`01-blood-ui-capabilities.md`](01-blood-ui-capabilities.md) — what Blood's native
  `pkg/ui` + `ui.android` + `ui.desktop` actually provide today, and the gaps.
- [`02a-product-behavior-inventory.md`](02a-product-behavior-inventory.md) — every
  user-visible flow/behaviour/default that must be preserved.
- [`02b-rust-modules-data-seams-tests.md`](02b-rust-modules-data-seams-tests.md) —
  Rust/Rune/C++/Kotlin file map, data/assets/licences, platform seams, test inventory.
- [`03a-blood-language-ffi-data-feasibility.md`](03a-blood-language-ffi-data-feasibility.md) and
  [`03b-blood-ui-graphics-android-feasibility.md`](03b-blood-ui-graphics-android-feasibility.md) —
  Blood language/FFI/data and UI/graphics/Android/desktop feasibility for this port.
- [`04-platform-hosts-builds-assets-licences.md`](04-platform-hosts-builds-assets-licences.md) —
  unified-repo build/packaging/assets/licence/verification mechanics.

Baseline being ported (both branches pushed to GitHub before this plan was written):

- `InstantJPDictPC` branch `experiment/rune-unified` @ `b6b0af6` (shared Rust
  `jpdict-core` + `jpdict-ui`, PC host, Rune `8fba5ae`, Rust 1.99.1).
- `InstantJPDict` branch `experiment/rune-overlay` @ `a066ad9` (Android app, UniFFI
  `nav_graph_core` shim, `rune_overlay` JNI host, Kotlin host, vendored `dev.rune.*`,
  C++ PP-OCRv6/kana kernels, assets, conformance runner).

The plan is deliberately **Blood-first, single source of truth**:

> PC and Android become two thin platform shells around **one Blood workspace**.
> Shared Blood packages own OCR orchestration, all geometry/state, SQLite data,
> settings, UI models, widget tree and rendering. Platform code owns only what the
> OS forces to differ: screen capture/overlay windows/IME, camera/SAF/intents,
> desktop windowing/KWin D-Bus/fontconfig, packaging and OS security policy.

---

## 1. Non-negotiable outcomes

1. **All Rust removed.** `jpdict-core`, `jpdict-ui`, `nav_graph_core`, `rune_overlay`,
   PC `src/`, Cargo totalling etc. are replaced by Blood packages plus small C/C++/Java/
   Kotlin host shims where an OS API has no Blood binding. No Rust toolchain/build
   anywhere in the unified repo. (The existing C++ PP-OCRv6 / kana ncnn kernels are not
   Rust and remain behind a narrow C ABI; port their orchestration to Blood.)
2. **One repo.** Android and desktop build, shared assets, tests, docs, CI and release
   tooling live in one repository with one version/identity scheme. No asset mirroring
   between repos, no cross-repo pin bumps, no UniFFI/FFI shim between app halves.
3. **No loss of current functionality.** Every feature in `02a` ships at parity; the
   48-case OCR/detection conformance corpus, data/lookup/gloss/bookmark behaviour,
   overlay interaction contract, Android flows and desktop capture/settings flows all
   remain intact. Fresh dictionary DB / settings schema is allowed (existing code
   already chose no backward compatibility), but semantics/features are preserved.
4. **Shared UI on Blood `pkg/ui`.** The current mobile Rune visual language / theme is
   the single design source for both hosts; Blood `ui`/`ui.kit` primitives and our
   shared Blood UI package replace `jpdict-ui`. Where Blood lacks a primitive the
   port truly needs (e.g. rotated per-glyph labels, multiply blend for the OCR diff
   view, Android service-overlay host), the missing capability is added to Blood (or
   a small pinned extension) rather than forked per platform.
5. **No new Rust fallback.** Transitional releases are cut from the current Rust/Rune
   branches until the Blood app reaches parity; the unified repo does not carry a
   permanent Rust runtime alongside Blood.

---

## 2. Unified repository proposal

**Recommended:** create/repurpose one canonical repo (working name `InstantJPDict`,
or `InstantJPDict` monorepo; `InstantJPDictPC` is retired/archived after migration).
If preserving both histories matters, import `InstantJPDict` and `InstantJPDictPC`
with `git filter-repo` into `apps/android` and `apps/desktop` history subtrees; else
seed the monorepo from the current branches and link old issues/releases. Decide the
exact repo name before Stage 0; the layout below is independent of the name.

```text
<root>/
  workspace.blood / package.blood        # Blood workspace + shared pins (Blood rev, versions)
  packages/
    core/                                # pure Blood: models, geometry, text/ruby/pitch,
                                         #   lookup/deinflection/formatting, nav graph,
                                         #   overlay session, screen-text, copy targets,
                                         #   gamepad, double-tap, image refit, settings
    dict/                                # SQLite schema/queries/import/gloss FTS5/bookmarks/
                                         #   catalog/download-verify/bundled install
    ocr/                                 # OCR orchestration + native C ABI FFI to ncnn kernels
    ui/                                  # theme/tokens, widgets, rich entry cards,
                                         #   lookup/alternatives/neighbours panels, overlay
                                         #   composition, app node/screen views
    app/                                 # shared app/overlay controllers, action/effect
                                         #   contracts, host-service interfaces
  native/
    ppocr_ncnn/ kana_size/               # existing C++ kernels + headers (unchanged maths)
    ncnn/                                 # prebuilt libs / build recipes per platform
  apps/
    android/                             # Blood cdylib package + Java/Kotlin host + Android
                                         #   manifest, Gradle/NDK glue, resources, jniLibs
    desktop/                             # Blood executable + C/Blood Linux/macOS/Windows
                                         #   host shims (KWin D-Bus, portal/dialogs, packaging)
  assets/                                # canonical fonts, OCR models, pitch zip, provenance
    licenses/                            # generated INDEX/notices/texts
  tests/
    conformance/                         # 48-case corpus + images + goldens
    fixtures/                            # dictionary/sample images, UI goldens
  tools/                                 # licence generator, asset provenance/sync, release
  docs/                                  # ADRs, architecture, this plan, porting notes
  .github/workflows/                     # unified CI matrix
```

Key boundary rules:

- `packages/core`, `packages/dict`, `packages/app` are platform-free Blood packages
  (`caps` only for data/clock/fs/net injected as services) and are tested headlessly
  with `blood test`.
- `packages/ui` depends on Blood `pkg/ui`/`ui.tokens` and `core` models; it never
  imports platform I/O, JNI or C.
- `packages/ocr` is the only package with FFI to the ncnn C++ kernels. All
  pre/post-processing/geometry lives in Blood; the FFI boundary carries raw buffers
  and `@repr(C)` structs, no Rust.
- `apps/android` and `apps/desktop` are thin shells over `packages/app`+`packages/ui`.
  Platform differences are explicit host services / layout seams, not duplicated logic.
- Assets are single-sourced in the monorepo; the old `sync_ppocr_core.sh`,
  `check_rune_pin.sh` cross-repo checks and `PIN.txt` workflow disappear (replaced by
  in-repo tests/CI).

---

## 3. Architecture target

### 3.1 Shared Blood packages

| Package | Owns (ported from) | Notes |
|---|---|---|
| `core` | `models`, `util/japanese`, `ruby_style`, `furigana`, `pitch`, `definition_format`, `lookup_core`, `nav_graph`/`nav_graph_index`, `manual_lookup`, `util/{deinflector,component_table,oov_candidates,oov_suggestions,kanji_variants,char_lm,gap_candidates,romaji}`, `overlay_session/**`, `overlay/{image_refit,double_tap,copy_targets,gamepad,glyph}`, `screen_text`, `app_settings` | Pure Blood; all current unit tests ported as `blood test` suites. Keep existing state/action/effect semantics. |
| `dict` | `data/{db,importer,bundled,download,catalog,gloss,bookmarks,models}` | Blood `pkg/bsqlite` (FTS5, transactions, triggers) where it meets current SQL/performance; SHA-256 verification, Yomitan ZIP import (`pkg/zip`/`std.json`), bookmarks/CSV, settings JSON. Preserve current schema/queries or a cleaner schema with identical behaviour (no legacy migration). |
| `ocr` | `ppocr_ncnn`, `ppocr`, `ocr_engine`, `page_ocr`, `ctc_decode`, `char_placement`, `char_boxes`, `merge_boxes`, `gutter_trim`, `rotated_geometry`, `kana_size`, `blank_gaps`, `yomitan_parse` as needed | Blood orchestrates; calls existing C++ `ppocr_ncnn_core`/`kana_size_core` through C ABI; all Box/CTC/reading-order/gap logic ported to Blood. Conformance corpus (48 cases) is the gate. |
| `ui` | `jpdict-ui/{theme,fonts,widgets,glyph,entry,lookup,alternatives,neighbors,overlay,app_ui,action}` | Built on Blood `pkg/ui`, `ui.kit`, `ui.tokens`. Shared mobile-derived theme; rich entry renderer; overlay/panel composition; generic app screen node renderer; explicit seams (`SheetStyle`, `ZoomMode`, pointer vs touch). |
| `app` | PC `ViewerApp`/`frontend`/`settings_window` state; Android `RuneAppModel`/`RuneAppScreens`/`RuneSettingsScreens`/`RuneManualModel`/`OcrOverlayStateController`/`Share` state | Single controllers/models + action enums; hosts translate OS events to actions and execute effects. |

### 3.2 Platform seams (what stays native)

**Android (`apps/android`)**

- `AccessibilityService` lifecycle, `takeScreenshot`, accessibility-node
  reading (`ScreenTextReader` tree walking), `WindowManager` accessibility-overlay
  window; CameraX viewfinder/capture; SAF import/picker; `ACTION_SEND`/`PROCESS_TEXT`
  intents and shortcuts; permissions/feedback/crash report; Android clipboard;
  `HttpURLConnection` (system TLS trust) or Blood HTTP behind a `Downloader` service;
  Android `Bitmap` decode/compose/preview-crop/share-PNG bridge; Android fonts/text
  metrics (Blood `ui.android` JNI uses Android Paint/Typeface; register bundled font
  assets via `ui.android.font`); native text fields via `ui.android.Editor`; touch/
  pinch/insets/Back/key/gamepad events through BloodView (`EV_EDGES`, `EV_PINCH`,
  `EV_TEXT_SCALE`, `REQ_CAPTURE`, `REQ_BACK`).
- Host embeds `ui.android`'s `BloodView` in activities; for the accessibility overlay
  service the `BloodView`/host needs **verification + likely small upstream/patched
  support** for `TYPE_ACCESSIBILITY_OVERLAY`, translucent surface, no-Activity window
  and `WindowInsets`/IME on a Service window. Fallback: thin Java service view wrapper
  around `ui.android` C host with the same Blood shared model. In `v0.0.22`, Back is
  handled by OR-ing `ui.android.REQ_BACK` into `surface.requests` while a layer can
  close (Back arrives as Escape when the manifest sets
  `android:enableOnBackInvokedCallback="false"`, which the current app already does).
  Interactive predictive-back preview (`REQ_BACK_PREVIEW`/`EV_BACK`/`BACK_*`) is not in
  `v0.0.22`; add it upstream only if required. Animated IME/insets on API 30+ arrive
  through `EV_EDGES`; there is no separate `EV_IME` per-sample event in `v0.0.22`.
- UI is one shared Blood `View` layer per surface; Kotlin/Java is limited to service/
  activity glue and OS capability adapters. JNI/C ABI exports from the Blood cdylib
  expose shared data/state helpers needed by Android services (lookup, screen-text
  routing, settings, OCR bridge) — no Rust UniFFI shim.

**Desktop (`apps/desktop`)**

- Blood `ui`/`ui.app` native window (standard or overlay/floating panel), shared
  widgets/screens/controller.
- Linux KWin capture & global shortcut: replace Rust `zbus` with a small C/Blood FFI
  helper for `org.kde.KWin.ScreenShot2` and `org.kde.kglobalaccel` (`--capture`,
  `--setup-capture`, desktop file auth, retries, error messages unchanged). Linux
  desktop file pickers/notifications: Blood `ui.desktop` is currently a stub on Linux
  — implement Linux backend (XDG portal/D-Bus or C shim) or call the shared service via
  a local C host helper; keep macOS/Windows `ui.desktop` path.
- Fonts: register canonical `NotoSansJP`/`NotoSerifJP` files through Blood `Window.font`
  (Linux accepts font file paths via spec with `/`), evaluated against exact wrapping/
  glyph output. Desktop text uses Blood's HarfBuzz/FreeType/CoreText/DirectWrite stack.
- Clipboard: Blood `Window.clipboard_read/write`; images/PNG view via `ui.desktop`
  where available. File drop: Blood `ui` window delegate if supported, else host C
  shim; verify parity with current Rune drop/reload.
- PC Linux accessibility: Blood `ui` Linux currently disables AT-SPI; current Rune/PC
  accessibility parity is minimal on Linux, but verify what Windows/macOS/Linux expose
  and record the gap.

### 3.3 Blood capability gaps to close (from `01`, `03`)

The port must budget time for extending Blood (upstream commit/pin or small pinned
patch) for capabilities the OCR overlay and app require. High-priority items to verify
early in a spike:

1. **Positioned/rotated glyph overlay.** Blood `v0.0.22` has `View.paint_text`
   (positioned `PaintText` with `at`, `color`, `font`, `pin_x/pin_y`, `trim_cap`,
   `shift_x/shift_y`, `fade_y`; no per-mark `scale` field) and `View.canvas`/triangles,
   but not arbitrary per-node rotation or transform (`Style` has no `scale`/anchor
   fields in `v0.0.22`). OCR glyph layer needs per-char boxes, tilt rotation, vertical
   presentation forms, half-width scaling, color, selection highlight, z-order and
   hit-testing over the screenshot. Decide: add rotation/transform (and optional
   scale) to `PaintText`/glyph primitives in Blood, or render the glyph layer via a
   custom GPU pass (small Blood extension); hit-testing remains pure Blood geometry.
2. **OCR diff multiply blend.** Current blue-scan image + pure-red OCR text multiply.
   Blood draws sRGB straight alpha only. Add a multiply-blend paint mode to Blood's
   image/text pipeline (or compute the composite into a CPU RGBA image in Blood/`pkg/image`
   before upload — check cost at 1080×2400/60fps interaction; CPU recomposite only on
   diff toggle/OCR update is acceptable). Same for screenshot/scrim opacity (supported).
3. **Rich text/ruby/pitch/inline flow.** Blood `View.text` is simple wrapped runs, not a
   rich inline text layout. `ui/entry` must build ruby (small reading above base),
   inline flow with kinsoku/ASCII word splitting, example boxes, tables, pitch lines and
   tag chips from Blood layout primitives + `measure_text`; verify baseline/
   vertical metrics, ellipsis/wrap semantics, CJK fonts and performance. If text run
   API is insufficient, extend Blood's text node/runs (preferred) instead of faking
   with hundreds of positioned `paint_text` runs.
4. **Android service overlay + transparency + image limits.** Verify `ui.android`
   BloodView in a `WindowManager` accessibility overlay (surface format/alpha, focus,
   IME, insets via `EV_EDGES`, Back via `REQ_BACK`/Escape). Current Android image store
   keeps ≤1024 images/16 MiB total; full-screen screenshot + diff image can exceed
   16 MiB at high resolutions — tile, release unused images, or extend the store.
   Blood `v0.0.22` Android build target is still **`android-arm64` only** (no
   `android-x86_64` target), and `Ffi` manifests still have only `common`/`macos`/
   `linux`/`windows` Link sections (no `android` section); plan either adds
   x86_64/Android-link support upstream or makes emulator/CI use arm64 devices (verify
   before committing to CI).
5. **Linux desktop integration.** `ui.desktop` Linux is a stub; KWin D-Bus capture/
   global-accel needs a C/Blood helper; Linux window a11y/IME gaps documented in Blood
   must be checked against current PC parity needs.
6. **Blood pre-alpha stability.** Pin a Blood release tag/revision; vendoring/copying
   `pkg/ui` Java Android host classes and `ui_host_abi*.h` is required (current
   README), so keep a pinned Blood source/submodule or scripted sync; monitor upstream
   API changes. `v0.0.22` tightened cross-package `priv` field reads
   (`sealed_field_read`; use public accessors), sealed `bsqlite.ShmMap`, rejects
   hard-linked mutable `bsqlite` sidecars, requires real `Stat.nlink`/`FileId` from
   custom `Fs` layers (use `std.sim.mem_tree_nlink` in simulated trees), rejects
   ambiguous numeric IPv4 in TLS/QUIC/HTTP, adds `pkg/quic` `.Fs` capability and
   `http.HpackError.WorkLimit`, and bumps the cache format to 34. Plan against release
   tags, not dev commits.

---

## 4. Feature-parity map (from `02a`/`02b`)

All of the following are in scope; parity checklist rows are required during final QA:

- **Shared data/query semantics:** SQLite schema/tables/indexes/PRAGMAs, Yomitan ZIP
  import (all banks/index/tags/term_meta, deterministic bank ordering, progress,
  replacement-by-title), bundled pitch install (never clobber user copy), catalog
  download + SHA-256/size verification, gloss FTS5 indexing/ranking (mobile constants),
  lookup (JP→EN: deinflection/redirect BFS/kanji pass/formatting, pitch/ruby/tags/
  examples/tables/citations, bookmark stamping, U+3000 handling, max_len), EN→JP gloss
  search, manual JP/EN lookup/romaji, bookmarks (identity, order, toggle state, CSV
  export), all settings fields/defaults and persistence.
- **Overlay session/UI:** lines/selection/highlights, two-phase lookup cache LRU(24),
  lookup state/error/no-results/loading/no-text, entry cards, alternatives (preview crop,
  candidates/tints, manual IME correction/apply), neighbours strip/column (stable order,
  scroll, long-press copy menu), copy targets/toast/clipboard, bookmarks star,
  diff view (blue scan/red multiply, toggle setting), blank-gap fill and re-rank,
  gravity/panel side (portrait sheet top/bottom, landscape 30% side column + vertical
  neighbours), pan/zoom/pinch/double-tap (persistent drag tracker behavior), back/
  close layers, gamepad navigation/repeat, vertical/tilt/half-width glyph rendering,
  share refit-on-turn vs explicit rotate re-OCR, loading/progress states.
- **Android hosts/flows:** accessibility service enable/denial flow + startup/
  permissions + capture/screenshot timing/gating; CameraX viewfinder/crosshair/capture/
  share handoff; share image decode/EXIF/compose/rotate/refit/export; manual lookup
  (SEND/PROCESS_TEXT, shortcuts); home/settings/catalog/manager/bookmarks/gamepad/debug/
  licences/feedback/crash; shortcuts intent filters; Android identity/signing.
- **PC flows:** KWin ScreenShot2 capture + `--capture`/`--setup-capture` desktop file/
  kglobalaccel shortcut/error handling/retry/cleanup; direct image open/reload/drop;
  viewer interactions + search; launcher/wizard/settings/library/catalog/download/search/
  bookmarks/about+licences; data dirs; CLI flags/help; AppImage packaging/desktop file.
- **Tooling/assets/licensing:** canonical fonts/models/LM/variants/component/catalog/
  pitch/provenance mirrored in one repo; licence index/notices incl. Blood MIT, assets,
  fonts and C/Java deps (Rune removed); conformance corpus and licence tests in CI.

---

## 5. Staged porting work packages

Strategy: **parallel clean-room port behind the existing apps**, with vertical slices
early to de-risk Blood UI/FFI. The old Rust/Rune branches remain shippable until each
slice is proven. Every stage has objective exit criteria; no stage deletes Rust data/
behaviour until its Blood replacement has parity tests.

### Stage 0 — Unified repo, toolchain, CI skeleton

- Create unified repo/layout; import histories or seed from current branches; retire
  cross-repo sync; pin Blood release tag (`v0.0.22`)/toolchain + `workspace.blood`; add
  licence generator (Blood + C/C++/Java deps + assets) and CI matrix (Linux headless
  first).
- Move canonical assets/fonts/ncnn kernels/prebuilt libs/conformance corpus into the
  repo; remove Rune/Rust licence entries; verify 16 KB alignment checks.
- **Exit:** `blood check`/`blood test` skeleton runs; assets/licence index checks pass;
  a hello-world Blood UI builds headlessly and desktop; Android `cdylib` builds with
  NDK (spike, no app yet).

### Stage 1 — Blood core/data/dictionary vertical slice (no UI)

- Port `jpdict-core` pure modules to `packages/core` and data layer to `packages/dict`
  (start with `pkg/bsqlite` FTS5 evaluation; `v0.0.22` seals `ShmMap` and requires real
  `Stat.nlink`/`FileId` from custom `Fs` layers for mutable opens, so provide them in
  test/simulated trees via `std.sim.mem_tree_nlink`; fallback option: narrow C SQLite
  shim only if a required SQL feature/performance fails). Port all unit tests; port
  settings JSON/schema; bookmarks/CSV; lookup/manual/gloss/format tests.
- Run a headless CLI/probe that loads a Yomitan zip, creates DB, performs lookups and
  gloss search, prints formatted result/JSON; compare against current Rust fixtures.
- **Exit:** core+dict tests green; lookup/import/gloss/bookmark conformance fixtures
  match; performance baseline measured (import time, lookup latency).

### Stage 2 — OCR pipeline to Blood + conformance gate

- Wrap native C++ kernels with a C ABI interface callable via Blood FFI; link prebuilt
  ncnn/libomp/libc++_shared on Android and existing desktop ncnn build.
- Port `ocr` orchestration, pre/post-processing, CTC/char-placement/boxes/gutter/merge/
  rotated geometry/reading order/kana/gap logic to Blood; implement SHA-256 + download/
  catalog verify via Blood/host service; port ScreenTextPlan/route pure layout.
- **Exit:** all 48 conformance cases pass in Blood harness on host (and device inference
  smoke on Android); OCR latency within agreed budget; full conformance suite in CI.

### Stage 3 — Shared Blood UI foundation + rich entry cards

- Build `packages/ui` on Blood `pkg/ui`: mobile-derived tokens/theme (dark/light,
  overlay dark), widgets (`ui.kit` + custom chips/cards/buttons/sliders/dialogs/fields/
  progress/toast), fonts (canonical sans/serif registration + face switch), rich entry
  card renderer (ruby/pitch/tags/senses/examples/tables/citations/deinflection/
  bookmark/copy), lookup/alternatives/neighbours panels and app node/screen views.
- Use Blood headless `FakeShell`/`Window.headless` + screenshot/`image.diff` golden
  tests; port PC/Android UI snapshots and entry layout tests; implement required Blood
  text/rich inline/ruby capability; verify CJK wrapping and no overflow.
- **Exit:** lookup cards, alternatives, neighbours, settings/list screens render from
  shared models on headless + desktop; screenshot diffs vs current Rune visuals accepted;
  font/language coverage verified.

### Stage 4 — Overlay session + overlay UI in Blood

- Port `OverlaySession` state machine and all parity helpers with tests (LRU cache,
  lookup prepare/apply effects, alternatives/blank/OOV/variants, nav graph, gravity,
  copy targets, gamepad, double-tap, refit, screen text, drag tracker); build shared
  overlay view composition (image/scrim, per-char glyph layer, panels, neighbours,
  status/toast, diff toggle/back).
- Implement required Blood rendering extensions (rotated glyphs, diff multiply or
  CPU composite, rich cards in panel); verify touch/mouse interactions, landscape 30%
  side column, portrait sheet, IME/manual correction, drag/pan/zoom behavior.
- **Exit:** headless + desktop overlay parity checks; interaction tests for session/
  panel/glyph hit testing; visual goldens for portrait/landscape/diff/alternatives.

### Stage 5 — Shared app controllers/screens

- Port `ViewerApp`, home/settings/catalog/manager/bookmarks/gamepad/debug/licenses/
  manual lookup/share controllers to `packages/app` as Blood state + actions + effects;
  keep OS capabilities behind service interfaces (`Clipboard`, `FileDialog`,
  `Downloader`, `Screenshot`, `ImageDecode`, `PreviewCrop`, `PlatformFs`, etc.).
- Port all app screen builders to shared Blood views; strings/settings/defaults exact;
  add app UI tests and manual/EN-JP tests.
- **Exit:** shared app runs headless end-to-end (mock host): catalog/import/gloss/
  bookmarks/settings/manual search/lookup overlays all pass parity tests.

### Stage 6 — Android host integration (BloodView + Kotlin/Java shell)

- Build Android `BloodView` host activities for home/manual/share/camera-result and
  accessibility-service overlay; verify/adapt `BloodView` for service overlay,
  transparency, insets/IME (`EV_EDGES`; no `EV_IME` in `v0.0.22`), Back
  (`REQ_BACK`/Escape with `enableOnBackInvokedCallback=false`; interactive preview is
  dev-only), screen reader tree; implement platform capability adapters
  (screenshot/takeScreenshot, CameraX, SAF, intents, clipboard, FileProvider,
  feedback/crash, permissions); wire Blood cdylib JNI/C ABI exports for Android
  services; fonts via `ui.android.font`; native fields via `ui.android.Editor`; rebuild
  assets/licence index; sign APK.
- **Exit:** all Android flows from `02a` work on device/emulator: accessibility overlay
  (landscape/portrait/diff/lookup/alternatives/manual/neighbours/gamepad/double-tap/
  copy/bookmark), camera capture, share rotate/refit/re-OCR, manual SEND/PROCESS_TEXT,
  home/settings/catalog/manager/bookmarks/debug/licenses, startup/error flows; JVM/
  instrumented tests ported; release APK builds; 16 KB alignment.

### Stage 7 — Desktop host integration (Blood native + Linux C shims)

- Build desktop app on Blood `ui.app`/`ui.Window` + shared `packages/ui`/`app`;
  implement Linux C shims for KWin ScreenShot2/kglobalaccel/desktop auth and any needed
  portal/file-dialog/clipboard/image-drop pieces (macOS/Windows use Blood hosts;
  `ui.desktop` where supported); fonts via `Window.font` canonical files; preserve CLI
  flags (`--capture`, `--setup-capture`, image paths), launcher/wizard/settings viewer,
  AppImage packaging/desktop files/signing.
- **Exit:** desktop full flow on KDE/Linux matches current viewer/launcher/settings/
  capture/shortcut; headless snapshot goldens; packaging/AppImage sanity; performance
  (startup/OCR/frame time) within budget.

### Stage 8 — Parity verification, cutover, cleanup

- Run full feature-parity matrix (Android + desktop), full conformance corpus,
  licence/index verification, asset provenance, performance benchmarks, accessibility
  smoke; manual device runs on representative Android + KDE; test fresh install, data
  wipe, settings reset, first-run bundled dictionary, offline/download failure paths.
- Tag the Blood release from the unified repo; archive old repos/branches; remove all
  Rust/Rune/Cargo/UniFFI/Rune vendoring/licence code and obsolete sync tools; update
  README/AGENTS/ADRs to Blood architecture.
- **Exit:** parity sign-off checklist complete; no Rust files/build steps in unified
  repo; release artifacts (Android APK, desktop package) produced from one CI run.

---

## 6. Verification and quality gates

- **Unit/core:** `blood test` on all shared packages; port every meaningful current Rust/
  Kotlin test category (core 542, UI 52, `nav_graph_core` 289, `rune_overlay` 5, Android
  JVM 722 — not all one-to-one, but every behaviour covered); tests mirror fixtures.
- **Conformance corpus:** 48 cases + images as single in-repo source; run OCR pipeline in
  Blood headless harness on Linux + Android device/emulator; require zero regression
  from current PC/mobile baselines; keep deterministic tolerances.
- **UI goldens:** Blood headless `Window.headless`/`FakeShell` + `Window.screenshot`/
  `image.diff` against checked-in goldens for: entry cards (ruby/pitch/tags/examples/
  tables), overlay portrait/landscape/diff/alternatives/neighbours/manual field,
  lookup loading/empty/error/no-results, app home/settings/catalog/manager/bookmarks/
  gamepad/debug/licenses/manual lookup; light/dark where applicable.
- **Platform integration:** Android emulator/device matrix (arm64 physical/emulator;
  x86_64 only if Blood target added), JVM/instrumented tests for Kotlin bridges;
  desktop KDE Wayland/X11 smoke (capture, shortcut, viewer, settings, dialogs, drop,
  clipboard) + macOS/Windows build sanity if supported.
- **Performance:** OCR latency per page (compare current Android/PC), lookup/DB import/
  gloss search timings, UI frame time/memory (Blood `@budget`, headless `profile`),
  app startup, diff-view toggle cost. Set explicit thresholds before cutover.
- **Licence/provenance:** generated licence index covers Blood (MIT), assets/fonts/OFL,
  dictionary data, C/C++ ncnn/OpenMP/libc++, Java/Kotlin deps; no stale Rune entries;
  provenance hashes for models/fonts/pitch/corpus.
- **Blood `v0.0.22` compatibility:** keep packages free of cross-package `priv` field
  reads (`sealed_field_read`); custom/simulated `Fs` layers report `nlink` and file IDs
  (`std.sim.mem_tree_nlink`); handle `http.HpackError.WorkLimit` if Blood HTTP is used;
  grant `.Fs` to any `pkg/quic` consumer; expect cache invalidation on compiler bumps
  (`CACHE_FORMAT` 34, `SIG_HASH_DOMAIN` `b2.sig.v16`).

---

## 7. Risks and open questions

| Risk | Impact | Mitigation / decision needed |
|---|---|---|
| Blood is pre-alpha and API-churning | Rework | Pin exact Blood release tag/store (`v0.0.22`); keep vendored UI Java headers synced by script; schedule upgrade bake-ins; upstream gaps early via spikes. |
| Blood release tags and dev branch diverge | Plan drift / dev-only APIs | Pin release tag `v0.0.22` (dev `b2863773` has 135 extra commits and lacks 13 release-hardening commits); re-verify docs against the tag; adopt dev-only APIs only after upstream release/backport. |
| Blood Android only `android-arm64` | No x86_64 emulator CI | Confirm target support; add upstream `android-x86_64` or use arm64 emulator/devices; do Stage 0 spike before committing CI. |
| Blood `Ffi.Link.c_sources` compiles C/ObjC, not C++ | Existing ncnn/kana C++ cores cannot be listed directly | Prebuild C++ cores with CMake/NDK/clang++ per platform and link the resulting static libs from Blood (or wrap in a C ABI object compiled externally). |
| Blood UI lacks rotated glyphs / multiply blend / rich text | Overlay/diff/entry parity | Budget upstream Blood UI extensions or a narrow custom GPU/host layer; validate with screenshot/glyph spike in Stage 0/3/4. |
| Android accessibility overlay host via BloodView | Core feature | Prototype `TYPE_ACCESSIBILITY_OVERLAY` + translucent/focus/IME/insets in Stage 0; fallback custom Java/C host around `ui.android` with same shared model. |
| `ui.android` image store 16 MiB/1024 | High-res screenshot+diff | Tile/release images; extend store if needed; verify 1440p device sizes. |
| Blood `pkg/bsqlite` FTS5/SQL limitations | Dictionary/gloss behaviour | Validate all current SQL/triggers/ranking in Stage 1; implement ranking in Blood or C shim only if needed. |
| Blood Linux `ui.desktop` stub / a11y disabled / IME limits | PC parity | Implement Linux desktop shims (portal/D-Bus) and verify a11y expectations; document platform-specific parity limits explicitly. |
| HTTP/TLS in Blood (`pkg/tls` unaudited; `v0.0.22` rejects ambiguous numeric IPv4; `pkg/quic` needs `.Fs` grant; `http.HpackError.WorkLimit`) | Catalog download | Prefer platform downloader services (Android system TLS; desktop C/libcurl or Blood HTTP evaluated) + shared SHA-256 verification. |
| Performance of Blood ports of OCR pre/post and layout | Latency regressions | Benchmark early; zero-copy FFI buffers; retain C++ kernels for tensor inference only; profile and optimise hot loops. |
| Scope size (two apps, ~50k+ LOC Rust) | Schedule | Vertical slices & parallel workstreams; keep current apps shippable; automate parity tests before deleting any Rust. |
| Unified repo name/history/licence/release identity | Logistics | Maintainer decision: new repo name vs repurpose `InstantJPDict`; history import strategy; preserve signing keys/identities. |

**Decisions needed from maintainer before Stage 0:**

1. Unified repo name/owner and whether to import both git histories or start a fresh
   repo; what happens to old repos (archive/read-only vs redirect).
2. Whether to allow small upstream Blood changes (preferred) or fork Blood UI/host code
   in-repo (pinned vendored files) for missing primitives.
3. Support matrix targets: Android arm64-only vs adding x86_64 emulator; Linux-only PC
   vs also macOS/Windows builds at first Blood release.
4. Whether to preserve current DB/settings formats during the port or allow a fresh
   schema (current apps already allow fresh schema; preserving the schema eases
   fixture/replay testing).
5. Acceptance thresholds for OCR latency/UI frame time/startup/package size.
6. Project licence metadata mismatch to resolve: Android metadata says `AGPL-3.0-only`
   while PC metadata says `AGPL-3.0-or-later`; pick one for the unified repo.
7. Whether `android-arm64`-only Blood support is acceptable for CI/release while an
   upstream `android-x86_64` target is added (emulator support), and which desktop OSes
   are in the first Blood release scope.
