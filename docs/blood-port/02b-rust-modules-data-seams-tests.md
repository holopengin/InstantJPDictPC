# 02b — Rust/Rune modules, data, seams and tests (porting inventory)

> Scope: technical inventory of the implementation to be replaced by Blood.
> PC: `InstantJPDictPC` @ `b6b0af6` (branch `plan/blood-port`); mobile: `experiment/rune-overlay` @ `a066ad9` (worktree `/tmp/opencode/ijp-rune-overlay`). All facts below are read-only snapshots; paths relative to each repo root unless noted.

## 0. Scale and crate boundaries

Reference docs already in-tree: `docs/pipeline/README.md` indexes invariant specs (`rotated-geometry.md`, `furigana.md`, `blank-gaps.md`, `glyph-sizing.md`, `kana-correction.md`, `ctc-decode.md`, `char-placement.md`, `reading-order.md`, `dictionary.md`, `deinflection.md`, `normalize.md`); `jpdict-core/FEATURES.md` (feature/module table; Cargo.toml is authoritative for `download`), `jpdict-core/UNIFFI_READINESS.md` (binding boundary); `tests/conformance/{FORMAT,TOLERANCES}.md`; mobile `docs/licenses.md` (licence pipeline), `docs/dictionary-catalog.md`, `docs/ncnn-conversion.md`.

| Component | Path | LOC (Rust/C++) | Role |
|---|---|---:|---|
| `jpdict-core` | `jpdict-core/src/**` | 37,672 | UI-free OCR + dictionary/overlay-session pipeline; no Rune/KWin/winit |
| `jpdict-ui` | `jpdict-ui/src/**` | 7,058 | Shared Rune UI crate (models, theme, geometry, `El` builders) |
| PC binary | `src/**` | 6,211 | Desktop host: capture, viewer, settings, frontend, CLI |
| PC native C++ | `native/**` | 973 | Shared PP-OCRv6 + kana-size ncnn cores and PC C-ABI shells |
| PC tests | `tests/*.rs` | 50 | Font asset resolution + vertical-glyph probe |
| Mobile `nav_graph_core` | `nav_graph_core/src/**` | 15,772 | UniFFI shim over `jpdict_core` (cdylib `libnav_graph_core.so`) |
| Mobile `rune_overlay` | `rune_overlay/src/lib.rs` | 1,679 | JNI adapter hosting shared `jpdict_ui` Rune views |
| Android Kotlin | `app/src/main/java/**` | 46,785 (101 files; 20,079 generated binding) | Platform host, Activities/Services, facades over core |

Crate dependency direction: `jpdict-core` (no Rune); `jpdict-ui` depends on `jpdict-core` (no default features) + pinned Rune; PC binary depends on both; mobile `nav_graph_core` depends on `jpdict-core` (git rev `b6b0af6`) with `db` (and `native+db` on Android); mobile `rune_overlay` depends on `jpdict-ui` + `jpdict-core --no-default-features` + the same Rune rev.

## 1. `jpdict-core` (PC, UI-free Rust core)

Boundary documented in `jpdict-core/src/lib.rs:1-42`; module table in `jpdict-core/FEATURES.md` (note: `FEATURES.md` lists default `native,db`; the authoritative `jpdict-core/Cargo.toml` is `default = ["native", "db", "download"]`). Threading: `OcrEngine` is `Send` not `Sync`, recognition fans out on worker threads; `DictionaryDatabase` is `Send + Sync`; legacy `OcrOverlayState` is `!Send` desktop-only, pure `lookup` free functions are `Send` and binding-friendly.

### 1.1 OCR pipeline (native + pure stages)

| Module | LOC | Responsibilities |
|---|---:|---|
| `ppocr_ncnn.rs` | 239 | Safe Rust handles over C ABI (`DetNet`, `RecNet`), loads `.param`/`.bin`; `native` only |
| `ppocr.rs` | 1,258 | PP-OCRv6 detection preprocess + recognition (dynamic width, 270° portrait rotate, 48×W, mult-of-8 pad, normalise, lengthwise squish, batch inference); calls `ctc_decode` |
| `ocr_engine.rs` | 2,747 | `OcrEngine::new/detect/detect_lines/recognize_boxes_*` (`:158`, `:789`, `:1250`); detection letterbox/resize (`fast_image_resize`), post-processing, reading-order sort, workers |
| `page_ocr.rs` | 290 | One-call `PageOcr::recognize` (`:154`) → detect + recognise + kana-correct + char placement for mobile FFI |
| `ctc_decode.rs` | 880 | Pure CTC decode: class remap, vocab, top-15 ordering, blank/repeat/space collapse, fractional peak interpolation (`peak_offset` in `char_boxes`), raw alternatives |
| `gutter_trim.rs` | 302 | Pure ruby-gutter trim from luminance buffer |
| `merge_boxes.rs` | 208 | Straight-box overlap merge (`merge_boxes`/`should_merge`) |
| `kana_size.rs` | 1,097 | #44 small/large kana correction: window encoder, ε policy, `KanaSizeNet` C-ABI handle (`native` only for model), self-check vectors |

### 1.2 Geometry, reading order and navigation

- `models.rs` (1,128): `BoundingBox`/`RotatedBox` geometry + free functions `fit_quad`, `filter_enclosing_blobs` (`:77-430`); results `DetectionResult`, `LineResult` (`:448`), `DetectedAnnotation`; UI models `NeighborLine`, `AlternativeChar`, `AlternativesUiState`, `Gravity`, `GamepadAction`, `DefinitionNode`, `FormattedEntry` (`:431-834`); `DetParam`.
- `char_boxes.rs` (1,828): pure legacy per-character box chain (`compute_char_boxes*` `:573-1020`), punctuation cell placement, re-decode walk (`re_decode_raw_alternatives` `:1227`), reading-order `sort_order` (`:1297`), ink snapping evidence.
- `char_placement.rs` (2,192): CAP (CTC-anchored placement) port of Python reference; `Options`, ink evidence/profile, `place*` (`:1214-1400`).
- `nav_graph.rs` (1,649): D-pad cardinal graph `NavGraph::build` (`:35`) + `navigate`; Phase 1–3 greedy assignment, connectivity regularization, fallback ring; differential oracle in tests. `nav_graph_index.rs` (610) exact spatial candidate index (O(n log n)-style avoidance of O(n²) materialisation).
- `gutter_trim`, `furigana`, `blank_gaps`, `ruby_style` also host reading/ruby rules.

### 1.3 Blank gaps, kana size, furigana/ruby, pitch

- `blank_gaps.rs` (1,532): spacing-ratio blank detector (`GapDetector`), per-orientation thresholds, three geometry sources, timestep walk; `GapPlan`, `materialise_gap_plan`, `apply_blank_gaps`, placeholder insertion & lookup candidates.
- `furigana.rs` (243): raw-vs-unclipped ruby geometry rules (`is_ruby_vertical/horizontal`, `filter_furigana`).
- `ruby_style.rs` (55): body mini-ruby vs term display colour/style data.
- `util/pitch.rs` (132): parse pitch payloads by shape (`reading` + `pitches`), mora/contour helpers.

### 1.4 OOV / char-LM / kanji variants / component table

- `util/char_lm.rs` (276): char n-gram LM (`assets/lm/char_lm.bin` "CLM1" format), prefix search/backoff ranking.
- `util/component_table.rs` (346): KRADFILE component table both directions (`assets/components/krad_components.txt`).
- `util/kanji_variants.rs` (280): variant→canonical table (`assets/variants/kanji_variants.txt`, Unihan+JMdict), fold cycle exclusion.
- `util/oov_candidates.rs` (360) / `oov_suggestions.rs` (246) / `gap_candidates.rs` (207): component-derived OOV candidates, IDF-mass suggestions, gap offerable pool/fallback.
- `util/japanese.rs` (1,635): normalization, kana conversion, variant fold, vertical punctuation, furigana aligner, measured-variant helpers.
- `util/romaji.rs` (295): Hepburn-style romaji→kana for manual lookup.
- `util/deinflector.rs` (220): loads `assets/deinflect.json`, `deinflect` chains with reason labels.

### 1.5 Lookup, deinflection, formatting, manual lookup

- `lookup_core.rs` (844): pure pipeline over rows: query prep, window/word expansion (`following_text`, `expand_max_len`), grouping, `process_results`, `format_dictionary_results`/`_json` (`:243-687`).
- `lookup.rs` (810, `db`): DB-bound chain `lookup_term`, `lookup_term_with_kanji`, `lookup_text`, `lookup_japanese_text`, `search_definitions`, `lookup_definition_text` (`:25-404`); redirect BFS, kanji second pass, bookmark stamping, gloss search.
- `definition_format.rs` (1,091): pure Yomitan/Jitendex structured content parse (`parse_definition`, sense/glossary split, redirect extraction, plain text); `yomitan_parse.rs` (487) pure bank classification + term/kanji/meta/tag bank parsing.
- `manual_lookup.rs` (104): manual query scope/primary query/katakana fallbacks; input 20-char window rules.
- `overlay_state.rs` (1,667, `db`): legacy desktop `OcrOverlayState` (DB-bound lookup/format; confined to UI thread; superseded by `overlay_session` + host effects).

### 1.6 Overlay state machine and helpers

- `overlay_session/mod.rs` (1,641): shared `OverlaySession` (`:55`) — lines/geometry, global active char stream, cursor/selection/highlights, panels (`Panel::Closed/Lookup/Alternatives`), manual row, LRU(24) lookup cache (`LookupCache`), two-phase `prepare_lookup`/`apply_lookup`/`lookup_failed`, bookmark toggle, copy targets, lazy nav graph, gravity/insets, `refit`, `view_snapshot`/`_json`. Public mutations return `Vec<Effect>` (`CloseOverlay`, `RequestLookup`, `RequestPreview`, `Clipboard`, `Toast`, `PersistBookmark`).
- `overlay_session/types.rs` (523): serde camelCase snapshot/plan/effect/camera/cursor types; `overlay_session/tests.rs` (1,137, 29 tests).
- `overlay/*.rs` pure helpers: `image_refit.rs` (530; placement/refit/rotation/EXIF), `double_tap.rs` (146), `copy_targets.rs` (296), `gamepad.rs` (255; key→action, repeat, axis swap), `glyph.rs` (344; sizing/hit/vertical forms/chip text).
- `screen_text.rs` (1,784): #106 routing, char boxes, ink profile/runs/scales, route `ScreenTextRoute`, node char-box layout.
- `overlay_font.rs` (254): `FontFace` sans/serif + path resolution/copy chain.

### 1.7 Dictionary data layer (`db` / `download`)

- `data/db.rs` (1,003): `SCHEMA_VERSION = 1` at `:24`; fresh-schema `SCHEMA_SQL` at `:29-123`; `DictionaryDatabase` (`Arc<Mutex<Connection>>`), CRUD for dicts/entries/tags/gloss/bookmarks, FTS query (`find_by_definition_fts`), gloss backfill helpers; opening wrong `user_version` drops and recreates DB.
- Schema: `dictionary_meta` (id,name,priority,enabled,built_in,catalog_id,gloss_indexed); `dictionary` (kanji,reading,definitions,rules,popularity,dictionary_id,onyomi,kunyomi,jlpt + indexes); `dictionary_tag`; `dictionary_gloss` + `dictionary_gloss_fts` FTS5 (`unicode61`) with AI/AD/AU triggers; `bookmark` with unique `(kanji,reading,dictionary_name)`.
- `data/gloss.rs` (598): English→Japanese gloss normalisation/rank + index backfill/rebuild, `search_definitions`.
- `data/importer.rs` (457): Yomitan ZIP importer (`import_zip_with`, progress callback, title replacement) using `yomitan_parse`.
- `data/bundled.rs` (302): bundled pitch dictionary first-run install (`ensure_bundled_dictionaries`, `spawn_bundled_install`) from `assets/dictionaries/kanjium_pitch_accents.zip`.
- `data/catalog.rs` (367): embedded `assets/catalog/dictionaries.json` catalog parse, family/installed matching.
- `data/download.rs` (204): verified download (`download_verified`, `verify_file`, `write_verified`: size + SHA-256 before DB).
- `data/bookmarks.rs` (526): bookmark identity/sort/CSV export, unique key `(kanji,reading,dictionary_name)`.
- `data/models.rs` (83): DB row structs; `app_settings.rs` (461): shared flat `settings.json` schema, `#[serde(default)]`, load/save atomic; fields see §4.1.

### 1.8 Features, native C++, build script

- `jpdict-core/Cargo.toml`: features `default = ["native","db","download"]`; `native = image + imageproc + fast_image_resize`; `db = rusqlite(bundled) + zip(deflate) + sha2`; `download = db + ureq(tls)`. `ttf-parser` and `serde/serde_json/lazy_static` unconditional. No feature gates on pure algorithm modules.
- `native/ppocr_ncnn/ppocr_ncnn_core.{h,cpp}` (130+474 lines) shared byte-for-byte with Android; `ppocr_ncnn_capi.{h,cpp}` (43+83) is PC-only C ABI shell. `native/kana_size/kana_size_core.{h,cpp}` (42+116) shared; `kana_size_capi.{h,cpp}` (36+49) PC-only.
- `jpdict-core/build.rs`: returns immediately if `native` off. Compiles C++17 cores with `cc`; expects pinned ncnn fork at `$NCNN_PC_DIR` or `third_party/ncnn-pc/install` (`lib/libncnn.a`), links static `ncnn` + `-fopenmp`; on Android adds `dylib=omp`. Copies `assets/` → `target/{profile}/assets` and `fonts/` → `target/{profile}/fonts`. Root `build.rs` only adds final `-fopenmp` link arg.
- `third_party/ncnn-pc/` (197 MB) is built by `tools/build_ncnn_pc.sh` from pinned `holopengin/ncnn` fork commit (static CPU library + headers).
- `jpdict-core/examples/cap_dump.rs` (gate `native`): CAP conformance corpus dumper.

### 1.9 Settings model (`app_settings.rs:17-197`)

`SETTINGS_FILE = "settings.json"` stored in platform data dir next to DB (`filesDir/settings.json` Android; PC `ProjectDirs` data dir). `AppSettings` fields/defaults: `overlay_font=FontFace::Sans`, `furigana_filter=false`, `furigana_filter_camera=false`, `pitch_accent=false`, `first_run_complete=false`, `show_overlay_diff_button=false`, `double_tap_zoom=false`, `blank_gaps=true`, `overlay_screenshot_alpha=0.7`, `screen_text_mode="ocr"` (`ocr|auto|nodes`), `manual_lookup_mode="jp_to_en"` (`jp_to_en|en_to_jp`), nested `OcrTuning` (`det_thresh=.25`, `det_unclip=.70`, `x_overlap=.40`, `rec_squish=.5`, `det_rotated=true`, `box_placement_cap=true`, `det_long_side=960`, `crosshair_gap=.02`) and `GamepadSettings` (`layout_swap=false`, `global_shortcut_enabled=false`, `delay_ms=500`, `rate_hz=20`, `repeat_interval_ms=max(16,1000/rate)`). Unknown keys ignored; bad file falls back to defaults with warning.

### 1.10 Conformance harness

- `conformance.rs` (1,356, test-only, requires `native+db`) runs `tests/conformance/cases/*.json`; 15 `#[test]` entry points selected by `kind`, plus `every_case_has_a_runner` orphan/kind guard. Helpers resolve `../tests`, `assets/`, `fonts/`, `test_images/`.
- `tests/conformance/FORMAT.md` / `TOLERANCES.md` define envelope (`id`, `kind`, `description`, `mobile_mirror`, `tolerances`, `case`) and accepted platform substitutions; corpus details in §4.3.

## 2. `jpdict-ui` and PC binary

### 2.1 Shared Rune UI modules (`jpdict-ui/src/**`)

- `lib.rs:1-28`: re-exports pinned `rune`, shared modules; no platform I/O, DB, network, clipboard or persistence.
- `action.rs` (170): `ActionSink<T>`, `ActionQueue<T>`, `OverlayAction`, `AppAction`.
- `theme.rs` (329): app theme via Rune OKLCH tokens (`app_theme`, accents), dark overlay palette (`overlay_theme`, OCR `#FF7777`, screen/tree `#FFA500`, highlight `#FFFF00`, diff `#FF0000`), `SheetStyle`, `Orientation`, `InputKind`, tag colors, typography/body font.
- `fonts.rs` (81): `include_bytes!` canonical `fonts/NotoSansJP-Regular.ttf` / `NotoSerifJP-Regular.ttf`; exports `SANS_FONT`/`SERIF_FONT`/`FONTS`, `font_bytes`, `family_name`, `families_for`, `asset_name`; hosts wire these into `AppSpec::fonts`/`families`.
- `widgets.rs` (573): primitives — title/body/secondary text, buttons, tag chips, panel header, switch, radio, slider, etc., all token-driven.
- `glyph.rs` (1,226): glyph geometry/hit testing, `GlyphLine`, `GlyphQuad`, `GlyphLayerModel`, `CameraState`, `ZoomMode`, `GlyphFitMode`, `DragTracker`, `blue_scan`, `diff_pixels`, `glyph_layer`.
- `entry.rs` (1,337): `UiEntry`/`UiNode`/`UiSense`/`UiExample`/`UiReadingGroup` (`:33-263`), conversion from `FormattedEntry`, inline flow/kinsoku wrap, tables, ruby/pitch/citations, `entry_view`/`entry_card`.
- `lookup.rs` (563): lookup sheet/panel states, header/loading/copy/close/body, `SheetStyle` seam.
- `alternatives.rs` (491): candidate grid + preview column + inline manual input, source tinting, candidate navigation math.
- `neighbors.rs` (367): horizontal strip / vertical desktop column, layout/scroll helpers.
- `app_ui.rs` (909): generic node-tree renderer `AppUiModel`/`AppNode`/`AppUiEnv`, `app_view`, manual query field; host actions via `ActionSink<AppAction>`.
- `overlay.rs` (984): overlay composition `overlay_view`, `OverlayModel`, `OverlayResources`, `OverlayLayout` (mobile bottom/top sheet vs desktop side column, touch/pointer seams, insets, sheet/toast placement).

### 2.2 PC binary modules (`src/*.rs`)

- `main.rs` (1,084): CLI dispatch (`--capture`, `--setup-capture`, image paths, `--headless`, tuning/test flags), JXL-aware `open_image`, data/asset dir resolution, bootstrap DB + bundled install; viewer vs frontend; headless batch; OCR worker thread orchestration.
- `capture.rs` (748): KDE Wayland active-window capture via D-Bus `org.kde.KWin.ScreenShot2` (`CaptureActiveWindow`) with pipe fd; writes desktop file authorizing ScreenShot2; registers global shortcut through `org.kde.kglobalaccel` (`/kglobalaccel`), shortcut setup/status/instructions; captures saved under `$XDG_RUNTIME_DIR/instantjpdict/captures`.
- `frontend.rs` (452): Rune launcher/menu, first-run wizard gating, licences/notices view, file drop/picker handoff; `cargo run` with no args opens this.
- `viewer.rs` (2,010): `OcrViewer` + `ViewerApp`; host glue over `OverlaySession` and `jpdict_ui::overlay_view`: OCR worker channel, image load/reload, camera/zoom/pointer/double-tap, clipboard/copy menu, bookmark persistence, diff view, detective tuning HUD, keyboard→gamepad mapping, side-column layout seam.
- `settings_window.rs` (1,917): Rune settings/manager screen: dictionary import/install/priority/enable, catalog downloads, bookmarks, OCR tuning, font/settings rows, gloss rebuild, capture shortcut setup, progress + errors; `SettingsMessage` handling.
- `tests/font_assets.rs`: resolution prefers selected bundled sans/serif. `tests/test_vertical.rs`: fontdue vertical glyph smoke probe.

### 2.3 PC build and packaging

- `cargo build --release` / `cargo run [image]` / `cargo test --workspace` (README). Release binary links OpenMP (`build.rs`).
- `packaging/build_appimage.sh`: builds pinned `appimagetool` (version + SHA-256), runs `build_ncnn_pc.sh` if needed, `cargo build --release`, assembles AppDir with binary + `assets/` + `fonts/`, stable path copy/launcher under `~/.local/share/instantjpdict/bin` (for KWin auth + shortcut), `packaging/instantjpdict.desktop`, `packaging/icon.png`; no bundled libs/loader.
- `NOTICES.md` + `assets/licenses/INDEX.txt` (shared index; Rust crate section lists crates) + `assets/licenses/notices/*` + `texts/*`; frontend shows NOTICES and bundled licence index.

## 3. Mobile Rust and Android host

### 3.1 `nav_graph_core` UniFFI surface (`nav_graph_core/src/**`)

Crate builds `cdylib` + `staticlib`, 290 `#[test]`s, 187 `#[uniffi::export]` items plus objects. `lib.rs:1-100`: `BoundingBox`, `NavGraph { edges: Vec<i32>, n }`, `build_nav_graph`, `navigate` delegating to `jpdict_core::nav_graph`. Other modules are thin shims over core (each documented as single-source port): `char_boxes.rs`, `merge_boxes.rs`, `gutter_trim.rs`, `ctc_decode.rs`, `kana_size.rs`, `char_placement.rs`, `furigana.rs`, `blank_gaps.rs`, `gap_candidates.rs`, `ruby_style.rs`, `japanese.rs`, `kana_orthography.rs`, `kanji_variants.rs`, `component_table.rs`, `oov_candidates.rs`, `oov_suggestions.rs`, `char_lm.rs`, `pitch.rs`, `deinflector.rs`, `lookup_core.rs`, `definition_format.rs`, `yomitan_parse.rs`, `catalog.rs`, `ocr_engine.rs`, `page_ocr.rs`, `rotated_geometry.rs`, `data_models.rs`.

Major exported objects/functions:
- `DictionaryHandle` (`shared.rs:226`): open/open_in_memory, dictionary CRUD/list/enable/priority/built-in, `import_zip`, `ensure_bundled_dictionaries`, lookup family (`lookup_term*`, `lookup_for_session`, `lookup_text`, `lookup_japanese_text`, `search_definitions`, `lookup_definition_text`), gloss index (`gloss_index_pending`, `ensure_gloss_indexed`, `rebuild_gloss_index`), bookmarks (`list_bookmarks`, `toggle_bookmark`, `is_bookmarked`, `remove_bookmark`, `bookmarks_csv`).
- `OverlaySessionHandle` (`session.rs:443`, `:454-987`): constructor + `set_window`/`set_image_size`/`set_lines`/install_* tables, cursor/tap/close/panels/manual/update_character/alternatives navigation, `prepare_lookup`/`apply_lookup`/`lookup_failed`/`lookup_now`/cache, nav graph, bookmark toggle, copy targets, gravity/inset, `refit`, `view_snapshot_json`, effect conversion helpers.
- `shared.rs` free exports (64 export attrs): `verify_file` (`:631`), bookmark CSV helpers, `app_settings_*` load/save/JSON (`:818-862`), overlay font normalisation/family/asset, gamepad policy, `double_tap_zoom_*`, image-share fit/refit/rotation/EXIF, copy-target helpers, vertical glyph/text/chip helpers, manual lookup scope; plus `CharLm`/`Deinflector`/`ComponentTable`/`KanjiVariants`/`KanaSizeNet`/`CTC decode`/`OcrEngine`/`PageRecognizer`/`KanaOrthography`/`KanaSoundChanges` stateful objects and module exports (japanese/furigana/kana_size/catalog/definition_format/lookup/ocr_engine/blank_gaps/etc.).
- `runtime.rs`? none; generated Kotlin binding is `app/src/main/java/uniffi/nav_graph_core/nav_graph_core.kt` (20,079 lines), regenerated by `build_nav_graph.sh`; `tools/patch_uniffi_string_sanitise.py` must be re-applied after regeneration (Gradle `patchShimStringSanitise` before Kotlin compile; fixes lone-surrogate input crashing FFI string conversion).

### 3.2 `rune_overlay` JNI adapter (`rune_overlay/src/lib.rs`, 1,679 lines; 5 tests)

- Rune host for both overlay and ordinary app UI (`APP_TITLE`, default viewport 411×914, bundled `fonts::FONTS`, shared `OverlaySession`/`AppUiModel` JSON).
- Global state: `APP_MODE` atomic (0 overlay, 1 app mode), `PENDING_HOST`/`LIVE_HOST` epoch (`:53-60`); one Rune host per process.
- JNI exports: `RuneOverlayBridge.nativeSetImageRgba`, `nativeReset`, `nativeScroll`, `nativeSetPreview`, `nativeSetState`, `nativeTakeAction` (`:1237-1440`); `RuneAppBridge.nativeSetHost(epoch, mode)`, `nativeSetState`, `nativeTakeAction` (`:1447-1530`). Every epoch-scoped call checks `epoch == LIVE_HOST`; actions are queued as JSON strings.
- Accepts three state shapes (core `ViewSnapshot`, `OverlayModel`, legacy mobile `RuneUiState`) adapted into shared UI models; tests at `:1537+` pin layout helpers.

### 3.3 Android Kotlin host files (`app/src/main/java/com/holopengin/instantjpdict/**`)

Core app/host:
- `App.kt` (27): Material You dynamic color application bootstrap.
- `MainActivity.kt` (365): Rune-rendered home; Android windowing/insets, SAF file picker, intents (accessibility settings, feedback email, manual lookup, camera), DB maintenance jobs; first-run/lifecycle host via `RuneAppHost`.
- `RuneAppHost.kt` (169): `RuneView` lifecycle + action poll for app screen. `RuneAppBridge.kt` (33): app-mode JNI wrapper, loads `rune_overlay`, `setHost(epoch,mode)` before view creation.
- `RuneAppModel.kt` (229): home/catalog/manager/second-level pane state + click→action mapping. `RuneAppScreens.kt` (708): catalog section/node builders. `RuneSettingsScreens.kt` (600): gamepad/settings/bookmarks/licences/debug panes. `RuneAppState.kt` (91): Gson mirror of shared `AppUiModel`.
- `RuneManualModel.kt` (353): manual lookup screen state; calls shared core lookup via `CoreDatabase`. `ManualLookupActivity.kt` (305): manifest SEND/PROCESS_TEXT receiver, Rune manual UI. `ManualLookupMode.kt` (47), `ManualLookupShortcut.kt` (37): mode rules + launcher shortcut.
- `OcrAccessibilityService.kt` (1,228): accessibility service + full-screen overlay window/capture orchestration, screenshots, accessibility-node reading, key filtering, repeat, IME/manual entry, status/toast chrome; `OcrOverlayStateController.kt` (874): Kotlin host bridge around shared `OverlaySessionHandle` and models (`LineResult`, `FormattedEntry`, alternatives/neighbors), lookup worker dispatch/effects, cache, copied text, gamepad. `OverlayEnvironment.kt` (108): shared wiring of controller/cache/bookmarks/resources for service and share activity. `OverlayBackdrop.kt` (162): translucency tunables/math. `RuneOverlayHost.kt` (349): overlay `RuneView` host + action queue (`RuneOverlayBridge` object + `native*` externals).
- `RuneSurfaceEpoch.kt` (99): process-wide single Rune host epoch, release/preempt listeners, overlay slot priority. `dev/rune/RuneView.kt` (3,390, vendored Rune Android backend: surface/input/IME/pointer/key/semantics), `RuneActivity.kt`, `RuneInputConnection.kt` (185), `RuneClipboard/Provider`, `RuneSelectionOverlay`, `RuneSpellChecker`, `RuneSplash`, `RuneDisplayFeatures`, `RuneHdr*`/media (`RuneMediaPlayer`, `RuneHlsEngine`, `RuneCredentials`, etc.).
- `ShareImageActivity.kt` (780): `ACTION_SEND` image share; OCR lifecycle + rotate/back chrome, delegates Rune overlay to `RuneShareModel.kt` (310). `ProtoCameraActivity.kt` (1,716): CameraX viewfinder + reticle (`ProtoCrosshairView.kt` 107), capture handed to ShareImageActivity; `CameraShortcut.kt` (48) launcher camera shortcut.
- `CrashReporter.kt` (122): uncaught-exception handler writing report then starting crash screen; `CrashReportActivity.kt` (225): display/email report. `Feedback.kt` (118): maintainer address/diagnostics/email intent. `BookmarkStore.kt` (53): in-memory bookmark key mirror for synchronous popup.
- `SettingsStore.kt` (305): Kotlin facade over shared `app_settings` (`filesDir/settings.json`, atomic save, cached JSON, no SharedPreferences). `DebugTuning.kt` (71): debug tuning rows mapped to shared AppSettings keys. `OverlayDiff.kt` (19), `OverlayFont.kt` (143): toggles + bundled font face resolution from `assets/fonts/`.
- `OcrEngine.kt` (416): engine lifecycle facade over `PageOcr`/native; `EngineClose.kt` (28): deferred safe close; `PageOcrModels.kt` (72): materialises model assets into cache dir for engine; `OcrOverlayStateController` calls native via `nav_graph_core`.
- `data/CoreDatabase.kt` (406): Kotlin facade over `DictionaryHandle` (open, lookup/search/import/bookmarks, models). `data/CatalogDownloads.kt` (62): `HttpURLConnection` download → shared `verify_file`. `data/Bookmark.kt`, `DictionaryEntry.kt`, `DictionaryMeta.kt`: row mirrors. `util/DictionaryDownload.kt` (65), `util/DictionaryCatalog.kt` (173), `util/Bookmarks.kt` (76): facades over shared download/catalog/bookmark logic.
- `util/*.kt` facades/helpers: `BlankGaps`, `GapDetector`, `GapCandidates`, `CharLm`, `ComponentTable`, `Deinflector`, `JapaneseUtil`, `KanaOrthography`, `KanaSoundChanges`, `KanjiVariants`, `OovCandidates`, `OovSuggestions`, `PitchAccent`, `FuriganaAligner`, `DictionaryRedirects`, `ImportProgress`, `InferLog`, `LicenseIndex`, `LineResultGap`, `X`. `CharPlacement.kt` (110), `CharPreviewCrop.kt` (127), `PreviewCrop.kt` (57), `ImageRotation.kt` (29), `ImageShareInput.kt` (98), `InheritedOrientation.kt` (90), `RotationQueue.kt` (84), `RotatedGeometry.kt` (291), `OrientationLock.kt` (269), `DeviceHold.kt` (167), `DoubleTapZoom.kt` (59), `LookupCopyTargets.kt` (81), `FuriganaRule.kt` (74), `RubyBaseStyle.kt` (91), `TapDisambiguator.kt` (53), `TimestepTopK.kt` (352), `FormattedEntryJson.kt` (185): thin facades over shared core/UI with JVM-testable geometry.
- Screen text (#106): `ScreenTextReader.kt` (613) reads accessibility tree nodes in screenshot coords; `ScreenTextPlan.kt` (182) bridges shared routing/node layout; `ScreenTextRoute.kt` (280) host adapter over shared `screen_text_route` with bitmap sampling/font measures; `ScreenTextInk.kt` (102), `ScreenTextInkProfile.kt` (68) sampling/profile; `ScreenTextPrefs.kt` (99) per-app mode overrides (`auto|always nodes|always OCR`).
- Misc: `SystemSupport.kt` (227), `CenteredButton.kt` (49), `Feedback.kt`.

## 4. Data, assets, formats and licences

### 4.1 Database, import, catalog, settings

- Schema is fresh (no migrations): `PRAGMA user_version = 1`; mismatch drops DB (`jpdict-core/src/data/db.rs:24-123`). Tables/index/FTS5/triggers listed in §1.7. Bookmark identity natural key `(kanji, reading, dictionary_name)`.
- Yomitan import: ZIP scan → bank classify/order → parse rows (`yomitan_parse`) → insert dict/meta/tags/entries/gloss + indices, replace dictionary by title; pitch dictionaries recognised by entry payload shape; bundled `kanjium_pitch_accents.zip` installed once via `data::bundled`.
- Catalog is static asset `assets/catalog/dictionaries.json` (4 KB, copied mobile `app/src/main/assets/catalog/dictionaries.json`): pinned entries/URLs/sizes/SHA-256; downloads verified before DB (`verify_file` in core; Android `HttpURLConnection`, PC `ureq`).
- Settings JSON: shared schema `app_settings.rs` at platform data dir (`filesDir/settings.json` Android; PC `ProjectDirs(com, holopengin, instantjpdict).data_dir` = `$XDG_DATA_HOME/instantjpdict/settings.json`, with legacy `accessibility_daemon` dir migration and `../assets` / `APPDIR` fallbacks in `src/main.rs:36-94`). Saves use `settings.json.tmp` atomic replace; unknown/newer keys ignored, invalid file falls back to defaults.

### 4.2 Bundled assets and licences

- Fonts: `fonts/NotoSansJP-Regular.ttf` (5,766,828 B), `NotoSerifJP-Regular.ttf` (8,079,912 B), static Regular instances of OFL variable fonts with GSUB vert/vrt2 preserved; mobile copies in `app/src/main/assets/fonts/` (uncompressed via Gradle `noCompress += "ttf"`).
- OCR models: `assets/PP-OCRv6_small_ncnn/{det.bin,det.param,rec_dyn.bin,rec_dyn.param,rec_remap.txt,vocab.json}`; kana model `assets/kana_size/{nb_all.bin,nb_all.param}`; each dir has PROVENANCE + licence notice.
- Data/LM: `assets/lm/char_lm.bin` (14.3 MB, "CLM1", 1,427,755 entries, Aozora Bunko); `assets/deinflect.json` (52 KB, JSON-identical to upstream Yomitan); `assets/components/krad_components.txt` (12,156 entries, KRADFILE); `assets/variants/kanji_variants.txt` (669 pairs, Unihan 17.0 + JMdict) and mobile-only `kana_variants.txt` / `kana_sound_changes.txt`; `assets/dictionaries/kanjium_pitch_accents.zip` (124,134 entries, CC BY-SA 4.0).
- Licences: `assets/licenses/INDEX.txt` (generated TSV: components, Maven modules, Rust crates) + `texts/*` (AGPL/GPL/LGPL/MPL/Apache/OFL/CC-BY-SA/EDRDG/Unicode/MIT/etc.) + `notices/*`. PC `NOTICES.md` summarizes; mobile generation in `app/licenses/{components,maven,rust}.tsv` via Gradle `:app:generateLicenseIndex` (verify preBuild) and `tools/gen_rust_license_bundle.py` (walks Cargo.lock of `nav_graph_core` + `rune_overlay`); source `tools/*.py` on mobile (`build_char_lm.py`, `pack_char_lm.py`, `build_component_table.py`, `build_kanji_variants.py`, `build_kana_variants.py`, `build_kana_sound_changes.py`, `build_pitch_dict.py`, `build_variant_fold.py`).

### 4.3 Sync tools and conformance corpus

- `tools/sync_ppocr_core.sh --check|--update <mobile>` (PC): verifies/mirrors shared native cores, model/data assets, fonts, dictionary zip, licence tree, and copies conformance cases/images PC→mobile, rewriting mobile `app/src/test/resources/conformance/PIN.txt`. `tools/check_rune_pin.sh` enforces identical Rune rev across `Cargo.toml`, `jpdict-ui/Cargo.toml`, `rune_overlay/Cargo.toml` (rev `8fba5ae961cb2eb6177e9027c61e83d9751e34ab`) and empty `[patch.crates-io]`; both pre-commit hooks run it.
- `tools/build_ncnn_pc.sh`: builds pinned ncnn fork static prefix. `tools/gen_conformance_images.py`: synthetic fixture generator. Mobile `tools/patch_uniffi_string_sanitise.py`: idempotent generated-binding patch.
- Corpus: `tests/conformance/` — `FORMAT.md`, `TOLERANCES.md`, 48 cases across 14 kinds: `char_placement` 6, `recognition` 9, `deinflection` 5, `furigana` 5, `gap_detection` 5, `gap` 4, `detection` 3, `dictionary` 3, `kana` 3, `char_lm` 1, `geometry` 1, `normalize` 1, `reading_order` 1, `ruby_style` 1. Images 19 files under `images/` (`h-bars.png`, `v-columns.png`, `ruby-h.png`, 6 `char_placement/*.gray`, 9 `recognition/*` + provenance). Mobile mirror pins `cases 48`, `cases_sha256 7dc7a79…`, `images 19`, `images_sha256 842fea1…` plus source commit in `PIN.txt`; Android `ConformanceCorpusTest` executes pure kinds and lists manual/PC-hosted kinds.

### 4.4 Build/test commands and counts

- PC: `./tools/build_ncnn_pc.sh` (once), `cargo test --workspace`, `cargo build --release`, `cargo run [image]`; `tools/sync_ppocr_core.sh --check ../InstantJPDict`; AppImage `packaging/build_appimage.sh`.
- Mobile: `cd nav_graph_core && ./build_nav_graph.sh [arm64|x86_64|all]` (NDK `28.2.13676358`, cargo target aarch64/x86_64-linux-android, 16 KB LOAD alignment guard, copies `.so`+`libc++_shared.so`+`libomp.so` to `app/src/main/jniLibs`, runs UniFFI bindgen for arm64); Gradle tasks `buildNavGraphCore`, `buildNavGraphCoreHost`, `patchShimStringSanitise`, `verifyJniLibAlignment`, `generateLicenseIndex`, `verifyLicenseIndex`; tests `./gradlew :app:testBenchmarkUnitTest` (JVM; JNA loads host-built `nav_graph_core`), androidTest instrumented (`CtcDecodeDeviceBenchmarkTest`, `PageOcrDeviceTest`, `ManualLookupProcessTextTest`, `RunePanesTest`, etc.); `assembleRelease` R8/minified with release keystore from `~/.config/instantjpdict/keystore.properties`.
- Test counts: PC ≈622 `#[test]` functions (core 547 incl. conformance harness + 15 kind/orphan tests, UI 52, bin 22, tests 1); mobile Rust 295 (290 `nav_graph_core` + 5 `rune_overlay`); Android JVM 84 test files, 5 androidTest files. Conformance corpus 48 cases (15 kinds). PC `tests/test_vertical.rs` is a `fn main` probe, not a test.

## 5. Platform seams

### 5.1 Android seams (replace host glue, preserve contract)

- Accessibility service: `OcrAccessibilityService` with `accessibility_service_config.xml` (`canTakeScreenshot`, `canRetrieveWindowContent`, `flagRequestFilterKeyEvents`, `flagRetrieveInteractiveWindows`, `flagRequestAccessibilityButton`); window overlay (`TYPE_ACCESSIBILITY_OVERLAY`), screenshot capture, key filtering/repeat, accessibility button, IME/manual input.
- Overlay rendering: single process-wide `RuneView` (`RuneSurfaceEpoch` epoch handoff/preemption between overlay/service/share/app), JNI `rune_overlay` → `jpdict_ui::overlay_view`; Kotlin owns OCR/dictionary/controller, pushes snapshot JSON, polls actions.
- Share/image intake: manifest `ACTION_SEND` (`ShareImageActivity`), `FileProvider` (`protofileprovider`), rotation/refit/crop math; CameraX (`ProtoCameraActivity`) viewfinder + reticle, camera permission.
- Screen text (#106): accessibility window node tree (`ScreenTextReader`/`Plan`/`Route`), bitmap ink sampling, per-app prefs.
- Clipboard/SAF/IME/intents: `RuneClipboard` & provider, clipboard copy; SAF picker in `MainActivity`; `RuneInputConnection` IME; feedback/crash email intents; static shortcuts (`shortcuts.xml.template` generated per variant; manual/camera).
- Storage/download: files under `filesDir` (`settings.json`, `dictionary.sqlite`, cache model copies, share cache); HTTP via `HttpURLConnection` → shared verifier; assets in APK.
- Data/File paths + Android entry points named in `AndroidManifest.xml` (MainActivity, CrashReportActivity, ShareImageActivity, ManualLookupActivity, ProtoCameraActivity, OcrAccessibilityService).

### 5.2 PC seams

- Capture: KWin `ScreenShot2` D-Bus + `.desktop` permission grant, `kglobalaccel` global shortcut, XDG runtime capture files; capture mode forwards to normal viewer.
- Desktop UI host: `src/main.rs` modes; Rune AppSpec for frontend, settings window, viewer; image loading incl. JXL; drag-drop + `rfd` file picker/dialogs; clipboard; DB + asset dirs (`ProjectDirs`/env overrides); window/pointer/keyboard events (double-tap, zoom/pan, scroll, gamepad key mapping); side-column dictionary layout; libomp/AppImage packaging.
- Shared core APIs used by both hosts: `OverlaySession`, `lookup*`, `screen_text`, `overlay` helpers, `data::*`, `app_settings`, fonts.

## 6. Test surface summary (what Blood must keep green or replace)

1. **Unit/pure-rule tests**: PC 622, mobile shim 295, Kotlin JVM 84 files — geometry, reading order/nav graph, gap detection, kana size, furigana/ruby, char placement, CTC decode, normalization, deinflection, formatting/lookup, settings, bookmarks/catalog/download, overlay session/effects, screen text, fonts.
2. **Conformance corpus**: 48 JSON cases, 14 kinds, pinned hashes in mobile `PIN.txt`; PC harness enforces every case has a runner and kind; accepted platform substitutions documented in `TOLERANCES.md`.
3. **Asset/licence guards**: `tools/sync_ppocr_core.sh --check` (native cores/assets/conformance), `tools/check_rune_pin.sh`, Gradle `verifyJniLibAlignment`, `verifyLicenseIndex`, `verifyBuildNamespace`/namespace/shortcut generation, AppImage pinned tool checks.
4. **Device-only**: Android instrumented tests (CTC benchmark, page OCR device, manual PROCESS_TEXT, Rune panes) and PC integration probes (`test_vertical`, font assets).

## 7. Blood rewrite notes (inventory-derived constraints)

- Preserve crate boundaries: UI-free core (OCR + data + overlay session pure logic) vs host adapters; `overlay_session` effect protocol (`Effect` + snapshot JSON) is the shared contract between PC/Android/UI.
- Keep `settings.json` schema/defaults, DB schema `user_version=1`, bookmark natural key, catalogue/asset SHA-256 pins and conformance corpus format/PINs byte-compatible (sync scripts depend on paths).
- Native FFI seams: two C ABI pairs (`ppocr_ncnn_capi`, `kana_size_capi`) and UniFFI shim surface (`DictionaryHandle`, `OverlaySessionHandle`, free exports) are the main boundary to reproduce (or replace with Blood-native bindings/JNI) while preserving generated binding sanitisation and 16 KB Android alignment.
- Platform-specific code is intentionally isolated: Android accessibility/service/window/CameraX/SAF/IME/epoch lifecycle; PC KWin ScreenShot2/kglobalaccel/Rune window/drop/clipboard. Rune UI modules are data/pure geometry + node builders and can be reimplemented behind the same action sink/model shapes.
- Licences/attribution: retain bundled licence index/texts/notices and provenance for fonts, models, LM, KRADFILE, variants, pitch dict, Rune/Android deps. Sync tool paths (`tools/sync_ppocr_core.sh`, `check_rune_pin.sh`, `patch_uniffi_string_sanitise.py`) and generator scripts must keep working or be replaced with equivalents.
