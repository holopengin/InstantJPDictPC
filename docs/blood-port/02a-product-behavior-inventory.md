# 02a — User-visible product & behavior inventory (must preserve)

Purpose: inventory of every user-visible flow and behavior on Android and PC,
including the shared rules (settings keys/defaults, lookup/search, bookmarks,
overlay session, diff view, refit, performance, edge cases) that the Blood port
must preserve with no loss of functionality. Sources: Android worktree
`/tmp/opencode/ijp-rune-overlay` (@ `a066ad9`, branch `experiment/rune-overlay`)
and PC repo `/home/holopengin/Projects/InstantJPDictPC` (branch `plan/blood-port`,
tree of `experiment/rune-unified` @ `b6b0af6`). Background audits:
`/tmp/opencode/epic-audit-{core,overlay,ui}.md`. Citations are `path:line` in
the repo named in the section heading; when a file is shared (`jpdict-core`)
paths are PC-repo relative.
## 1. Android flows

Paths below are relative to the Android worktree
`app/src/main/java/com/holopengin/instantjpdict/` unless stated.
### 1.1 Accessibility service OCR overlay
- Entry/activation: `OcrAccessibilityService` binds with
  `FLAG_REQUEST_FILTER_KEY_EVENTS | FLAG_RETRIEVE_INTERACTIVE_WINDOWS |
  FLAG_INCLUDE_NOT_IMPORTANT_VIEWS` plus accessibility-button support
  (`OcrAccessibilityService.kt:296-365`). Vol+/Vol− key gesture opens capture
  (`OcrAccessibilityService.kt:150-200`); a fresh bind delays capture 300 ms,
  a live trigger 0 ms, with a 750 ms activation guard
  (`OcrAccessibilityService.kt`, `RuneOverlayStateController.kt`).
- Guarded skip: never captures when overlay is active, screen off, keyguard, or
  Settings is foreground; retries once after 500 ms except interval-short error
  (`OcrAccessibilityService.kt:562-690`). Trigger while overlay active closes
  it (`OcrAccessibilityService.kt:154-225`).
- Capture → OCR: screenshots the display, lifts Rune overlay, lazy-loads the
  OCR engine; status moves `Loading OCR…` → `Recognising…`; error closes with
  OCR-failed toast (`OcrAccessibilityService.kt`, `OcrOverlayStateController.kt`,
  `RuneOverlayHost` wiring in `OcrOverlayStateController.kt:140-335,389-585`).
  Host failure calls `closeOverlay("rune start failed")` with no fallback.
- Result presentation: status `No text found` or `N ln | M chr | Tms`
  (`rune_overlay/src/lib.rs` overlay state JSON, `OcrOverlayStateController.kt`);
  OCR glyphs `#FF7777`, screen/tree text `#FFA500`, selected `#FFFF00`
  (`OverlayFont.kt`, `OverlayBackdrop.kt`, `OverlayDiff.kt`).
- Overlay interactions: tap glyph selects and opens lookup card; long-press
  opens copy menu (highlight/character/headword); alternatives panel with
  manual correction input; neighbour chips; lookup cards with headword,
  reading, senses, pitch line, bookmark toggle; landscape uses side panel on
  edge opposite anchor (`rune_overlay/src/lib.rs:660-810,923-1050`;
  `OcrOverlayStateController.kt:483-563`).
- Zoom/diff/alpha: pinch 0.5×–5.0×, optional double-tap 1.0↔2.5× with 200 ms
  animation, pan; diff button toggles red `#FF0000` OCR overlay over blue-scan
  screenshot; blank-gap fill, serif/sans, pitch accent, furigana settings apply
  live (`rune_overlay/src/lib.rs:308-375,511-577,862-940,1186-1310`;
  `OverlayDiff.kt`, `OverlayFont.kt`).
- Back/close: hardware back closes layer (manual → alternatives → lookup →
  overlay) via `RuneAppBridge.closeOverlay` / `OverlayAction::ClosePanel`;
  `ACTION_SCREEN_OFF` closes with `screen off`; system-dialog close closes
  overlay; configuration change closes with `rotation`
  (`OcrAccessibilityService.kt:170-255`)
- Copy/menus/toasts: card copy writes clipboard and toast confirmation
  (`<value> copied`); bookmark writes through `CoreDatabase` and updates card
  state; error paths toast/log (`OcrOverlayStateController.kt:475-505`).
- Previews: lookup/alternatives show cropped app screenshots keyed by
  `(line, char)` rendered as PNG from the captured screenshot
  (`CharPreviewCrop.kt`, `Dev` crop path; `OcrOverlayStateController.kt`).
- Settings effects: `SettingsStore` shared JSON supplies font, furigana,
  pitch, diff button, double-tap, blank gaps, alpha (0.7 default), screen-text
  mode, manual mode, OCR tuning, gamepad swap/delay/rate
  (`SettingsStore.kt:13-220`; `OcrOverlayStateController.kt:257-320`).
### 1.2 Camera viewfinder → share handoff
- `ProtoCameraActivity` (unexported, `fullSensor`, no rotation recreation,
  `AndroidManifest.xml:207-228`) opens rear camera preview; no flash; tap to
  focus with reticle; orientation lock padlock freezes window + stream; framing
  toggle `FILL_CENTER` (screen filled, center crop) vs `FIT_CENTER` (whole
  frame); controls move to window bottom-right in landscape
  (`ProtoCameraActivity.kt:40-170,294-410,1026-1240,1630-1710`).
- Shutter disables during handoff; `FILL_CENTER` crop uses preview aspect on
  bounded decode/rotate/re-encode; `FIT_CENTER` sends original capture; writes
  to cache and prunes old captures; hands FileProvider URI via explicit
  `ACTION_SEND` `EXTRA_STREAM` to `ShareImageActivity` (same contract as system
  share) (`ProtoCameraActivity.kt:1244-1370,1370-1560`).
### 1.3 Share image screen (OCR overlay on shared image)
- `ShareImageActivity` exported for `ACTION_SEND` `image/*`
  (`AndroidManifest.xml:135-150`) decodes URI with EXIF orientation, composes
  `FIT_CENTER` image at window size with rotation turns, then runs OCR and
  renders same Rune overlay view (`ShareImageActivity.kt:92-360`).
- Rotate CW/CCW buttons rotate base image (`turns`), re-compose and may re-OCR
  or replace existing result; rotation bar is display chrome, hidden when
  overlay panel active; back button/back closes layer first then finishes
  (`ShareImageActivity.kt:90-170,360-530`).
- Configuration change refits boxes/panels via shared `image_refit` mapping
  rather than dropping results; re-composes and keeps OCR if container resized
  (`ShareImageActivity.kt`, `RuneShareModel.kt:1-320`).
- Handles external share into app while an OCR overlay is active by waiting for
  `RuneSurfaceEpoch` release; recycles bitmaps when idle after image jobs
  (`ShareImageActivity.kt:420-670`, `MainActivity.kt:80-123`).
- Same viewer interactions as accessibility overlay: lookup cards, manual
  correction, alternatives, neighbours, copy menus, bookmark, diff, zoom/pan,
  double-tap, settings (`RuneShareModel.kt`, `rune_overlay/src/lib.rs`).
### 1.4 Manual lookup
- `ManualLookupActivity` exported for `ACTION_SEND text/plain` (prefills query
  and runs lookup) and `ACTION_PROCESS_TEXT text/plain` (reads
  `EXTRA_PROCESS_TEXT`, stays up with results, never returns replacement)
  (`AndroidManifest.xml:163-193`, `ManualLookupActivity.kt:22-60,70-145`).
- Rune-rendered search box + dictionary cards; JP→EN / EN→JP mode toggle
  persisted in shared settings `manual_lookup_mode`; 200 ms debounce; loading
  state; empty state; copy and bookmark buttons per card
  (`ManualLookupActivity.kt`, `RuneManualModel.kt:30-250`).
- Lookup uses shared core `manualLookupInputScope` and database
  `lookupJapaneseText` / `lookupDefinitionText`; result cards include pitch,
  senses, alternatives/OOV handling (`RuneManualModel.kt:258-305`,
  `ManualLookupActivity.kt:258-305`).
- Launcher static shortcut opens manual lookup (`MainActivity.kt:255-282`,
  `res/xml/shortcuts.xml` via template).
### 1.5 Home / settings app (Rune app screens)
- Home Rune screen (`RuneAppModel.kt:95-235`, `RuneAppScreens.kt`): app title,
  settings, lookups, camera, manual lookup buttons; first-run/activation
  cards; denial disclosure (`"App was denied access"?`) expanding guidance;
  pitch accent switch; debug entry; licences/about; feedback; crash report
  entry.
- Screen text mode `ocr` / `auto` / `nodes`; manual lookup mode;
  furigana filters screen/camera; overlay font serif/sans; pitch; diff button;
  double-tap zoom; blank gaps; screenshot alpha slider 0.1–1.0 (Settings UI in
  `RuneSettingsScreens.kt:1-365`).
- Overlay feature switches + screen-text mode + OCR tuning sliders
  (`det_thresh`, `det_unclip`, `x_overlap`, `rec_squish`, `crosshair_gap` —
  clamped ranges), toggles (`det_rotated`, `box_placement_cap`), det long side
  slider, per-row reset, reset-all, copy inference log, debug close modal
  (`RuneSettingsScreens.kt:375-475`, `DebugTuning.kt`; `ScreenTextPrefs.kt`).
- Gamepad card: button layout swap (Nintendo `Layout: B/A (Nintendo)` vs Xbox
  `Layout: A/B (Xbox)`), global shortcut L1+R1 switch, repeat delay slider
  100–1000 ms step 50, rate slider 1–60 Hz, clamped writes
  (`RuneSettingsScreens.kt:40-62`; `SettingsStore.kt:167-195`).
- Dictionary catalog modal: catalog list install/update/remove, installed chip,
  progress phases, cancel while installable/cancellable, remove confirmation
  with cancel close guard, `.zip` import via SAF, status banner
  (`RuneAppScreens.kt:102-385`).
- Dictionary manager modal: list with enabled toggle, priority up/down swap,
  rename dialog, delete (bundled dictionaries not removable), rebuild English
  gloss index, install `.zip`, modal guarded by `active` flag
  (`RuneAppScreens.kt:472-760`).
- Bookmarks modal: list sorted newest/oldest toggle, entries show kanji,
  reading, dictionary, definitions snapshot; delete row; export CSV via share
  chooser; empty state; toast feedback (`RuneAppScreens.kt` bookmarks section).
- Licences/about modal: two-step component list → notice text from bundled
  `assets/licenses/INDEX.txt` and `NOTICES.md`; back/close controls; error if
  index missing/empty (`RuneSettingsScreens.kt:267-365`, `util/LicenseIndex`).
- Feedback: opens email intent prefilled with app version, device info,
  placeholder prompt; toast `No email app found` if none
  (`MainActivity.kt:291-305`, `Feedback.kt`). Crash reporter writes report file
  and starts `CrashReportActivity` (`excludeFromRecents`) offering send/share
  (`CrashReporter.kt`, `CrashReportActivity.kt:26-80`).
- Bundled dictionary install at startup idempotently installs gendered pitch
  dictionary if absent; first run sets `first_run_complete=true`, status
  `Bundled dictionary ready` or `Bundled dictionary install failed: …`
  (`MainActivity.kt:307-337`; `data/bundled.rs` PC reference).
### 1.6 First-run, activation & shortcuts
- First launch calls `ensureBundledPitchDictionary` and updates
  `first_run_complete`; first-run status shown in app (`MainActivity.kt:307-337`).
- Accessibility enable flow: home screen button opens system accessibility
  settings (`MainActivity.kt`/`RuneAppModel.kt:180-230`); activation denial
  disclosure card explains "App was denied access" popup and links to settings;
  service open does not disable itself after close
  (`RuneAppModel.kt:110-125,189-195`; `OcrAccessibilityService.kt:220-235`).
- Static shortcuts (`res/xml/shortcuts.xml` generated from template): camera
  shortcut routes through `MainActivity` one-shot `CameraShortcut.ACTION_OPEN_CAMERA`
  and finishes launcher activity (`MainActivity.kt:93-97,255-289`;
  `CameraShortcut.kt`); lookup shortcut one-shot to `ManualLookupActivity`;
  ordinary launcher tap opens home (`CameraShortcut.kt:13-20`).
- Share/process-text intents route through their exported activities; back
  behavior uses `OnBackPressedCallback` and overlay layer close first.
### 1.7 Bundle ids / labels / packaging
- Namespace `com.holopengin.instantjpdict`; version `1.0.0-rc16` / code 16
  (`app/build.gradle.kts:193-213`).
- Tagged commits build id `com.holopengin.instantjpdict` label `InstantJPDict`;
  untagged build `.dev` suffix, `-dev` version, label `InstantJPDict Dev`;
  debug `.debug`; Rune experiment variants pinned by gradle properties with
  own suffix/label (`app/build.gradle.kts:82-130,247-266`). Static shortcut
  template rewritten per `applicationId` (`app/build.gradle.kts:317-325`).
- Manifest permissions `CAMERA` + `INTERNET`; `MainActivity` singleTop launcher
  with shortcuts meta-data; `ProtoCameraActivity` unexported; `FileProvider`
  authority `${applicationId}.protofileprovider` for shared capture URIs;
  `OcrAccessibilityService` bound service with accessibility config meta-data
  (`AndroidManifest.xml:10-240`).
- Labels: `manual_lookup_label` on manual activity, app label via manifest
  placeholder; assets bundled under `assets/` (`NOTICES.md`, licences, OCR
  models).
## 2. PC flows

Paths below are relative to `/home/holopengin/Projects/InstantJPDictPC`.
### 2.1 Launcher, first-run wizard, capture & import
- `cargo run` loads data dir, creates it, then opens `FrontendApp` menu; if
  `!first_run_complete` and no non-built-in dictionary exists, shows Settings
  window in wizard mode; existing non-built-in dictionary or
  `first_run_complete` marks first run complete and skips wizard
  (`src/main.rs:46-105`; `src/frontend.rs:38-75`).
- Wizard view (`SettingsWindow::wizard_view`) shows Yomitan `.zip` import
  button, catalog install and capture-shortcut setup, plus finish/continue;
  finishing sets `first_run_complete=true` and saves settings
  (`src/settings_window.rs:604-700`, `src/frontend.rs:131-140,211-247`).
- Main menu: Settings, About & Licences, drop hint/button opening file picker
  (filters png/jpg/jpeg/jxl/webp); drag-drop files opens one new process per
  image (`src/frontend.rs:158-260,77-115`).
- Settings import: file picker selects Yomitan zip; import runs on background
  thread with progress (`Importing: N entries` / bank counts); status
  `Imported N entries`, cancelled/`Error: …`; catalog install mirrors with
  download + verification + import phases (`src/settings_window.rs:175-283,
  446-600,1156-1190,1666-1695`).
### 2.2 Overlay viewer: capture/arguments and direct image open/drop
- `--capture` runs capture mode -> saves PNG under runtime dir and launches
  viewer; `--setup-capture` registers desktop file/shortcut; `--help` prints
  CLI overview (`src/main.rs:46-192,412-620`; `src/capture.rs:39-70,274-300`).
- Viewer opens an image path argument, decodes, spawns OCR worker, renders
  overlay window; `--headless` prints text lines + sidecars for directory or
  image args (`src/main.rs` CLI parser; `src/viewer.rs:126-235`).
- Drop on viewer reloads current window with new image preserving window size
  and resetting result/panels (`src/viewer.rs:879-900`; `reload_image`).
  Drop on launcher opens new OCR window; Wayland fallback file picker.
- Rune tooling flags (`--snap`, `--tree`, `--frames`, `--trace`, `--script`,
  `--at`, `--size`, `--scale`, `--theme`, `--list-scenes`,
  `--list-windows`) route to frontend tooling (`src/main.rs:151-170`).
- Viewer window has diff button only when `show_overlay_diff_button` setting is
  on; toggling lazily builds blue-scan diff pixels from source RGBA
  (`src/viewer.rs:202-222,464-475`; `jpdict-ui/src/overlay.rs:523-535`).
### 2.3 Viewer interactions
- Keys: right-hand HJKL / arrows move cursor; Enter selects; Backspace back;
  U/M scroll; left-hand WASD/Space/Esc/E/C scroll; Q back/Esc; F scroll up;
  `[`/`]` unclip ±0.05; `-`/`=` threshold ±0.01; R resets tuning; F1 toggles
  HUD; `/` opens manual search; right-click context copy menu
  (`src/viewer.rs:1249-1450`).
- Manual search overlay: text input + JP→EN / EN→JP toggle from
  `manual_lookup_mode`; Esc/Backspace close, Enter submits; results list with
  copy/bookmark; dictionary panel scroll (`src/viewer.rs:1251-1450`,
  `src/viewer.rs:860-877`).
- Glyph lookup: clicking/selecting glyph opens lookup card with headword,
  reading, pitch accent line when enabled, senses, bookmark toggle; left/right
  or gamepad navigates candidates/alternatives; neighbour chips; manual
  correction field on alternatives; Esc/back closes top layer
  (`src/viewer.rs` key/action handling; shared session rules §3.4).
- Copy menu: right-click/long-press character offers copy highlight / word /
  character targets from shared `copy_targets`; copying shows `<value> copied`
  toast (`src/viewer.rs:456-475`; `jpdict-core/src/overlay/copy_targets.rs`).
- Settings controls: font face serif/sans, furigana filters, pitch accent,
  diff button, double-tap zoom, blank gaps, screenshot alpha; changes persist
  in shared `settings.json` and apply to viewer (`src/settings_window.rs:
  306-367`; `src/viewer.rs:212-222`).
### 2.4 Settings, library, catalog/download, OCR tuning, gamepad, bookmarks, About/Licences
- Library manager: import zip, list dictionaries with enabled toggle, priority
  up/down swap, delete (bundled refused), refresh status; statuses
  `Imported N entries`, `Dictionary deleted`, `Bundled dictionaries cannot be
  deleted`, `Delete failed: …`, `Dictionary list refreshed`
  (`src/settings_window.rs:243-305,451-600`).
- Catalog: installs catalog entries through shared `catalog`/`download` core;
  progress phases download/verify/import; statuses `Installed N entries`,
  `Install failed: …`; cancellation and failure surface as status
  (`src/settings_window.rs:258-263,502-600`; shared modules §3.8).
- OCR tuning sliders/toggles: `det_thresh` clamp 0.01–0.99, `det_unclip`
  0.0–5.0, `x_overlap` 0.0–1.0, `rec_squish` 0.2–1.0, `det_long_side` rounded
  320–4096, `crosshair_gap` 0–0.2, `det_rotated`, `box_placement_cap`; screen
  text mode only accepts `ocr`/`auto`/`nodes`
  (`src/settings_window.rs:321-355`; `src/viewer.rs:1230-1247` tuning hotkeys).
- Gamepad settings: layout swap, global shortcut L1+R1, delay 100–1000 ms,
  rate 1–60 Hz clamped; repeat interval `max(16, 1000/rate)`
  (`src/settings_window.rs:356-367`; `jpdict-core/src/app_settings.rs:62-95`;
  `src/viewer.rs:860-866`).
- Gloss index: button triggers rebuild, status `Rebuilt English gloss index` or
  `Gloss index rebuild failed: …` (`src/settings_window.rs:368-379`; shared FTS
  rules §3.2).
- Bookmarks panel: lists saved bookmarks, newest/oldest ordering, remove row,
  export CSV via save dialog default name `instant-jpdict-bookmarks-YYYYMMDD-HHMMSS.csv`;
  statuses `Removed bookmark <kanji>`, `Bookmark not found`, `Remove failed: …`,
  `Exported N bookmark(s)`, `Export failed: …`, `Export cancelled`
  (`src/settings_window.rs:380-411`; `jpdict-core/src/data/bookmarks.rs`).
- Capture shortcut section: setup shortcut (`Window capture ready on <combo>`,
  `Saved <combo>; log out and back in to activate it`), copy command, open
  system shortcut settings (`src/settings_window.rs:412-445`; `src/capture.rs`).
- About & Licences screen: shows `NOTICES.md` and bundled licence index
  `assets/licenses/INDEX.txt` content; back returns menu
  (`src/frontend.rs:355-400`).
- First-run wizard reuses settings sections and finishes to menu
  (`src/settings_window.rs:604-700`).
### 2.5 Global shortcut, data directories, capture files
- Data dir: `ProjectDirs::from("com","holopengin","instantjpdict")` data dir;
  legacy migration checks `com/org/net` + `Example/accessibility_daemon`
  (`src/main.rs:46-65`). `settings.json` and `dictionary.sqlite` live alongside
  data dir; assets resolved from exe-relative `assets`, `$APPDIR/assets`,
  `$APPDIR/usr/bin/assets`, `./assets` (`src/main.rs`).
- Capture uses KWin `org.kde.KWin.ScreenShot2` on session bus over pipe/fd;
  unauthorized returns trigger desktop-file registration
  `net.local.instantjpdict.desktop` (`$XDG_DATA_HOME/applications`) with
  `X-KDE-DBUS-Restricted-Interfaces=org.kde.KWin.ScreenShot2`, then retries
  (`src/capture.rs:1-130,322-387`).
- `--setup-capture` writes desktop file and registers KDE global shortcut
  `X-KDE-GlobalAccel-CommandShortcut` default `Meta+Print`, fallback
  `Ctrl+Alt+S` when taken; AppImage compatibility alias included
  (`src/capture.rs:39-63,393-560,562-680`).
- Capture files: `$XDG_RUNTIME_DIR/instantjpdict/captures` (fallback
  `<data_dir>/captures`), prefix `instantjp_capture-<epoch_ms>.png`, prune
  files older than 24 h (`src/capture.rs:24-25,61-63,274-303`).
### 2.6 CLI flags
- `cargo run` opens launcher/settings; `--help` / `-help` / `/?` prints usage
  (`src/main.rs:108-114`); `--setup-capture` (`:115-147`); `--capture`
  (`:148-150`); `--headless` with lines+sidecars for dirs/images
  (`src/main.rs` args).
- Image/OCR options: `-f/--font`, `-v/--vert`, `--hybrid`, `-b/--batch-size`,
  `--det-thresh` clamped 0.01–0.99, `--det-unclip` clamped 0.0–5.0
  (`README.md`; `src/main.rs` parser).
- Rune tooling flags listed in §2.2; unknown args fall through to image open
  or error per parser (`src/main.rs:106-170`).
## 3. Shared behavior & parity rules
### 3.1 Canonical settings schema & defaults
- One shared JSON schema `jpdict-core/src/app_settings.rs`; Android facade
  `SettingsStore` (`SettingsStore.kt:13-220`), PC load/save atomic
  (`AppSettings::load/save`).
- Defaults: `overlay_font="sans"` (serif option, normalized unknown → sans),
  `furigana_filter=false`, `furigana_filter_camera=false`, `pitch_accent=false`,
  `first_run_complete=false`, `show_overlay_diff_button=false`,
  `double_tap_zoom=false`, `blank_gaps=true`, `overlay_screenshot_alpha=0.7`,
  `screen_text_mode="ocr"` (`ocr`/`auto`/`nodes`),
  `manual_lookup_mode="jp_to_en"` (`en_to_jp`); OCR tuning `det_thresh=0.25`,
  `det_unclip=0.70`, `x_overlap=0.40`, `rec_squish=0.5`,
  `det_rotated=true`, `box_placement_cap=true`, `det_long_side=960`,
  `crosshair_gap=0.02`; gamepad `layout_swap=false`,
  `global_shortcut_enabled=false`, `delay_ms=500` (clamp 100..1000),
  `rate_hz=20` (clamp 1..60) (`jpdict-core/src/app_settings.rs:45-230`).
- Missing key → default, unknown object key ignored, malformed/absent file →
  defaults, save atomic write (temp + rename) (`app_settings.rs`); Android
  clamps screenshot alpha 0..1, screen mode fallback `ocr`, manual mode fallback
  `jp_to_en`, delay/rate clamps (`SettingsStore.kt:115-195`); PC clamps ranges
  in settings handlers (`src/settings_window.rs:306-367`).
### 3.2 Lookup & search ranking
- Normalization: trim, lowercase, collapse whitespace, cap 64 chars
  (`jpdict-core/src/data/gloss.rs`).
- Gloss search: FTS5 `dictionary_gloss_fts` external-content over
  `dictionary_gloss` with triggers; query tokens prefix-AND max 8 alnum;
  candidate limit 2000, result limit 50, accurate limit 256, rebuild batch
  4000; fallback scan when FTS empty or <3 results; ranking exact whole line/
  quote (3) > whole word (2) > substring (1), earlier sense and offset ratio
  then popularity; built-in dictionaries excluded from gloss index
  (`jpdict-core/src/data/gloss.rs:1-230`; `data/db.rs` schema).
- Japanese/English lookup: shared manual lookup input scope and `lookup.rs` /
  `lookup_core.rs`; deinflection chains, kanji/onyomi/kunyomi second pass,
  cross-dictionary merge with priority order, alternatives/OOV/gap-candidate
  detection, redirect BFS max 3 hops, lookup cache LRU 24 and lookup window 20
  (`jpdict-core/src/lookup.rs:1-220`, `lookup_core.rs:1-200`,
  `manual_lookup.rs`, `overlay_session/mod.rs`).
- Lookup result cards include term, reading, dictionary name, senses, pitch
  positions when pitch enabled, bookmark key/saved state; copy targets follow
  entry term (`overlay/copy_targets.rs`).
### 3.3 Bookmarks identity, storage & CSV
- Natural identity `(kanji, reading, dictionary_name)` with unique index
  `idx_bookmark_key(kanji,reading,dictionary_name)`; `INSERT OR IGNORE` toggle
  returns saved/removed; snapshot plain `definitions_text` at save time
  (`jpdict-core/src/data/bookmarks.rs:20-210`; `data/db.rs`).
- Ordering by `created_at` then row id; UI sort newest/oldest; removal by key
  (`data/bookmarks.rs`).
- CSV header `kanji,reading,dictionary,definitions,added_at`, RFC4180 escaping,
  ISO UTC timestamp; filename `instant-jpdict-bookmarks-YYYYMMDD-HHMMSS.csv`
  (`data/bookmarks.rs`).
### 3.4 Overlay session semantics
- Pure session state machine `jpdict-core/src/overlay_session/mod.rs`; host
  Android `OcrOverlayStateController.kt`, PC `src/viewer.rs` and
  `jpdict-ui/src/overlay.rs`.
- Layer close precedence: manual lookup → alternatives → lookup → overlay;
  `CloseOverlay` only when nothing open; tap outside equals `close_layer`;
  `close_panel` no-op when closed; manual action opens alternatives then marks
  `manual_active` (`overlay_session/mod.rs:397-535,1188-1280`).
- `select_alternative` / `update_character` rewrite glyph text, store override,
  re-rank blank-gap alternatives, mark nav graph dirty, re-run lookup at anchor
  emitting `RequestLookup` on cache miss; gap placeholders materialised only
  when `blank_gaps` enabled (`overlay_session/mod.rs:652-790`;
  `blank_gaps`).
- `refit` maps boxes/quads and resets selection/panel/lookup; same-size
  identity refit is no-op (`overlay_session/mod.rs:1390-1470`;
  `overlay/image_refit.rs`).
- Double-tap toggle: rest threshold 1.05, toggles 1.0 ↔ 2.5 around tap point,
  pinch clamp 0.5–5.0, 200 ms animation (`overlay/double_tap.rs:9-25`).
- Gamepad: layout swap resolves A/B, handled-key filter, navigation directions,
  repeat interval `max(16, 1000/rate)`, repeat delay 100..1000 ms
  (`overlay/gamepad.rs`; `OcrOverlayStateController.kt:660-680`;
  `src/viewer.rs:860-866`). Android global L1+R1 shortcut has 1.5 s cooldown
  (`OcrAccessibilityService.kt` key handler).
- Copy targets: labels `lookup-highlight`, `lookup-headword`,
  `lookup-character`; lookup header offers highlight copy and word copy
  (omitted when empty/same); neighbour long-press offers highlight, character
  (omitted if same), headword; confirmation `<value> copied`
  (`overlay/copy_targets.rs`; `src/viewer.rs:104-115`).
- Overlay status/loading/toast: status strings and 2 s toast expiry driven by
  snapshot JSON (`rune_overlay/src/lib.rs:477-577`; `src/viewer.rs` status
  handling; `OcrOverlayStateController.kt:299-320,483-505`).
### 3.5 Diff view & glyph colors
- Palette exact: OCR `#FF7777`, screen/tree text `#FFA500`, highlight/selected
  `#FFFF00`, diff OCR pure red `#FF0000` (`jpdict-ui/src/theme.rs:30-51`;
  Android `OverlayBackdrop.kt`, `OverlayDiff.kt`, `OverlayFont.kt`).
- Diff pixels (`jpdict-ui/src/glyph.rs:168-204`): compute average luma; if
  page average ≥0.5 treat as light page, else dark page; ink = `1-luma` on
  light, `luma` on dark; output white paper `255-ink*255` with blue channel 255
  `[paper,paper,255,255]`; pure red glyphs multiplied over it show black on
  agreement and red/blue on disagreement; `diff_pixels` wraps `blue_scan` into
  `Pixels`.
- PC toggles diff only when diff button enabled, building it lazily from source
  RGBA; Android equivalent is `ensure_diff_image` (`rune_overlay/src/lib.rs:511-518`;
  `src/viewer.rs:464-475`).
### 3.6 Image share fit / refit / rotation
- Fit-centre placement and bounded crop, EXIF upright orientation handling,
  rotation re-compose math shared in `jpdict-core/src/overlay/image_refit.rs`
  (ported from mobile `ImageShareInput.kt`/`ImageRotation.kt`).
- Android share/camera handoff uses `FILL_CENTER` centered preview crop or
  `FIT_CENTER` full frame, bounded decode, captures in cache with pruning,
  `FileProvider` authority; rotation re-composes and refits OCR boxes via
  shared mapping (`ProtoCameraActivity.kt:1244-1560`;
  `ShareImageActivity.kt:92-530`; `RuneShareModel.kt`; `image_refit.rs:1-280`).
- PC viewer reload (`prepare_for_reload`) clears results/panels and maps old
  geometry on resize; no persistence of OCR results required across restart.
- Rune host surface rebuild: `RuneSurfaceEpoch` waits for active overlay;
  recreate listener reset on resume/pause; snapshot re-sent after attach
  (`MainActivity.kt:80-123`; `ShareImageActivity.kt:530-670`).
### 3.7 Performance requirements
- Lookup window 20, LRU cache 24, candidate limit 2000, FTS result limit 50,
  accurate limit 256, rebuild batch 4000, query length cap 64
  (`overlay_session/mod.rs`, `data/gloss.rs`).
- OCR lazy engine initialization (first overlay shows loading), OCR runs off UI
  thread; Android previews cropped lazily and bitmaps recycled when idle;
  capture crop bounded long side ~0.9 MP re-encode (`ProtoCameraActivity.kt`;
  `ShareImageActivity.kt`; `OcrOverlayStateController.kt`).
- Large nav graphs: `MAX_NAV_BOXES=20000`, `MIN_NAV_BOXES=5`; lookup window
  filters U+3000; shared pure Rust rules keep Android/PC parity
  (`overlay_session/mod.rs`; `image_refit.rs`).
### 3.8 Known edge cases & platform seams
- DB schema fresh version 1, no migrations: opening mismatched schema drops and
  recreates; dictionaries delete cascades; bundled dictionaries cannot be
  deleted (`jpdict-core/src/data/db.rs`; `src/settings_window.rs:269-283`).
- Importer: Yomitan ZIP, title from `index.json` else filename; declared title
  replaces existing same-title dictionary (including built-ins); progress
  counts banks and term/kanji/tag order; interrupted import leaves partial row;
  built-in imports skip gloss rows (`data/importer.rs`; `data/bundled.rs`).
- Bundled install: only `kanjium_pitch_accents.zip` (catalog id
  `kanjium-pitch-accents`), idempotent by stable title family, blocks if user
  already imported family, replaces catalog-id row lacking built-in marker
  (`data/bundled.rs`).
- Download/verify: exact byte size + SHA-256 verification, strict catalog
  schema (https URLs, positive bytes, lowercase sha256, no
  `/releases/latest/`), `User-Agent: InstantJPDict/1.0 (dictionary catalog)`;
  catalog install detection by id/base-title family (`data/download.rs`,
  `data/catalog.rs`).
- Screen-text routing: `ScreenTextPlan::plan` routes detected boxes against
  tree nodes (`ocr`/`auto`/`nodes`), most-specific centre-inside match,
  recovered nodes appended/ink-filtered, vertical boxes excluded, fullwidth/
  halfwidth extents + ASCII kana ranges; `ScreenTextInk` 8×4 spread min 24,
  dark floor 16 (`screen_text.rs`).
- Platform seams preserved: Android accessibility permissions / intents /
  FileProvider / SAF / CameraX / accessibility tree; PC KWin capture /
  KDE global shortcut / XDG runtime captures / rfd dialogs / wgpu/Rune window;
  shared core remains platform-free and no backwards compatibility for old DB
  or settings files is required.
