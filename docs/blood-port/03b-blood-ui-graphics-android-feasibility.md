# 03b — Blood UI/graphics/Android feasibility and required extensions

This is the implementation-feasibility companion to `01` (capability inventory).
Verified against Blood `v0.0.22` (release commit `0d07ddcf`; installed CLI
`0.0.22 #22a8a91f`) (`pkg/ui`, `pkg/ui/android`, `pkg/ui/desktop`,
`docs/guide/ui.md`, `pkg/ui/AGENTS.md`). The earlier draft was checked against dev
`b2863773`; dev-only APIs absent from `v0.0.22` are excluded.

## 1. What Blood UI gives us directly

- **Retained `ui` engine**: `ui.app.run` / `Runner`, `ui.Scene<Msg>`, `ui.View<Msg>`,
  message enums + `ui.Cmds`, keyed tree retention, memoization, springs/motion tokens,
  `ui.kit` widget set, `ui.tokens` light/dark themes, `ui.FakeShell`/`Window.headless`/
  `OutlineText`/Tape for deterministic headless tests, layout audit/lint.
- **Layout**: column/row/stack/scroll/grid/virtual list, flex/grid sizing, padding/gap,
  align/justify, wraps via text nodes; no absolute coordinates in `Box`.
- **Immediate painting**: `View.paint_rect` (positioned quads) and `View.paint_text`
  (`PaintText { at: Rect, color, font, pin_x/y, trim_cap, shift_x/shift_y, fade_y }`;
  no per-mark `scale` field in `v0.0.22`) draw arbitrary positioned text marks attached
  to an open group without retained nodes/accessibility. Glyph size comes from
  `Font.size_pt`/`Font.scale`. This is the key building block for the OCR glyph layer
  (per-character boxes, color, font size, selection highlight via paint_rect) and
  preview labels.
- **Images**: `Window.upload_image/replace_image/release_image`, `View.image`;
  external textures via `upload_external`/`bind_external`; screenshot/read_pixels for
  tests and headless rendering; `pkg/image` pure-Blood decoders/encoders/resample/diff
  for offline assets and golden comparisons.
- **Input/touch/IME/accessibility**: pointer/hover/drag/wheel/pinch/key/focus,
  `on_input` capture, `on_drag`, `on_click`, `on_key`, `v.key`, Android BloodView
  native touch/scroll/fling/pinch/IME/keyboard/gamepad/Back (`REQ_BACK`/Escape;
  interactive predictive-back preview is dev-only, not in `v0.0.22`) and TalkBack
  projection layer; desktop left-button pointer/keyboard/IME/field editing.
- **Hosts**: desktop `SurfaceMode` (Standard/FloatingPanel/OverlayHud/Headless),
  multi-window, per-window fonts (`Window.font`; Linux accepts font-file path), clipboard
  text, screenshot/read_pixels, optional Wayland layer shell; Android `ui.android`
  Activity/BloodView host with C23 Vulkan/text/image store, font asset slots, snapshot
  restore, `EV_EXTERNAL`, `EV_EDGES` (animated insets API 30+), `EV_TEXT_SCALE`,
  `EV_PINCH`, `REQ_CAPTURE`, reader/editor callbacks (`ui.android.Editor`); macOS/Windows
  `ui.desktop` file dialogs/clipboard images/notifications.

## 2. Gaps requiring design/upstream work

| Need | Gap today | Recommended approach |
|---|---|---|
| Tilted OCR glyphs / rotated lines | No rotation on `PaintText`, images or nodes; `v0.0.22` has no `Style.scale`/anchor or `PaintText.scale` (dev-only) | Add a rotation/transform to `PaintText`/text GPU run (angle field/homography) in Blood (`pkg/ui/gpu` + Android/desktop shaders), or render tilted line glyphs via a custom GPU pass in `packages/ui`/native; upright glyphs use `paint_text`. Horizontal glyph boxes remain exact hit-test geometry in Blood. |
| Node/group zoom & pan transform | No `Style.scale`/anchor or node translate in `v0.0.22` | Keep camera/zoom state in Blood and transform geometry/composite images (as current app does); add a Blood transform primitive only if needed for animation parity. |
| Android Back / predictive back | `v0.0.22` has `REQ_BACK` + Escape delivery; no interactive preview (`REQ_BACK_PREVIEW`/`EV_BACK`/`BACK_*` dev-only) | Current manifest sets `enableOnBackInvokedCallback=false`, so Escape-style Back matches parity; if interactive preview is required, add upstream. |
| Diff view multiply | Only straight-alpha sRGB blending; no multiply blend mode | Either (a) add a `multiply` blend flag to text/image GPU primitives in Blood (all hosts), or (b) composite blue-scan screenshot + red OCR text into an RGBA image in Blood/`pkg/image` (or host) on toggle/OCR update and upload one image. Option (b) avoids shader forks but needs CPU cost validation (1080×2400) and image-store budget. |
| Rich entry cards: ruby, mixed runs, inline CJK wrap, tables, examples, pitch line | Simple text runs only; no styled spans/ruby/inline flow | Build a small layout layer in `packages/ui`: manual line breaking using `measure_text` + `row`/`text`/`stack` (as current `jpdict-ui::entry` does with Rune), ruby as stacked two-text columns, tables as grids/rows, example boxes as bordered columns. If that is too slow/messy at full card fill, extend Blood text nodes with inline spans/ruby (upstream) rather than thousands of nodes. Golden-test wrapping with the bundled Noto fonts. |
| Horizontal neighbour strip scrolling | `View.scroll` is vertical-only (`scroll`/`scroll_x` not in Blood View API docs; check `pkg/ui/view.blood` has only `open_scroll`) | Use `on_drag` + fixed-width clipped row (`clip_children` + manual `shift_x` via a container? nodes have no translate) or add horizontal scroll viewport/offset support to Blood `Kind.Scroll`; alternatively wrap neighbour chips into multiple rows/vertical column. Adding horizontal scroll to Blood is likely cleanest for parity. |
| Rich panel layout & anchors | No absolute positioning, no per-node offset outside stack alignment | Use `stack` + `align`/`justify`/fixed sizes for sheets/panels; glyph boxes use `paint_rect`/`paint_text`. For sheet animations, `Style.transition`/springs animate layout/opacity; manual inline pass ensures same design. |
| Android accessibility overlay Service | `BloodView` documented for Activity content, not `WindowManager` `TYPE_ACCESSIBILITY_OVERLAY`; SurfaceView default opaque | Stage 0 spike: add `BloodView` to Service WindowManager, ensure transparent surface (`PixelFormat.TRANSLUCENT`/setZOrder), WindowInsets/IME/Back/focus work (`EV_EDGES` for animated insets; no `EV_IME` in `v0.0.22`; Back via `REQ_BACK`/Escape); if not, add a supported service-overlay mode/Java host wrapper around `ui.android` C/JNI. Keep Kotlin service/activity for OS APIs. |
| Android image store limits | ≤1024 images / 16 MiB total | For 1080×2400 RGBA (~10.4 MB) screenshot + diff/preview, release replaced images and tile/limit uploads; extend `image_store.h` budget upstream if needed. |
| Android x86_64 emulator | Only `android-arm64` build target | Add x86_64 target upstream or test on arm64 emulator/devices; plan CI accordingly. |
| Right-click copy menu (desktop) | Linux/Windows native shells deliver only left-button mouse; macOS forwards right-click to AppKit only | Bind copy menu to keyboard/Shift+click/long-press, or extend Blood desktop shells to forward secondary clicks. |
| Linux file dialogs/notifications/clipboard image | `ui.desktop` Linux backend is a stub (`Unsupported`) | Implement Linux backend via XDG Desktop Portal D-Bus (file chooser, notifications, clipboard read/write) in a small C/Blood shim or upstream `ui.desktop`; mac/win already supported. |
| Linux KWin capture/global shortcut | No D-Bus/KWin API in `pkg/ui` or Blood packages | Small C/Blood FFI helper using libdbus/`gdbus` for `org.kde.KWin.ScreenShot2` and `org.kde.kglobalaccel`; keep desktop-file auth/retry logic ported from `src/capture.rs`. |
| Desktop fonts | System/face-slot fonts; Linux accepts file path with `/` in spec; Android assets via `ui.android.font` | Ship canonical NotoSansJP/NotoSerifJP files: Android asset path, desktop `Window.font` file paths; verify face weights/wrap metrics; fallback if macOS/Windows need bundled-font host support (extend Blood host). |
| Desktop custom drop / JXL / codecs | `pkg/image` lacks JPEG XL; file drop on Linux/Windows native shells needs verification | Keep JXL decode optional via C libjxl seam or restrict format list; validate drop event support, otherwise add host shim. |
| Linux accessibility | Blood Linux compiles a11y off; Wayland lacks IME; horizontal scroll dropped | Document parity limits; current PC Linux has limited a11y expectations, but confirm; Android TalkBack works through BloodView. |

## 3. Android host feasibility (concrete)

- **Activity/BloodView mode (recommended for app screens/camera/share/manual):**
  compile `pkg/ui/android/java/org/bloodlang/ui/*.java` with the app (min SDK 28,
  compile SDK 30+, R8 `-keep class org.bloodlang.ui.BloodView { native <methods>; }`).
  Use `-DBLOOD_ANDROID_VIEW` with the C23 host sources; export `JNI_OnLoad` that calls
  `blood_android_register_view(vm)`; in each Activity `System.loadLibrary("jpdict")`,
  construct `BloodView`, set stable id, call `setContentView`. The Blood cdylib package
  exports `blood_android_open/close/event/snapshot/editor/reader` via `@export` and
  compiles the C host (`native_activity.c`, `vulkan_android.c`, `vulkan_text_android.c`,
  `text_android.c`, `text_atlas_android.c`, or view_jni path) alongside Blood code.
- **Overlay service mode (main risk):** current app renders the accessibility overlay
  in a Service-owned full-screen `WindowManager` window (`TYPE_ACCESSIBILITY_OVERLAY`,
  `FLAG_LAYOUT_NO_LIMITS`, translucent) with a `RuneView` SurfaceView + IME; share is an
  Activity with `BloodView`. BloodView's `open(Context, ...)`/surface/input pipeline
  uses standard View APIs and `Context`; it is plausible to add it to WindowManager from
  the service, but not documented or tested. A Stage-0 spike must check: SurfaceView
  format/alpha, `WindowManager.LayoutParams` focus/soft input, `WindowInsets`/IME
  animation callbacks in a service window (`EV_EDGES` on API 30+; no `EV_IME`
  per-sample event in `v0.0.22`), Back key delivery (`REQ_BACK`/Escape; current manifest
  opts out of predictive back), TalkBack projection, tap-drag vs scroll, screen capture
  timing, overlay teardown/recreate. If changes are needed, keep them in the unified
  repo's `apps/android/host/` (or contribute upstream); the shared Blood model/UI stays
  identical.
- **Platform code kept**: `OcrAccessibilityService` (capture/takeScreenshot, node tree
  reading, key filtering, overlay window lifecycle), CameraX Activity, Share/Manual
  Activities (intents, SAF, EXIF/compose/preview crops, clipboard via Android APIs),
  crash/feedback, permissions/shortcuts/manifest/Gradle, and `BloodView`/editor/reader
  Java bridge. All state/lookup/geometry/formatting/UI now come from Blood packages.
- **Fonts/text**: register `fonts/NotoSansJP-Regular.ttf` / `NotoSerifJP-Regular.ttf`
  assets via `ui.android.font(handle, face, "fonts/...ttf", weight, false)` in the
  first event; use user/system face slots for serif/sans; use `ui.android.Editor`,
  `EV_TEXT_SCALE`/`ui.android.scaled_size` for native fields; Android's
  Paint/Typeface text engine provides CJK shaping/ruby layout via Blood's text APIs.
- **Build**: `blood build jpdict.android --emit cdylib --target android-arm64 -o
  libjpdict_blood.so`; Gradle task compiles/links Java/Kotlin host + packages lib +
  ncnn/kana prebuilt libs + assets + fonts; 16 KiB alignment check; R8; release
  signing identity preserved.

## 4. Desktop host feasibility (concrete)

- Linux is the current PC target: Blood `ui.app`/`ui.Window` on Linux needs Clang 19+,
  Vulkan driver, wgpu-native v29 headers/lib, Wayland/XCB/xkbcommon/HarfBuzz/FreeType/
  Fontconfig dev packages (see `pkg/ui/README.md`). Use `SurfaceMode.Standard` for the
  viewer/launcher/settings and `SurfaceMode.OverlayHud`/`FloatingPanel` (Wayland layer
  shell or window) for any overlay-like viewer; test X11 vs Wayland.
- **KWin capture/shortcut**: implement a C/Blood helper (libdbus-1/GDBus or GLib DBus)
  calling `org.kde.KWin.ScreenShot2.CaptureActiveWindow` with socketpair fd and
  `org.kde.kglobalaccel.SetPresent`; port desktop-file auth/`X-KDE-DBus-Restricted-
  Interfaces`, retry/error messages, capture path/pruning, `--setup-capture` and
  `--capture` CLI semantics. No Rust/zubs.
- **Files/dialogs/clipboard**: Blood `Window.clipboard_read/write` for text; desktop
  file open/save pickers need Linux portal shim (or `rfd` replacement in C), drag-drop
  host event verification, notifications if kept.
- **Fonts**: `Window.font(FACE_REGULAR, "/path/to/NotoSansJP-Regular.ttf", 400)` etc.
  Linux text_linux treats spec containing `/` as a font file; confirm weights/serif
  slot mapping and packaged font path in AppImage/desktop install.
- **macOS/Windows**: `ui`/`ui.desktop` already cover native windowing/fonts/dialogs/
  clipboard; only KWin-specific capture/shortcut is Linux. First release can target
  Linux parity and keep macOS/Windows buildable via Blood host with platform-specific
  capture seams later.

## 5. UI/overlay test strategy on Blood

- Pure UI state/render tests: `blood test` + `ui.Window.headless(.Dark)` /
  `ui.FakeShell {}` / `ui.OutlineText {}` / `ui.Scene` step + `ui.engine.encode_gpu`
  assert node tree, styles, text runs, paint_text/rect bounds and `ui.lint_layout`/
  `ui.audit_frame_panes` (overflow/contrast/occlusion).
- Golden images: `Window.screenshot(path)` or `read_pixels` + `image.diff(expected,
  actual, DiffOptions.within(n))` (`pkg/image`) for entry cards (ruby/pitch/examples/
  tables), overlay portrait/landscape/diff/alternatives/neighbours/manual row, and app
  screens in light/dark; keep pixel-goldens small/stable and compare to current Rune
  snapshots where possible.
- Input simulation: headless `pointer_down/move/up`/touch APIs + message dispatch to
  test drag tracker, tap glyph nearest-centre, sheet side choice, scroll/pan, bookmark/
  copy actions; Android instrumented/device tests for overlay service, IME, share,
  camera, accessibility reader projection, gamepad keys.
- Performance budgets: `blood profile` / `ui` warm-frame heap-allocs and frame timing;
  OCR/dictionary benches in shared packages; measure image upload/diff composite.
