# 01 — Blood UI / native host capability inventory (for InstantJPDict port)

Verified against Blood `v0.0.22` (release commit `0d07ddcf`; installed CLI
`0.0.22 #22a8a91f`) in `/tmp/opencode/blood` (checked out at tag `v0.0.22`):
`pkg/ui`, `pkg/ui/android`, `pkg/ui/desktop`, `pkg/ui/linux|mac|win|ios`,
`docs/guide/ui.md`, `pkg/ui/README.md`, `pkg/ui/AGENTS.md`. The earlier draft was
checked against dev `b2863773`; dev-only APIs absent from `v0.0.22` are excluded.
This document is the capability/gap map for replacing `jpdict-ui` + `rune_overlay` +
PC Rune viewer/screens.

## 1. Programming model and layout

- **App loop**: `ui.app.run(title, w, h, state, draw, on) -> u8` or multi-window
  `ui.app.Runner` (`window`, `window_with`, `on_close`, `on_change`, `every`, `at`,
  `fd`, `frame`). Low-level `ui.Scene<Msg>` / `ui.Window.open` also exposed.
  `draw(s, mut v: ui.View<Msg>)` builds the tree; `on(mut s, msg, mut cmds)` updates
  state and emits `ui.Cmds` (`send`, `after`, `focus`, `animate`, `push`, `quit`,
  `fullscreen`).
- **Retained slab frame engine** (`pkg/ui/slab`): declare → layout → paint → present;
  keyed retention, memoization (`col_rev`/`row_rev` + `begin_memo`), hot state caches
  strings, and `@budget(max_heap_allocs: 0)`-checked warm frames. `ui.FakeShell`,
  `ui.Window.headless`, `ui.OutlineText` give deterministic headless frames.
- **Containers** (`View.open_*`/scoped blocks): `col`, `row`, `stack`, `scroll` (vertical
  only), `grid` (fixed/fr/auto tracks), `list` (virtual list window with explicit
  heights), indexed variants (`row_ix`, `col_ix`, `stack_ix`, `*_at`), auto-keyed
  `vstack/hstack/zstack`. All containers are flow layout; **there is no absolute
  positioning or per-node translate/rotate**. `stack` overlays children with alignment
  only; positioning arbitrary per-char glyphs requires `paint_text`/`paint_rect`/canvas or
  an engine extension (see §4).
- **Sizing** (`ui.Sizing::Fixed/Fill/Hug`, `ui.Box`): `w/h/min/max`, `gap`, `align`
  (Start/Center/End/Baseline), `justify`, `pad`; defaults `w: Fill, h: Hug`. No absolute
  x/y or transforms.
- **Style** (`ui.Style`): pad, radius/per-corner radii/squircle/capsule/circle, border,
  bg/hover_bg/pressed_bg, border/text colors, font, text_align, text_trim, subtree
  `opacity`/hover/pressed opacity, shadow (blur/dy/alpha), gradient, clip_children,
  transition (`Inherit`/`Snap`/curve or `animate`), FLIP springs, fade_enter/fade_exit,
  overlay + `blocks_input`, frost/glass (macOS only), vibrancy. **No node transform
  (rotation, shear, or uniform/non-uniform scale) and no anchor/direction fields in
  `v0.0.22`** (`Style.scale`/`anchor_x`/`anchor_y`/`direction` are dev-only).
- **Themes/tokens**: `ui.tokens.Theme.Dark` / `.Light` (token table/semantic colors,
  typography, motion tokens); `pkg/ui/theme_scope`, `ui.kit` takes `.Dark`/`.Light` or
  custom themes; `ui.Color` is linear RGBA with `srgb`, `over_srgb`, `mix_srgb`, alpha
  helpers. A mobile-derived custom theme/token layer is straightforward to build on
  `ui.Token`/`Style` without forking the engine.

## 2. Text, fonts, rich content

- **Basic text**: `View.text(key, text, style)` (`single-line`/wrapped by node height;
  Linux comment: single line is centred/ellipsis on overflow; a run taller than
  `2.2 * size_pt` takes the wrapped multiline path unless `text_trim: .Cap`),
  `View.text_box(key, text, w, h, style)`, `View.label`/`label_styled`, `View.item`.
  `View.measure_text`/`measure_bytes` query host advances; `ui.Font` holds
  `size_pt`/`scale`, face slot (`FACE_REGULAR/MEDIUM/SEMIBOLD/BOLD/MONO/LIGHT/
  TABULAR_MONO`, or registered `FACE_USER+`), alignment. Wrapping is layout-managed —
  there is **no built-in rich-text run/span API, no inline ruby above base, no per-word
  style runs in a paragraph**, and no public canvas-text call. Rich dictionary cards
  (ruby, mixed style runs, inline CJK kinsoku flow, example boxes, tables, pitch lines)
  must be composed from Blood layout primitives + `measure_text` (row-per-line,
  ruby as two stacked texts, etc.) or require extending Blood's text node to support
  styled spans/ruby; verify baseline/metrics and wrapping/ellipsis behaviour with the
  canonical fonts.
- **Fonts**: desktop fills face slots via `Window.font(face, spec, weight)` (and
  `Runner.font`/`set_fonts`); Linux `text_linux.c` accepts a **font file path when the
  spec contains `/`** (FreeType/Fontconfig/HarfBuzz), otherwise family lookup. Android
  loads asset fonts through `ui.android.font(handle, FACE_*, path, weight, italic)`
  (Typeface.Builder; assets must be uncompressed TTF via `aapt2 -0 ttf`); system face
  stays a fallback. So canonical NotoSansJP/NotoSerifJP can be registered on both
  platforms (Android asset path; desktop absolute packaged file path), though desktop
  font-file path handling must be verified per OS shell (macOS/Windows use their own
  font stacks).
- **Text fields/IME**: `View.field` (simple), `View.text_field` (`ui.TextField` with
  undo/selection/IME composition), multiline `View.editor`/`SharedDocument`
  (`ui.doc`); Android native `BloodEditor` + `ui.android.Editor` handles soft keyboard,
  composing, selection handles, clipboard, text scale (`EV_TEXT_SCALE`/`scaled_size`)
  and insets/IME via `EV_EDGES` (reported during API 30+ insets animations; `v0.0.22`
  has no separate `EV_IME` per-sample event). Desktop field editing/key handling is
  built in.
- **No rich document renderer** (`ui.doc` is a plain UTF-8 edit buffer); rich entry
  rendering is app-level.

## 3. Widgets / components

`pkg/ui/kit` supplies ready controls styled by theme: buttons (`ui.kit.button` with
`ButtonStyle{kind: Primary/Tonal/...}`), `icon_button`, `switch`/`switch_compact`,
`checkbox`, `radio_row`, `slider`, `select`, `menu`, `popover`, `tabs`, `segments`,
`accordion`, `avatar_*`, `badge`, `card`, `dialog`, `divider`, `drawer`, `progress`
bar/meter, `skeleton`, `spinner`, `rolling_number`, `toast`, `tooltip`, plus
`field`/`rolling_number`. Core primitives (`View.button`, `toggle`, `rect`, `space`,
`image`, `canvas`, `text`, `field`) allow custom widgets. Existing `jpdict-ui` widgets
(circle icon button, tag chip, panel header, switch/radio/slider, chips, progress bar,
list row, card/section, modal scrim, toast, disclosure, FAB) map to `ui.kit` or small
Blood custom views; visual tokens from the current mobile Rune UI need porting to a
custom Blood theme/layout constants (colors/radii/typography/sheet sizes).

## 4. Graphics capabilities and gaps

- **Images**: `Window.upload_image/replace_image/release_image(rgba,w,h) ->
  ImageId`; `View.image(key, size, image)` / `image_styled`; external textures
  (`upload_external`/`bind_external/clear_external`). Android store (`image_store.h`)
  retains up to **1,024 images / 16 MiB total** of straight-alpha RGBA8; upload/release
  per active event handle; high-res screenshots + diff image can exceed 16 MiB, so
  tile/release/extend or use external texture path. Android Vulkan renderer draws
  quads, triangles, images, strokes, icons then text per layer/band; desktop Linux
  wgpu (requires wgpu-native v29), macOS Metal, Windows D3D12.
- **Immediate marks**: `View.paint_rect(PaintRect)` (positioned styled quad inside an
  open row/col/stack before children), `View.paint_text(text, PaintText { at: Rect,
  color, font, pin_x/pin_y, trim_cap, shift_x/shift_y, fade_y })` — positioned text
  marks (glyph size via `Font.size_pt`/`Font.scale`; no per-mark `scale` field in
  `v0.0.22`) with no retained nodes/accessibility. These can draw arbitrary
  per-character glyph boxes and colors (OCR overlay) **except rotation/tilt**, and they
  are clipped/banded/culled like children.
- **Canvas**: `View.canvas(key, size, paint)` with `ui.canvas.Ctx` stroked lines,
  quad/cubic Bezier, arcs/rings, triangles (`tri`, `tri_solid`, `View.tris` for larger
  meshes), alpha/clip/overlay; limits 256 strokes / 128 triangles per `Ctx` (use
  `View.tris` beyond; overflow reported by lint). **No text primitive in canvas**, no
  blend mode selection beyond standard sRGB alpha compositing.
- **No blend modes** (`multiply`, `screen`, etc.) in the GPU ABI/encoder; the OCR diff
  view (blue-scan screenshot + pure-red transcription multiplied so overlaps cancel)
  must either get a Blood `paint_text`/image blend-mode extension or be composited
  into a new RGBA image in Blood/`pkg/image` on toggle/OCR update (CPU recomposite cost
  to validate; image store limit applies).
- **No rotation/transform on text or images**, and no `Style.scale` or `PaintText.scale`
  in `v0.0.22`; tilt-rotated OCR lines / rotated glyphs need a Blood primitive
  extension (rotated text/image runs) or a custom GPU/host pass; vertical glyph forms
  can use shared Unicode vertical-form mapping (as current code already does) plus
  per-char boxes.
- **No GPU-only capture-to-texture pipeline** exposed to apps; `Window.screenshot(path)`,
  `Window.read_pixels(dst)`, headless screenshots exist for tests/goldens.
- **Shadows/blur/glass**: simple shadow params; macOS-only frost/glass; Linux/Windows
  no blur. Not critical for jpdict.

## 5. Input and interaction

- Pointer hover/press/click/drag/wheel/magnify (pinch)/rotate, keyboard (`KeyIn`,
  `Mods`, shortcuts `v.key`), focus/Tab traversal, IME/editing, accessibility actions.
  `View.on_click(msg)`, `View.on_drag(|DragEvent|->Option<Msg>)`, `View.on_input(|move
  InputEvent|->Reply<Msg>)` (capture/take/pass, local rect coordinates, key precedence),
  `View.on_key`, `Window.register_hotkey(id, key_code, mods)` (host support varies).
- Touch scroll/fling/pinch are handled by the runtime/host on Android; text fields
  integrate with native IME. **Linux/Windows native shells deliver only left-button
  mouse events** (AGENTS: right/middle dropped; macOS forwards right clicks to AppKit
  and ignores other buttons) — the current PC right-click copy menu will need a
  Blood extension or an alternative binding (long-press/Shift+click/key/context menu).
- Desktop drag-and-drop: `pkg/ui` `accepted`-style file drop exists on some native
  shells (`ui` window delegate), but Linux/Windows coverage must be verified against
  current Rune drop; otherwise keep a C host shim. `ui.desktop` handles file pickers/
  clipboard/notifications on macOS/Windows, Linux is a stub (see below).

## 6. Windowing / desktop / Android hosts

- **Desktop native shells** (`pkg/ui/{mac,linux,win}`): `SurfaceMode`:
  - `Standard` (titled resizable, min size, start_hidden, toolbar/tabbed options),
  - `FloatingPanel` (borderless floating panel, non-activating/activating/no-key,
    ignores_mouse, min size),
  - `OverlayHud` (transparent borderless shadowless non-key overlay HUD at status
    level across Spaces; ignores_mouse; never steals focus),
  - `Headless` (offscreen, scale 1x/2x, no OS window).
  `WindowLevel` (Normal/Floating/Status/PopUp/ScreenSaver), `set_visible`, `set_title`,
  `set_window_level`, `set_logical_size`, `set_min_size`, `set_theme`, `set_cursor`,
  `set_ui_scale`, `flush`, `close`; multiple windows (`MAX_WINDOWS=16`). Wayland layer
  shell via `open_layer` (`FloatingPanel`/`OverlayHud`; `WaylandOptions` keyboard/
  anchors/exclusive zone); X11/other hosts use `SurfaceMode` flags where supported.
  Desktop screenshot/read_pixels/measure_text/font/image upload/clipboard (text) exist.
- **Linux host**: compiles optional C sources (`shell_linux.c`, `wgpu_linux.c`,
  `text_linux.c`, `a11y_linux.c`, `protocols_linux.c`) linking optional Wayland/XCB/
  xkbcommon/wgpu-native/HarfBuzz/Fontconfig/FreeType/dbus-1. **Known gaps**: AT-SPI
  accessibility compiled off (`UI_LINUX_A11Y_ENABLED 0`), Wayland lacks
  text-input-unstable-v3 IME, horizontal scroll dropped on Wayland/X11, no
  `ui.desktop` Linux implementation, `wgpu-native` v29 + dev headers needed for GPU
  (headless tests work without GPU). KWin ScreenShot2/kglobalaccel D-Bus, file pickers
  and notifications are not in `pkg/ui`; need a small C/Blood helper for Linux.
- **macOS/Windows**: best-supported native hosts (Metal/CoreText/AppKit; Windows is
  experimental in 0.x, D3D12/DirectWrite/Win32, includes UIA). `ui.desktop` implements
  file dialogs, clipboard file URLs/PNG, notifications, URL open/reveal on
  macOS/Windows; Linux returns `Unsupported`.
- **Android (`pkg/ui/android`, `ui.android`)**:
  - Pure-Blood `Surface<Msg>` + `ui.Window` over C23 `AndroidApp.h`; two embedding
    models: (a) `NativeActivity` cdylib with `android/host/*.c` (native_activity.c,
    Vulkan renderer, text via Android JNI Paint/Typeface, image store, text atlas);
    (b) Java host: compile `org.bloodlang.ui/{BloodView,BloodEditor,BloodAccessibility}.java`,
    `-DBLOOD_ANDROID_VIEW`, `JNI_OnLoad` calling `blood_android_register_view(vm)`,
    construct `BloodView` in an Activity; requires compile SDK 30+, min 28, R8 keep
    native methods.
  - `BloodView` is a `FrameLayout` owning a `SurfaceView`, a dedicated render thread,
    `Choreographer` scheduler, touch/scroll/fling/pinch, keyboard/gamepad (arrows/Enter/
    Escape/Back), IME via `BloodEditor`/`ui.android.Editor`, insets/edge-to-edge
    (`EV_EDGES`, animated insets on API 30+; no separate `EV_IME` event in `v0.0.22`),
    Back via `REQ_BACK` reply bit and Escape delivery (interactive predictive-back
    preview `REQ_BACK_PREVIEW`/`EV_BACK`/`BACK_*` is dev-only, not in `v0.0.22`),
    snapshot/restore, `postEvent`/`EV_EXTERNAL` from any thread, `requestFrame`; text
    scale `EV_TEXT_SCALE`; touch capture `REQ_CAPTURE`; pinch `EV_PINCH`; screen-reader
    bridge (`BloodAccessibility`, `EV_ACCESS`/`EV_ACCESS_ACTION`, reader projection
    export, custom actions, scroll actions); font asset registration via
    `ui.android.font`; image uploads with 1,024/16 MiB cap. On API 36,
    `android:enableOnBackInvokedCallback="false"` is required to keep receiving Back
    as a key; the current app manifest already sets it.
  - **Not documented/tested as a Service overlay**: `BloodView` is designed for an
    Activity content view. Current app's accessibility overlay is a Service-owned
    `WindowManager` window (`TYPE_ACCESSIBILITY_OVERLAY`) with a translucent
    `SurfaceView`/RuneView and IME. Porting this needs a spike: adding `BloodView` to
    WindowManager from `AccessibilityService` (Context/lifecycle/insets/InputMethodManager
    assumptions), transparent SurfaceView format, and focus/IME/Back behavior
    (`REQ_BACK`/Escape; `EV_EDGES` for animated insets; no `EV_IME` in `v0.0.22`); if it
    does not work as-is, extend BloodView/host (or provide a thin Java `BloodSurfaceHost`
    using `ui.android` C/JNI with the same shared Blood model). This is a top risk.
  - Android build target: Blood currently exposes **`android-arm64`** only
    (`aarch64-unknown-linux-android28`, NDK clang, 16 KiB-clean cdylib); no
    `android-x86_64` target in `compiler/codegen/target_profile.blood`. Emulator/CI
    strategy must add upstream x86_64 support or run arm64 device/emulator only.
- **Process-wide host rule** (current Rune problem) disappears in Blood if each
  Activity/Service owns a `BloodView`/scene; still design lifecycle around Activity
  recreation/snapshot (`BloodView` supports saved snapshot round-trip).

## 7. Accessibility and testing

- **Accessibility**: roles are inferred from node kinds (Button/Text/Scroll/List/
  Heading via header, etc.), with `View.describe`/`describe_switch`/`describe_bytes`/
  `describe_u64` state/value flags, `View.decorative`, `View.shared`,
  `Window.flush_a11y/push_a11y` (`describe_heading` is not in `v0.0.22`); desktop host
  projects tree to OS a11y (macOS/Windows; Linux disabled); Android `BloodView`
  projects to TalkBack with `BloodAccessibility`, reader projection export and custom
  actions. Current Rune overlay uses accessibility roles/labels/actions for glyph
  buttons/chips/cards — port them to proper node kinds/`v.on_click`/`v.describe*` and
  verify TalkBack.
- **Headless/golden testing**: `ui.FakeShell {}`, `ui.Window.headless(.Dark)`,
  `ui.OutlineText {}` deterministic text metrics; `Window.headless_with`,
  `ui.Scene`/`step_outline_with` + `ui.engine.encode_gpu` for frame inspection;
  `ui.audit_frame_panes`/`ui.lint_layout` (text overflow/layout checks);
  `Window.screenshot(path)`/`read_pixels`, `image.diff` (`pkg/image`) for golden image
  diffs; `blood test` runs package tests including `ui`/`ui.android` pure tests;
  host native tests exist for mac/win/Linux shells. Golden tests can replace Rune
  headless snapshots; need GPU/headless renderer on CI (Linux CPU fallback exists).

## 8. Capability vs gap vs seam for this app

| App need | Blood today | Verdict / work |
|---|---|---|
| App screens/cards/lists/settings/forms/dialogs/toasts | `ui.kit` + `View`/`Box`/`Style` + fields/scroll/grid/list/overlay | Fit; port `jpdict-ui` widgets/theme to Blood views and a mobile-derived token/theme layer. |
| Rich dictionary entry cards (ruby, pitch, inline CJK wrap, tags, examples, tables, citations) | Basic text runs; positioned `paint_text`; layout rows/cols; `measure_text` | Build in `packages/ui` on Blood layout or extend Blood text spans/ruby. Verify wrap/ellipsis metrics with Noto fonts. |
| Overlay panels (bottom/top sheet vs side column, neighbours strip/column, alternatives grid + preview crop) | `Style.overlay`, stack, scroll, fields, gesture/input | Fit with custom shared views + host layout seam. Horizontal-only scroll needs custom drag/paging (Android `scroll` is vertical; no horizontal scroll viewport). |
| Screenshot background + opacity/scrim | `View.image` + `Style.opacity`/overlay quad | Fit (release/replace image when screenshot changes; watch 16 MiB Android cap). |
| Per-char OCR glyph boxes/colors/hit-testing | `paint_text`/`paint_rect` positioned marks + pure hit testing; no rotation | Fit for upright text; add rotated text/glyph marks to Blood (or custom pass) for tilt; vertical forms via Unicode shared helper. |
| Diff view (blue scan + multiply red glyphs) | No multiply blend | Add blend mode to Blood text/image paint, or CPU composite RGBA image in Blood/`pkg/image` on toggle/OCR update. |
| Pan/zoom/pinch/double-tap + persistent drag | `on_drag`/`on_input`, touch/pinch pipeline; host camera state; no node scale transform in `v0.0.22` | Fit; port persistent drag tracker logic into Blood state; keep zoom/pan as camera/geometry transform (or upstream transform primitive); validate touch drag vs scroll. |
| Clipboard copy/toast | text clipboard `Window.clipboard_*`; toast custom/`ui.kit`; Android Kotlin ClipboardManager seam | Fit; tablets/Android host implements clipboard seam (desktop `ui.desktop` clipboard file/PNG only on mac/win). |
| Android accessibility overlay + share/camera/manual screens | BloodView Activity host; service overlay not supported/verified; text/IME/reader bridge present | **Gap/spike**: extend/verify BloodView for Service `TYPE_ACCESSIBILITY_OVERLAY` + transparency; keep Kotlin/Java service/activities for Android APIs. |
| Android Back / predictive back | `REQ_BACK` + Escape delivery; manifest opt-out; no interactive preview in `v0.0.22` | Fit with current `enableOnBackInvokedCallback=false`; add the dev-only preview protocol upstream only if required. |
| Android x86_64 emulator | Only `android-arm64` target | **Gap**: add x86_64 target upstream or use arm64 devices. |
| Desktop KWin capture/global shortcut | No D-Bus/KWin bindings | **Seam**: small C/Blood helper for ScreenShot2/kglobalaccel/desktop auth (replaces zbus). |
| Desktop Linux file dialogs/notifications/clipboard files | `ui.desktop` stub (Unsupported) | **Gap**: implement Linux backend in Blood/portal or C helper; macOS/Windows available. |
| Desktop global hotkey | `Window.register_hotkey` API; native shell support varies | Verify Linux host; else KDE desktop shortcut mechanism already used. |
| System fonts vs bundled Noto Sans/Serif | Linux file-path spec + Android asset font slots; verify mac/win | Fit; package fonts and register both faces; golden-test metrics. |
| Headless screenshot/conformance/UI tests | FakeShell/headless Window/OutlineText, audit, screenshot/read_pixels, image.diff | Fit; build golden suite; GPU-less headless tests work on Linux. |
| Accessibility/TalkBack | Android reader projection/actions, desktop a11y (Linux off) | Fit for Android; Linux a11y gap inherited from Blood. |
