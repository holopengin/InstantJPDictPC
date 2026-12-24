# 04 - Platform hosts, builds, assets, licences and verification

Scope: the unified-repository layout, host boundaries, build and packaging
systems, asset and licence pipeline, parity tests, and phased migration for
porting InstantJPDict (Android + PC) to Blood. Companion document:
`docs/blood-port/02a-product-behavior-inventory.md` owns the list of
user-visible behaviour that must survive the port.

Citations use `path:line` or a named file section. Sources are labelled:

- **PC**: `/home/holopengin/Projects/InstantJPDictPC` (branch `plan/blood-port`).
- **Android**: `/tmp/opencode/ijp-rune-overlay` (worktree of `InstantJPDict`,
  branch `experiment/rune-overlay`, commit `a066ad9`). This is the current
  Rune-overlay experiment plus the shipped Android app; the temporary `.rune`
  identity is not part of the target layout.
- **Blood**: `/tmp/opencode/blood` (checked out at tag `v0.0.22`, release commit
  `0d07ddcf`; installed CLI `0.0.22 #22a8a91f`; 1373 commits since `v0.0.19`; Blood
  is pre-1.0 and explicitly does not promise compatibility before 1.0). This dossier is
  verified against the release tag, not the `dev` branch (`b2863773` is 135 commits
  ahead of the tag's branch point and lacks 13 release-hardening commits).

The plan separates what exists today from proposed changes. Anything marked
"verify" or "open question" is not established by the sources inspected.

## 1. Unified repository layout and host boundaries

### 1.1 Package layers

The repository keeps one implementation of the OCR pipeline, dictionary
logic, data model and UI state. Platform code is limited to OS adapters.
Conceptual package names are `core`, `ocr`, `data`, `ui` and `app`; the
actual Blood package names need a prefix such as `jp.*`. `jp.ui` is distinct
from Blood's own `ui` toolkit package (`[Blood] pkg/ui/package.blood:2`),
which `jp.ui` depends on. Package names such as `jp.core` also avoid a
collision when a package imports Blood's `ui` package.

Proposed root layout:

```text
/workspace.blood                  # toolchain pin, workspace members, grants
/packages/
  core/package.blood              # domain types, geometry, reading order, gap/
                                  # furigana/ruby/normalize/deinflect helpers
  ocr/package.blood               # OCR/kana inference API over the C++ cores
  data/package.blood              # dictionary store, catalog, import, bookmarks,
                                  # settings schema and migrations
  ui/package.blood                # screens, overlay state machines, rendering
                                  # models/components; depends on Blood `ui`
  app/package.blood               # composition, app event loop, platform-neutral
                                  # commands and entry logic
  host_android/package.blood      # Android entry package using Blood `ui.android`
  host_desktop/package.blood      # desktop entry package using Blood `ui`
/host/
  android/                        # Gradle Android shell, manifest, resources,
                                  # Kotlin/Java host services and activities,
                                  # Java org.bloodlang.ui host classes, C23 host
  desktop/                        # desktop host adapters and packaging
/native/
  ppocr_ncnn/                     # ppocr_ncnn_core.{h,cpp}, C ABI shell
  kana_size/                      # kana_size_core.{h,cpp}, C ABI shell
  ncnn/                           # pinned fork build script and patch gates
/assets/
  PP-OCRv6_small_ncnn/  kana_size/  lm/  variants/  components/
  dictionaries/  catalog/  deinflect.json  fonts/  licenses/
/tests/
  conformance/{FORMAT.md,TOLERANCES.md,cases/,images/}
  data/jitendex/entries.json
  golden/                         # optional pinned-backend screenshot goldens
/tools/
  build_ncnn.sh                   # single fork-pin build and marker gate
  licenses/                       # licence index generator inputs/tool
/licenses/                        # generator inputs (not shipped)
  components.tsv  maven.tsv  blood.tsv  native.tsv
/docs/
  licenses.md  NOTICES.md  blood-port/...
/.github/workflows/               # unified CI and release workflows
```

The exact names are a proposal. The boundaries are the requirement:

- `jp.core` has no platform, network, UI or FFI dependencies. It owns the
  algorithm types and pure transformations used by every host.
- `jp.ocr` depends on `jp.core` and exposes detect, recognize, CTC decode and
  kana-size scoring over pixel inputs. The C++ implementation stays in
  `native/`; no host reimplements post-processing in Kotlin, Java or C.
- `jp.data` depends on `jp.core` and owns dictionary lookup, deinflection data
  loading, catalog metadata/download state, import, bookmarks and settings
  schemas plus migrations. Hosts provide byte streams and paths. They do not
  implement dictionary or deinflection rules.
- `jp.ui` depends on `jp.core` and Blood's `ui` package. It owns screen state,
  overlay session state, lookup/result presentation, settings screens and the
  licence viewer model. It has no Android or desktop imports. Screens render
  from a pure model so `ui.Window.headless`/`ui.FakeShell` tests can drive
  them (`[Blood] docs/guide/testing.md`, `[Blood] docs/guide/ui.md`).
- `jp.app` composes `core`, `ocr`, `data`, `ui` and owns application commands
  and event handling. It is platform-neutral; the two host packages wire
  lifecycle, input, files, network, capture and asset access to it.
- `host/android` and `host/desktop` contain only host adapters. They are the
  only places allowed to contain Android framework calls, JNI glue, C23
  Android UI host code, D-Bus/KWin capture, desktop file dialogs and
  platform packaging glue.

Dependency direction:

```text
jp.core    (leaf)
jp.ocr     -> jp.core
jp.data    -> jp.core
jp.ui      -> jp.core, Blood ui
jp.app     -> jp.core, jp.ocr, jp.data, jp.ui
host_android -> jp.app, Blood ui.android, Android C23 host + JNI
host_desktop -> jp.app, Blood ui, desktop C/OS host
```

No package reverses this graph. In particular `jp.core`, `jp.ocr`,
`jp.data` and `jp.ui` must not import `host_*`, Android packages or desktop
window APIs.

### 1.2 Explicit host seams

Every seam gets one interface in a shared package and one adapter per host.
This is the list to check during porting; an adapter that adds app logic to a
seam is a boundary violation.

| Seam | Shared owner | Android adapter | Desktop adapter | Parity check |
|---|---|---|---|---|
| OCR and kana inference | `jp.ocr` over C ABI in `native/` | NDK-compiled `libncnn.a` + C++17 cores + `libomp.so`, linked into the Blood cdylib | host C++17 build of the same cores + static `libncnn.a` | conformance `detection`, `recognition`, `kana`, `gap_detection`, `char_lm`; device benchmark |
| Image decode (including JXL) | `jp.core` decode seam producing pixels | Android platform image decoder for the formats the current Android host accepts | C/C++ decoder bindings; current PC explicitly handles `.jxl` in addition to the Rust `image` formats (`[PC] src/main.rs:1-25`) | fixture decode tests, JXL regression, format matrix |
| Dictionary/data persistence | `jp.data` with path/stream adapter | app-private files plus SAF import through Kotlin host | `~/.local/share/instantjpdict` with its existing legacy migration behavior (`[PC] src/main.rs`, `[PC] src/settings_window.rs`) | data tests, old-data migration fixtures, lookup cache tests |
| Catalog network and downloads | `jp.data` | Android host only touches network on user Import; manifest declares `INTERNET` for the catalog (`[Android] app/src/main/AndroidManifest.xml:16-24`) | desktop equivalent downloader, same pinned metadata/SHA checks | mock HTTP server, offline tests, checksum tests |
| Settings and bookmarks | `jp.data` + `jp.ui` models | Android storage adapter and file import/export through host | desktop settings/bookmark store under the existing data directory | SettingsStore/Bookmark/Export tests plus migration tests |
| Screen rendering, input, IME and accessibility projection | `jp.ui` + Blood `ui`; Android additionally `ui.android` | `BloodView` + copied C23 Android host sources and Java `org.bloodlang.ui` classes (`[Blood] pkg/ui/android/README.md`, "Native host (C23)", "Touch gestures", "Keys and Back", "Screen readers"); `EV_EDGES` animated insets API 30+, `EV_TEXT_SCALE`, `EV_PINCH`, `REQ_CAPTURE`, `ui.android.Editor`; no `EV_IME` per-sample event in `v0.0.22` | Blood `ui` desktop backend (Wayland/X11/WGPU/Vulkan + HarfBuzz/FreeType on Linux; AppKit/Metal on macOS; Win32/D3D12/DirectWrite on Windows; `[Blood] pkg/ui/package.blood:1-65`) | headless model/layout tests; Android instrumented/device tests; manual TalkBack/IME |
| Overlay session and window lifecycle | `jp.ui` state machine, host window operations | accessibility service + `WindowManager` overlay hosting a Blood surface; preserve predictive-back opt-out (`enableOnBackInvokedCallback=false`, manifest lines 5-10, 43-45), which matches `v0.0.22` Back delivery (`REQ_BACK`/Escape; interactive preview `REQ_BACK_PREVIEW`/`EV_BACK`/`BACK_*` is dev-only) | desktop overlay/capture UI host | session/back tests; manual device check; verify `BloodView` works inside a service overlay before relying on it |
| Screen capture and camera input | `jp.ocr` receives pixels; host owns capture | `OcrAccessibilityService` screen capture + CameraX viewfinder + image share intents; existing `ProtoCameraActivity`, `ShareImageActivity` manifest entries (`[Android] app/src/main/AndroidManifest.xml:135-150, 207-239`) | KWin `ScreenShot2` D-Bus capture and desktop setup flow in current `src/capture.rs`; preserve `--capture` / `--setup-capture` behavior or its documented replacement | manual capture matrix; end-to-end OCR on synthetic frames; existing CLI headless tests |
| Platform activities/intents and file access | app entry parameters and host commands | `MainActivity`, `ManualLookupActivity`, `ShareImageActivity`, `CrashReportActivity`, SAF picker, `FileProvider` (`protofileprovider`), static shortcuts | single desktop app entry, file chooser, open-image/URL/email/crash reporting | manifest/shortcut/orientation unit tests; manual share/SAF/camera checks |
| Fonts and asset bytes | `jp.ui` font slots and asset manifest; canonical `assets/` | APK uncompressed TTF assets plus `ui.android.font(...)`/`Typeface.Builder` (`[Blood] pkg/ui/android/README.md`, "App fonts") | assets/fonts next to executable and in the AppImage; desktop font APIs | font/layout tests; launch smoke on a clean install |
| Logging, crash reporting and diagnostics | host adapter | existing `CrashReporter`/`CrashReportActivity` path preserved or replaced with equivalent local report flow | stderr/log output and existing CLI diagnostics | crash-path test and manual check |

Two seams need explicit spikes before the design is frozen:

1. **Accessibility overlay with BloodView.** Current Android code puts the
   Rune view directly in a full-screen accessibility overlay and filters back
   keys in the service (`[Android] app/src/main/java/com/holopengin/instantjpdict/RuneOverlayHost.kt:1-60`).
   Blood documents a normal `BloodView` host and `NativeActivity`, not a
   WindowManager-managed accessibility overlay. Prototype this on a real
   device, including touch, IME (`EV_EDGES` for animated insets; no `EV_IME` in
   `v0.0.22`), Back (`REQ_BACK`/Escape; current manifest opts out of predictive
   back), rotation and TalkBack, or keep the overlay window host as a thin Android
   view/controller while Blood renders the scene. The OS window ownership must not
   move app logic into Kotlin.
2. **Background OCR and database work.** `BloodView` callbacks run on the UI
   path. Long OCR, imports and downloads must not block the app thread.
   Define a worker/command seam in the host package and preserve the current
   cancellation and engine-close behavior (for example the existing
   `EngineClose`, `DeviceHold`, import-progress and lookup-cache tests in
   `[Android] app/src/test/java/com/holopengin/instantjpdict/`). Whether the
   worker is a Blood-side thread or a host thread pool is an open decision.

### 1.3 Host split: keep only the OS shell in native languages

Android needs several exported components, system integrations and runtime
permissions that Blood's UI package does not replace:

- multiple activities and intent filters (`MainActivity`, `ManualLookupActivity`,
  `ShareImageActivity`, `ProtoCameraActivity`, `CrashReportActivity`);
- `OcrAccessibilityService` with `BIND_ACCESSIBILITY_SERVICE`;
- CameraX (`androidx.camera` 1.4.2 in the current Gradle build), ExifInterface,
  SAF, `FileProvider`, shortcuts and manifest metadata.

The recommended Android shape is therefore an Android application shell,
built by Gradle, with Blood driving every app screen and overlay through
`BloodView` and exported Blood entry points. Kotlin/Java keeps:

- activity/service lifecycle and manifest components;
- permission requests, SAF URI handling, CameraX capture, share intent
  receipt and FileProvider setup;
- `BloodView`'s Java helper classes and JNI glue;
- the C23 Android host sources required by `ui.android` (`native_activity.c`,
  `vulkan_android.c`, `vulkan_text_android.c`, `text_android.c`,
  `text_atlas_android.c`, `bootstrap_android.c` per `[Blood] pkg/ui/android/README.md`).

Kotlin must not keep a parallel model of lookup entries, overlay state,
bookmarks, settings, deinflection or screen layout. When a host callback
needs app data, it sends an event or requests a Blood-exported function.
The Java `BloodView`/`BloodAccessibility`/`BloodEditor` classes are host
infrastructure, not a second UI.

For desktop, Blood's `ui` package already provides the native window/text
hosts on Linux, macOS and Windows (`[Blood] pkg/ui/package.blood:38-57`).
The desktop host package supplies InstantJPDict-specific adapters only:
KWin screen capture, file dialogs, image decoding for the supported formats,
existing CLI flags, packaging and any desktop-only dialogs. Blood's Linux
host links optional libraries through ELF `.deplibs` (`optional=wayland-client`,
`optional=xkbcommon`, `optional=wgpu_native`, `optional=harfbuzz`,
`optional=fontconfig`, `optional=freetype`, `optional=dbus-1` in
`[Blood] pkg/ui/package.blood:40-56`); the release build must inventory which
ones are bundled or required on the host before claiming a clean AppImage
launch. The current AppImage notes assume a compatible system graphics stack
and no bundled loaders (`[PC] packaging/build_appimage.sh:1-24`).

Current platform-only features that need a port decision:

- **Image formats and JXL**: the current PC `open_image` special-cases `.jxl`
  with `jxl-oxide` and uses the `image` crate for other formats
  (`[PC] src/main.rs:1-25`; `[PC] Cargo.toml`). Blood needs a C/C++ binding or
  shared decoder library that preserves JXL and all user-visible formats.
  Do not silently drop JXL during the port.
- **File dialogs**: PC uses `rfd` in the current UI stack. Blood's hosted
  desktop UI needs an equivalent dialog seam; either wrap a native dialog C
  library behind FFI or add the required host capability to the desktop
  adapter. Offline operation must remain intact.
- **D-Bus capture**: current desktop capture talks to KWin's `ScreenShot2`
  over D-Bus (`[PC] src/capture.rs`, `[PC] Cargo.toml`). This is a
  Linux/KDE feature. macOS and Windows equivalents are new platform features,
  not existing functionality, and need separate capture backends if those
  platforms are in scope.

### 1.4 Single source for assets and tests

The current repos mirror each other:

- mobile -> PC for `native/{ppocr_ncnn,kana_size}` cores, models, data, fonts,
  dictionaries and the licence tree;
- PC -> mobile for the 48-case conformance corpus and the Jitendex test
  fixture (`[PC] tools/sync_ppocr_core.sh`, `[PC] .github/workflows/shared-ocr-sync.yml`,
  `[Android] .github/workflows/shared-ocr-sync.yml`).

In the unified repository these become one canonical tree. Delete the mirror
scripts and cross-repo sync workflows after the cutover; replace them with
one in-repo asset and conformance verification suite (section 3.5). The old
Android tests and Gradle build must consume the single corpus path rather
than keeping a second committed copy under `app/src/test/resources`; the
current copy exists only because the repos are separate.

## 2. Build systems and packaging

### 2.1 Blood workspace and toolchain pinning

Blood has one `package.blood` per package and `workspace.blood` with `members`.
The compiler is pinned with `toolchain: "X.Y.Z"` in the root workspace, and
`blood check`, `blood test`, `blood build` cover all members. Dependencies
use `.Path` for workspace siblings, `.Blood` for Blood's own packages, or
`.Git` with a tag, branch or commit; `package.lock` pins fetched contents.
There is no central package registry (`[Blood] docs/guide/packages.md`,
"Sections `Package`/`workspace.blood`", "Publishing", "Compiler version").
Use `.Git` with a full commit SHA for any dependency that must stay fixed
between Blood releases; `.Blood` follows the compiler's release tag.

The repository should commit `workspace.blood`, each package manifest, and
`package.lock`. CI installs the pinned tool using
`anomalyco/blood/.github/actions/setup-blood@v<version>` or
`blood toolchain install X.Y.Z`, and builds with `BLOOD_OFFLINE=1` or
`BLOOD_TOOLCHAIN_AUTO=0` after fetching packages so CI fails instead of
silently changing compiler versions (`[Blood] docs/releasing.md`, "Use a
release in another repository"; `[Blood] docs/guide/packages.md`,
"Compiler version"). Native host tests require Clang for FFI C sources; the
current Android NDK provides the cross compiler.

The current baseline is Blood `0.0.22` (release commit `0d07ddcf`; installed CLI
`0.0.22 #22a8a91f`). Pin `toolchain: "0.0.22"` and re-check these `v0.0.22` rules
when upgrading: cross-package `priv` field reads are rejected (`sealed_field_read`;
expose public accessors), `std.dbg`/`std.test.expect_at` require `std.dbg_site()`
locations, `pkg/bsqlite.ShmMap` is sealed and mutable opens reject hard-linked
sidecars, custom `Fs` layers must report real `Stat.nlink`/`FileId` (use
`std.sim.mem_tree_nlink` in simulated trees), `pkg/quic` caps include `.Fs`,
`pkg/http` adds `HpackError.WorkLimit`, and `CACHE_FORMAT` is 34 (`SIG_HASH_DOMAIN`
`b2.sig.v16`), so compiler upgrades invalidate query caches cleanly. If adopting a
newer Blood version, update this dossier and `package.lock` together.

### 2.2 C and C++ native cores

Blood's FFI `Link` configuration compiles C sources and links libraries on
each host (`[Blood] docs/guide/ffi.md`; the `ui` package uses
`c_sources`, `include_dirs`, `c_flags`, `libs`, `frameworks` and `ld_flags`
in `[Blood] pkg/ui/package.blood:12-64`). In `v0.0.22`, `Ffi` still exposes only
`common`, `macos`, `linux`, `windows` Link sections (no `android` section). The
current Blood driver recognises C and Objective-C inputs; I found no documented
or implemented `.cpp` compilation path in `Ffi`'s `c_sources`. `clang++` appears
only as a linker driver name in the compiler toolchain code. Treat C++ support as
unverified until a minimal FFI build spike compiles a `.cpp` file; do not design
the OCR build around `c_sources` accepting ncnn/kana C++.

External native build is the safe plan:

1. One `tools/build_ncnn.sh` builds the pinned
   `holopengin/ncnn` fork at
   `44d6b00574df0112f66df7569a7620b437a25f71`. It enforces the required
   fork patches before compiling: `bottom_blob_3d = bottom_blob_unbordered`
   for int8 1x1/SE, `int8_scale_term % 100` for depthwise int8 scale
   201/202, and `activation_ss` for fused GELU (`[PC] tools/build_ncnn_pc.sh`
   `require_marker`; mobile has a parallel Android build script). The PC
   script also checks artifact freshness because `activation_ss` is inlined
   on x86. Keep these gates and make the fork pin a single source shared by
   Android and desktop builds.
2. Compile the shared C++17 sources
   `native/ppocr_ncnn/ppocr_ncnn_core.cpp`,
   `native/ppocr_ncnn/ppocr_ncnn_capi.cpp`,
   `native/kana_size/kana_size_core.cpp` and
   `native/kana_size/kana_size_capi.cpp` with the host compiler or NDK
   `clang++`, linking static `libncnn.a` and OpenMP. The current PC system
   adds `-fopenmp` and explicitly links `libomp` on Android because of
   `--as-needed` ordering (`[PC] jpdict-core/build.rs:34-75`). On Android,
   keep the NDK `libomp.so` and C++ runtime packaging and the notice for
   both.
3. Link the resulting static archive into the Blood package's FFI `libs` /
   `ld_flags`, together with the `ui.android` C host sources when building
   the Android cdylib. Keep the C ABI headers stable while porting `jp.ocr`;
   then the Blood code can be tested against the same native cores before
   UI cutover.
4. Verify the target link outputs from Blood. `android-arm64` emits
   `cdylib`; Apple and Linux hosts vary in supported output kinds and static
   libraries (`[Blood] docs/targets.md`). The Android UI README's recipe is
   `blood build myapp.main --emit cdylib --target android-arm64 -o libapp.so`
   and expects `ANativeActivity_onCreate` plus the BloodView JNI/export
   symbols (`[Blood] pkg/ui/android/README.md`, "Native host (C23)").

C++/FFI build uses `-std=c++17`; desktop ncnn currently requires CMake
3.22+ and a C++17 compiler (`[PC] tools/build_ncnn_pc.sh` header). Android
pins NDK `28.2.13676358` and CMake 3.22.1 in the release workflow
(`[Android] .github/workflows/release.yml:70-92`). The unified Android host
must keep the same NDK pin or record a deliberate bump with model/alignment
validation.

The Android C++ build must produce 16 KB page-aligned shared objects. The
current Gradle task `verifyJniLibAlignment` checks every packaged `.so` has
`p_align >= 0x4000`
(`[Android] app/build.gradle.kts:501-562`). When Rust `.so` files disappear,
the new Blood cdylib, `libomp.so`, C++ runtime and any remaining native
library still pass this check. Link with the NDK 16 KB page-size flag and
verify the final APK, not only intermediate files.

### 2.3 Android shell build

The Android part remains a Gradle Android application because manifest
components, resources, CameraX, SAF intents, accessibility service,
FileProvider and `BloodView` Java host are Android application packaging
concerns. Blood does not document a Gradle plugin; invoke Blood and native
builds from Gradle `Exec` tasks.

Current values to preserve or deliberately change:

- application ID `com.holopengin.instantjpdict` (`namespace` at
  `[Android] app/build.gradle.kts:193`);
- `compileSdk = 35`, `minSdk = 30`, `targetSdk = 35`, versionCode/versionName
  currently 16 / `1.0.0-rc16` (`build.gradle.kts:194-209`);
- NDK `28.2.13676358`; release ABI `arm64-v8a`; local emulator ABI override
  through `-PemulatorAbi` (`build.gradle.kts:219-225`);
- Java/Kotlin 21 (`build.gradle.kts:309-313`);
- release signing from `~/.config/instantjpdict/keystore.properties` with a
  debug-key fallback for local builds and a warning
  (`[Android] app/build.gradle.kts:20-80`; `[PC] AGENTS.md`,
  "Builds delivered to the maintainer");
- build types debug, release and benchmark; benchmark inherits release
  settings, disables minification, is not debuggable and uses release
  signing (`build.gradle.kts:246-295`);
- R8 minification/resource shrinking for release, with keep rules for any
  Java host/JNI entry points; fonts uncompressed (`noCompress += "ttf"`,
  `build.gradle.kts:300-306`) so `ui.android.font` can open them through
  `Typeface.Builder`;
- generated static shortcuts per application ID (`build.gradle.kts:315` and
  `shortcuts.xml.template`);
- task gates `verifyNcnnBlob`, `verifyJniLibAlignment`, and
  `verifyLicenseIndex` wired into `preBuild` (`build.gradle.kts:370-400,
  501-562, 763-789`).

Replace the Rune/Rust-specific tasks (`buildNavGraphCore`,
`buildNavGraphCoreHost`, `patchShimStringSanitise`) with Blood build tasks.
Do not carry over the Rune-specific identity override block
(`build.gradle.kts:81-179`): the experiment suffix `.rune` was temporary so
the branch could install beside rc16. A final release must use the
production ID and existing release signing key, or Android will reject the
update because the package or signer changed.

Android entry points:

- Keep `BloodView` embedding for activities and the accessibility overlay,
  or use `NativeActivity` only where a single full-screen native activity is
  sufficient. The app has exported share/process-text activities and an
  accessibility service, so a conventional Android shell with BloodView is
  the lower-risk default (`[Blood] pkg/ui/android/README.md`, "Native host
  (C23)"). The `v0.0.22` Android host includes
  `BloodView`/`BloodEditor`/`BloodAccessibility`, `ui.android.Editor` native
  text fields, `EV_EDGES` animated insets on API 30+, `EV_TEXT_SCALE`/
  `scaled_size`, `EV_PINCH`, `REQ_CAPTURE`, and `REQ_BACK`/Escape Back
  delivery; there is no `EV_IME` per-sample event or interactive
  predictive-back preview (`REQ_BACK_PREVIEW`/`EV_BACK`/`BACK_*` are dev-only).
- Follow the UI README copy layout: copy `AndroidApp.h` and `host/` into the
  host package, plus the UI host headers (`ui_host_abi.h`,
  `ui_host_abi_gen.h`, `ui_clips.h`, `ui_icons.h`, `mac/ui_types.h`).
  Declare the four `blood_android_open`, `blood_android_close`,
  `blood_android_event`, `blood_android_snapshot` exports (plus
  `blood_android_editor`/`blood_android_reader` if native fields or the
  screen-reader projection are used) and the `blood_ui_live_relayout_cb`
  callback permission in the Android host package (`[Blood]
  pkg/ui/android/README.md`, "Native host (C23)", "Native text fields",
  "Screen readers").
- Keep manifest semantics that tests and users rely on: `INTERNET` only for
  catalog downloads (`AndroidManifest.xml:16-24`), optional camera feature,
  `queries` for mailto, `enableOnBackInvokedCallback=false` for the
  accessibility overlay (`AndroidManifest.xml:5-10, 43-45`), share and
  process-text filters on `ManualLookupActivity`, `ShareImageActivity` with
  `fullSensor` and configChanges, CameraX activity, FileProvider and
  `OcrAccessibilityService` with `BIND_ACCESSIBILITY_SERVICE`. Preserve
  `singleTop` and shortcut generation (`AndroidManifest.xml:54-89`). The
  opt-out matches `v0.0.22` Escape/`REQ_BACK` Back delivery; if predictive
  back is enabled later, OR `ui.android.REQ_BACK` into `surface.requests`
  while a layer can close.
- The old `patch_uniffi_string_sanitise.py` fixed lone-surrogate crashes in
  the generated UniFFI string converter. The generated bindings will be
  deleted; the replacement Java/Blood/FFI string boundary must retain this
  validation and keep the equivalent of `ShimStringSanitiseTest`.

### 2.4 Desktop builds and packaging

Today the PC app is Linux/KDE only. Packaging consists of
`packaging/build_appimage.sh`, `packaging/instantjpdict.desktop` and
`packaging/icon.png`; no macOS or Windows packaging exists in the PC repo.
The Linux AppImage script pins appimagetool 0.5.1 and its SHA-256, builds
with Cargo today, copies the binary plus `assets/` and `fonts/` into AppDir,
uses a plain `AppRun` without bundled loaders, and `AppRun` copies the binary
to a stable `~/.local/share/instantjpdict/bin/` path for KWin's benefit
(`[PC] packaging/build_appimage.sh:35-100`).

Blood desktop targets documented in `[Blood] docs/targets.md` and
`docs/releasing.md`:

| Target | Historical release baseline | Use in this port |
|---|---|---|
| `linux-x64` | x86-64-v3, glibc 2.34+ | Tier 1 desktop parity build and AppImage |
| `linux-x64-baseline` | any x86-64, glibc 2.34+ | Optional compatibility build if hardware baseline requires it |
| `linux-arm64` | aarch64, glibc 2.34+ | Optional Linux arm64 if C++/ncnn and packaging are validated; current AppImage uses x86_64 appimagetool only |
| `macos-arm64` | Apple silicon | New platform scope; Blood UI has AppKit/Metal/CoreText host, but PC capture/dialogs/packaging must be designed |
| `windows-x64` | x86-64-v3, Windows 10+ | Experimental Blood target; no existing PC support or packaging |

Desktop packaging plan:

- **Linux parity release.** Replace `cargo build --release` with the pinned
  Blood build producing the desktop executable, then assemble the same
  AppDir contents: binary, canonical `assets/` tree, desktop file and
  icon. Fonts live under `assets/fonts/` in the unified tree; either update
  the Blood desktop asset resolver or stage `assets/fonts/` at the existing
  `fonts/` location next to the executable during packaging so discovery
  cannot regress. Keep the `AppRun` stable-path behavior. Keep appimagetool
  pinned and verify its SHA. Audit all shared-library dependencies of the Blood + UI +
  OpenMP + codec binary, especially optional Blood UI libraries
  (`pkg/ui/package.blood:40-56`), and test launch on clean Fedora/Arch-like
  environments. The script currently says the old Rust binary links only
  system libraries and dlopens backends; a Blood UI build may link more
  libraries or need them at runtime, so this assumption must be rechecked.
- **macOS.** Follow the bterm packaging precedent for an app bundle and
  codesign/hardened-runtime modes (`[Blood] apps/bterm/scripts/package-mac.sh`).
  There is no current macOS capture implementation: KWin ScreenShot2 is a
  Linux D-Bus API. A macOS build can run shared screens/lookup/manual input
  only after a capture/overlay design exists, or be explicitly shipped
  without the KDE capture feature. That is a product-scope decision.
- **Windows.** Blood documents the Windows x86-64 target as experimental in
  0.x (`[Blood] docs/releasing.md`, "Windows"). The UI package includes a
  Win32/DirectComposition/D3D12/DirectWrite host
  (`[Blood] pkg/ui/package.blood:58-64`), but ncnn/C++/OpenMP build and
  packaging are not present in the PC repo. Treat Windows as a later
  experiment with its own capture backend, installer and signing decisions.
- **No duplicate native toolchains.** One native build script per target
  family, used by both Android and desktop where possible. Keep the ncnn
  fork pin and required patch checks outside Gradle so Gradle and desktop
  scripts cannot drift.

### 2.5 CI matrix

Proposed required CI jobs, each using the pinned Blood toolchain:

| Job | Runner | Commands / gates |
|---|---|---|
| Blood workspace and pure tests | Linux x64 (baseline toolchain as chosen) | setup Blood from pin; `blood check`; `blood test` for pure core/data/ui/ocr-contract tests; conformance pure kinds |
| Native C++ build and inference tests | Linux x64 | `tools/build_ncnn.sh`; build shared C++ cores; run FFI-dependent conformance kinds and headless OCR fixture tests |
| Desktop package smoke | Linux x64 | build Blood desktop binary; assemble AppDir; run launch/headless tests in a clean container; verify licence/assets tree |
| Android JVM/unit and APK | Ubuntu, JDK 21, SDK, NDK pin, CMake | build Blood Android cdylib; `./gradlew :app:test...UnitTest` for retained host tests; `./gradlew :app:assembleRelease -Ptagged` on release; verify package/version/signer/alignment/assets |
| Android device/instrumented | arm64 device or arm64-capable emulator | instrumented conformance/manual kinds and benchmark build; do not rely on x86_64 until Blood has a target |
| Asset/provenance/licence verification | Linux | checks from section 3.5 (models/provenance, fork pin, licence index, no LFS pointers, no stale mirror) |
| Optional macOS/Windows matrix | macOS arm64 / Windows x64 | only after target scope is approved; compile and launch smoke, full packaging/signing separate |

A concrete CI blocker: Blood's documented Android target in `v0.0.22` is still
`android-arm64` (`aarch64-unknown-linux-android28`); there is no
`android-x86_64` Blood target in the targets docs or CLI, and `Ffi` manifests
still lack an `android` Link section. The current Android project can build an
`x86_64` emulator variant with `-PemulatorAbi` and ships x86_64 JNI
libraries in the experiment (`[Android] app/build.gradle.kts:219-225`), but
Blood cannot compile an x86_64 Android library without adding/upstreaming a
target. Options: use arm64 devices/emulators for Blood instrumented tests,
or add and validate an Android x86_64 target. This affects CI cost and
local development; see open questions.

### 2.6 Versioning, identity, release artifacts and signing

- **Android release identity.** Keep `com.holopengin.instantjpdict` and the
  existing release keystore. The release workflow triggers on `v*.*.*` tags,
  requires the tag commit to be an ancestor of `origin/master`, checks that
  no Git LFS files are pointers, restores the keystore from secrets, builds
  `:app:assembleRelease -Ptagged`, verifies package ID, `versionName`
  matches the tag, and verifies the signer certificate digest
  (`[Android] .github/workflows/release.yml:15-66, 94-170`). It uploads the
  APK with tester notes and marks `-rc` versions as prereleases
  (`release.yml:176-205`). Preserve these checks; update the expected
  certificate only for a deliberate key rotation, which requires an
  uninstall/reinstall and must be announced (`[PC] AGENTS.md`, "Builds
  delivered to the maintainer"). Update versionCode on every release.
- **Dev versus release builds.** Mobile repo guidance makes untagged builds a
  `.dev` package with a `-dev` label so a test APK can install beside a
  release build, while tagged commits use the production ID
  (`[PC] AGENTS.md`, "Untagged commits build as a dev app"). Keep this
  separation for Blood builds. Do not reuse the experiment's `.rune` ID for
  final releases. Debug builds remain `.debug` and are not delivery
  artifacts.
- **Desktop identity.** Keep the application name/desktop file
  `instantjpdict.desktop`, icon and data directory compatibility. The
  current desktop package has no release workflow or version scheme in the
  inspected files. Decide whether the unified release tag publishes an
  AppImage alongside the Android APK, and align the desktop version string
  with the product tag. The Android release tag rules remain master-based.
- **Signing.** Android uses the existing release key. The current AppImage
  script does not sign the AppImage; maintain that unless a signing policy
  is added. macOS packaging will need Developer ID/hardened-runtime decisions
  (the bterm script demonstrates these modes but does not supply a
  maintainer identity), and Windows needs an installer/signing decision.
- **Clean release outputs.** Remove Rust `lib*.so`, `Cargo.lock`, Rune AAR/JAR
  and `rune.tsv` rows from APK contents before claiming a release. The APK
  must contain only the Blood host libraries, required C++/OpenMP runtime
  libraries and canonical assets. For desktop, the AppDir must not contain
  `Cargo` build artifacts or a stale `assets/` copy.

## 3. Canonical assets, native models and licence pipeline

### 3.1 Canonical asset inventory

These are the files the shipped apps rely on. Sizes/counts are from the
audited mobile worktree; the unified repo keeps one canonical copy and one
provenance record per asset.

| Asset family | Current paths and facts | Licence / notice source |
|---|---|---|
| Overlay fonts | `assets/fonts/NotoSansJP-Regular.ttf`, `assets/fonts/NotoSerifJP-Regular.ttf`; static Regular instances from Noto variable fonts, with `vert`/`vrt2`; uncompressed in APK. Desktop currently stages a top-level `fonts/` copy (`[PC] jpdict-core/build.rs:113-127`). | OFL-1.1: `assets/licenses/notices/noto-sans-jp.txt`, `noto-serif-jp.txt`, `texts/ofl-1.1.txt`; `[Android] docs/licenses.md:110-111, 146-168` |
| PP-OCRv6 models | `assets/PP-OCRv6_small_ncnn/{det.param,det.bin,rec_dyn.param,rec_dyn.bin,vocab.json,rec_remap.txt,PROVENANCE.txt}` | Apache-2.0: `notices/paddleocr-pp-ocrv6.txt`, `texts/apache-2.0.txt`; provenance pins HF revisions/SHA-256 |
| Kana-size model | `assets/kana_size/{nb_all.param,nb_all.bin,PROVENANCE.txt}` | CC BY-SA 4.0 weights and model notice `notices/kana-size-model.txt`; code licence is application AGPL (`[Android] docs/licenses.md:99`) |
| Character LM | `assets/lm/{char_lm.bin,PROVENANCE.txt}`; 1,427,755 entries, CLM1 format | `notices/aozora-char-lm.txt`, `texts/cc-by-sa-4.0.txt`; check provenance before modifying |
| Pitch dictionary | `assets/dictionaries/kanjium_pitch_accents.zip`; 124,134 entries; SHA-256 `c1cdb4f4d930ff569490fe0b7d93b58eef23880c75f54660fd5fbca05b71740f` | CC BY-SA 4.0: `assets/dictionaries/PROVENANCE.txt`, `notices/kanjium-pitch-accents.txt` |
| Kanji components | `assets/components/krad_components.txt`; 12,156 entries; SHA-256 `5240d9b168f8b5950d85f15c3d485971f532114a71bbc7f477fdd758aa63f00e`; generated by `tools/build_component_table.py` | EDRDG CC BY-SA 4.0: `assets/components/PROVENANCE.txt`, `notices/edrdg-kradfile-jmdict.txt` |
| Kanji variants | `assets/variants/kanji_variants.txt` and `PROVENANCE.txt` | Unicode License V3 / EDRDG notices (`notices/unihan-variants.txt`) |
| Deinflection rules | `assets/deinflect.json`; JSON-identical to Yomitan deinflection data | GPL-3.0-only per `[Android] docs/licenses.md:106`, `notices/yomichan-deinflect.txt`, `texts/gpl-3.0.txt` |
| Dictionary catalog metadata | `assets/catalog/dictionaries.json`; first-party metadata with pinned URLs/sizes/SHA-256/licence labels; no dictionary data bundled | Application licence AGPL; `notices/dictionary-catalog.txt`; `[Android] docs/licenses.md:112` |
| Licence bundle | `assets/licenses/INDEX.txt`, `texts/`, `notices/` | Generated from `app/licenses/{components,maven,rust}.tsv` today (`[Android] docs/licenses.md:15-86`); Rust inputs are removed in the port |
| Test fixtures/data | `tests/conformance/images` (19 images including recognition and char-placement fixtures), `tests/data/jitendex/entries.json` | Not shipped in the APK/AppImage; keep provenance and notices for repository/CI redistribution. PC retains PC-only notices such as `jitendex.txt` and `kanjidic.txt` |

Keep the existing relative asset paths inside `assets/` unless a single
in-tree migration updates all asset readers, provenance files, tests and
packaging scripts together. Today the model/data paths are already mirrored
byte-for-byte between mobile and PC (`[PC] tools/sync_ppocr_core.sh` lists
every path); fonts are the exception (`[Android] app/src/main/assets/fonts/`
versus PC top-level `fonts/`). Consolidating fonts under `assets/fonts/` is
preferred and makes the canonical tree one directory; desktop packaging and
the Blood font resolver must then consume that one location, or stage the
copy explicitly as described above. Moving assets into one repo removes the
sync script, not the layout.

### 3.2 Native library provenance and alignment

- **ncnn fork.** Pin `holopengin/ncnn` at
  `44d6b00574df0112f66df7569a7620b437a25f71` in one file inherited by all
  build scripts. Keep required patch-marker checks from
  `[PC] tools/build_ncnn_pc.sh` (`bottom_blob_3d = bottom_blob_unbordered`,
  `int8_scale_term % 100`, `activation_ss`) and the artifact freshness check.
  The APK currently packages an arm64 `libncnn.a` via Git LFS and releases
  fail on LFS pointer files (`[Android] .github/workflows/release.yml:45-57`);
  desktop builds ncnn from the fork. Decide whether CI builds ncnn for both
  hosts or retains LFS artifacts, but keep provenance/reproducibility checks
  in either case.
- **C++/runtime libraries.** The Android package contains the shared C/C++
  runtime (`libc++_shared.so`) and OpenMP runtime in the current build stack
  (`[Android] app/src/main/cpp` build and `jniLibs`; licence notices
  `llvm-openmp.txt`). When Rust libraries disappear, the new Blood cdylib
  and these runtime libraries remain subject to 16 KB page alignment; keep
  the Gradle `verifyJniLibAlignment` task or an equivalent APK-level check
  (`[Android] app/build.gradle.kts:501-562`). Do not silently drop notices
  for `libc++` or OpenMP if they remain shipped.
- **Runtime link inventory.** Blood `ui` on Linux may link optional Wayland,
  X11, Vulkan/WGPU, HarfBuzz, FreeType, fontconfig and D-Bus libraries when
  headers/libs exist (`[Blood] pkg/ui/package.blood:38-57`). The old PC
  AppImage assumption of system libraries only must be re-audited and the
  resulting library list covered by the licence and clean-install checks.

### 3.3 Removing Rust, Cargo, Rune and their licence generator

When both ported apps pass parity and the release cutover is approved, delete
from the unified tree (or legacy branches):

- root `Cargo.toml`, `Cargo.lock`, `jpdict-core/`, `jpdict-ui/`, build
  scripts, `.cargo/` rpath/settings and `src/` Rust application files after
  their Blood replacements are merged;
- Android `nav_graph_core/`, `rune_overlay/`, generated `uniffi` bindings,
  Rust `.so` files under `jniLibs`, Rune AAR/JAR dependencies, JNA host test
  setup and `tools/patch_uniffi_string_sanitise.py` after the replacement
  string-safety test exists;
- `tools/gen_rust_license_bundle.py`, `app/licenses/rust.tsv`,
  `assets/licenses/texts/rust/`, `notices/rune.txt` and
  `notices/nav-graph-core.txt`; remove `jna.txt` if JNA is no longer a
  dependency; remove the Rune pin check and Rust-specific portions of the
  release/sync workflows;
- cross-repo mirror `tools/sync_ppocr_core.sh` and the GitHub
  `shared-ocr-sync.yml` workflows, replaced by in-repo checks;
- `RunePanesTest` and other Rune-specific tests after their covered product
  behaviour has Blood equivalents, not before.

Do not delete the shared C++ cores, canonical models/fonts/data, conformance
corpus, Android manifest/host behaviours or notices for assets that remain.

Preserve the bugs that the Rust removal could regress:

- lone-surrogate/string sanitisation at the Java/FFI boundary;
- native 16 KB page alignment on Android;
- font `vert`/`vrt2` behavior for vertical text;
- malformed-string and UTF-8 handling in dictionary/OCR text;
- cancellation and close behavior for OCR workers and databases.

### 3.4 Licence and notices plan

Current Android licences are generated into an offline bundle:
`assets/licenses/INDEX.txt` is a generated TAB-separated index with six
columns (`name`, `licence label`, `version`, licence text file(s), notice
file, provenance); texts live under `assets/licenses/texts/`, notices under
`assets/licenses/notices/`, and inputs are `app/licenses/components.tsv`,
`maven.tsv` and `rust.tsv` (`[Android] docs/licenses.md:15-86`). The Rune
licence viewer is opened from the home screen and reads only bundled assets.
PC currently shares the same asset/licence tree but does not have the full
in-app viewer according to `[PC] NOTICES.md`, which describes desktop notices
and the copied tree.

The Blood port should make the shared licence viewer a `jp.ui` screen driven
by the same generated `INDEX.txt` on both platforms. Inputs and ownership:

| Input / output | Owner | Port change |
|---|---|---|
| `licenses/components.tsv` | hand-maintained components (app, fonts, vendored data, models, native components, catalog) | Keep and update rows for removed/added components |
| `licenses/maven.tsv` | Gradle/Maven runtime modules | Keep for retained AndroidX/CameraX/Gson/etc.; remove rows for Rune/JNA/UniFFI-only deps |
| `licenses/blood.tsv` | generated/deterministic list of Blood workspace/package dependencies actually compiled into the app, with versions from `package.lock` and licence sources | New; account for both the pinned Blood compiler/runtime notices and any fetched Blood packages |
| `licenses/native.tsv` | C/C++ libraries, fork commit, codec libs, runtime libs (ncnn BSD-3-Clause, OpenMP Apache-2.0 WITH LLVM-exception, libc++ Apache-2.0 WITH LLVM-exception, codec library licences) | New or folded into components with explicit rows |
| `assets/licenses/texts/` and `notices/` | human-reviewed licence texts and provenance/attribution notices | Reuse current texts; keep `ncnn.txt`, `llvm-openmp.txt`, asset notices; add new dependencies; delete only texts no longer shipped |
| `assets/licenses/INDEX.txt` | generated, verified, committed output | Regenerate with the replacement tool; preserve the six-column schema and offline viewer contract |

Blood itself is MIT-licensed with a Unicode License V3 and a
`THIRD-PARTY-NOTICES.md` listing bundled/incorporated components
(`[Blood] LICENSE`, `[Blood] THIRD-PARTY-NOTICES.md`; the latter includes
Unicode, notcurses, Zstd, libdeflate, Ghostty, musl, FDLIBM, Brotli,
image-rs, tree-sitter-js, jsdiff, OpenCode, OpenTUI, Żmij, Dragonbox, 1BRC,
Zoekt and wayland-protocols). Audit which of those are actually present in
the generated binaries and link/compile host, include the applicable notice
texts and provenance in the shared bundle, and record the Blood version in
the index instead of assuming the Rust crate closure covers it. Confirm
whether any third-party headers under Blood `pkg/ui/linux/third_party` need
their own notice rows. The application's own licence remains AGPL at the
repo root; the current sources disagree on `AGPL-3.0-only` versus
`AGPL-3.0-or-later` (`[Android] docs/licenses.md:94` says only; `[PC] Cargo.toml`
and `[PC] LICENSE` say or-later), so settle the SPDX expression before
generating release notices.

Replace `tools/gen_rust_license_bundle.py` with a deterministic,
Blood-native or otherwise approved generator that:

- reads the declared inputs and resolved lockfiles, never guesses an unknown
  dependency away;
- fails if a runtime component lacks an entry, if a referenced text/notice
  is missing or empty, or if a shipped component has no notice;
- keeps the existing conservative canonical-text fallback only when the
  component manifest explicitly maps an SPDX licence to a reviewed text, and
  records the provenance column;
- regenerates `INDEX.txt` deterministically (stable sort, stable labels) and
  supports a check-only mode used by CI, equivalent to the current
  `verifyLicenseIndex` preBuild check (`[Android] app/build.gradle.kts:568-789`);
- produces data the shared `jp.ui` licence screen can parse and render
  offline, including notice and full text for every selectable row. Add
  tests equivalent to `LicenseIndexTest` and a UI fixture test for the
  viewer.

PC's root `NOTICES.md` and Android's `docs/licenses.md` become one source
of truth for shipped notices, with platform notes where packaging differs.
Do not keep Rune's embedded `THIRD_PARTY_NOTICES.md` or navigation/UniFFI
notices after those components are gone; add Blood's notices instead.

### 3.5 In-repo verification replacing mirrors

Because both apps live in one repo, remove the `mobile -> PC` and
`PC -> mobile` copy checks and enforce the single copies directly in CI:

1. **Provenance and model hashes.** Verify `PROVENANCE.txt` fields and
   SHA-256/counts for OCR models, kana model, LM, KRADFILE, Kanji variants,
   pitch zip, deinflection data and fonts where recorded. CI must fail on a
   changed binary or stale count.
2. **Thin wrapper sources.** Ensure `native/ppocr_ncnn` and
   `native/kana_size` appear once and that no platform tree contains a
   duplicate core implementation.
3. **Conformance corpus.** Hash the canonical `tests/conformance` tree and
   verify test runners load it from the canonical path. No duplicated case
   files under `app/src/test/resources`; if Gradle requires assets staged
   into a build directory, generate them at build time, never commit a copy.
4. **Native build gates.** Check the single ncnn fork pin and required
   markers before compiling/linking; fail on LFS pointer content; verify
   16 KB alignment of every APK `.so`.
5. **Licence bundle.** Run the generator in check mode in CI and verify that
   `INDEX.txt` agrees with inputs, every referenced file exists and is
   non-empty, and the licence screen fixture parses it.
6. **Removal guard.** After cutover, fail CI or release checks if Rust/Rune
   artifacts (`.rs`, `Cargo.*`, Rune `.jar`/`.aar`, `librune_overlay.so`,
   `libnav_graph_core.so`, `rust.tsv`, `texts/rust`) reappear in shipped or
   production paths, or if the legacy mirror workflows remain active.

## 4. Verification, parity and performance

### 4.1 Conformance corpus

The current corpus is the strongest porting contract. It has 48 JSON cases
and 19 shared images under `tests/conformance/`, with the format and
tolerances documented in `[PC] tests/conformance/FORMAT.md` and
`TOLERANCES.md`. There are 14 running kinds:

`detection`, `geometry`, `reading_order`, `furigana`, `gap`,
`gap_detection`, `char_lm`, `kana`, `dictionary`, `recognition`,
`deinflection`, `ruby_style`, `char_placement`, `normalize`.

PC runs all kinds in `jpdict-core/src/conformance.rs`; its
`every_case_has_a_runner` test rejects unknown or orphaned kinds, and
`CONFORMANCE_DUMP=1` prints actuals for updating expectations. Android's
`ConformanceCorpusTest.kt` executes 11 kinds in JVM tests and marks
`detection`, `recognition` and `char_placement` as `ANDROID_MANUAL`, with
their IDs listed in `MANUAL_IDS`; the PC-hosted recognition/char-placement
image folders stay PC-hosted in the Android mirror README. The inference
cases compare boxes/text with tolerances, and `char_placement` has a 1.5 px
override documented in the PC runner.

In the unified repo:

- Run the same corpus from one test package against `jp.core`, `jp.ocr` and
  `jp.data`. Keep the JSON schema, tolerances, case IDs and special manual
  ID list; do not fork expected data by platform.
- Split execution by capability: pure cases run under `blood test` without
  GUI/device; `detection` and `recognition` require the native ncnn build;
  `char_placement` runs wherever its required layout metrics/fonts are
  available, with explicit manual/device coverage if Android cannot execute
  it in JVM tests.
- Keep an orphan check: every case file has exactly one declared runner and
  every kind has at least one case. A missing native capability must be a
  named skip with a tracked reason, never a silently dropped kind.
- The PC runner is the reference for tolerances and dump/regeneration
  mode. Use the same deterministic fixture images and seeded inputs so
  Blood, Kotlin host tests and the old implementation can be compared
  during migration.

### 4.2 Headless Blood tests and UI verification

Blood supports `test` blocks, seeded tests `(seed: u64)`,
`provide { std.sys.MemFs }`, `std.r#test.TempDir`, assertion helpers and
VM/native execution (`[Blood] docs/guide/testing.md`). In `v0.0.22`, custom and
simulated `Fs` layers must report real `Stat.nlink` and file IDs for mutable
`bsqlite`/`kv` opens (use `std.sim.mem_tree_nlink` for simulated trees), and
cross-package `priv` field reads are rejected (`sealed_field_read`). UI testing uses
`ui.FakeShell`, `ui.Window.headless`, `ui.OutlineText`, app headless
runner hooks and layout/contrast lint helpers (`[Blood] docs/guide/ui.md`,
`[Blood] pkg/ui/README.md`). Plan:

- Port `jp.core`, `jp.data` and `jp.ui` unit behavior into `*_tests.blood`
  packages with deterministic seeds and fake filesystem/time where
  appropriate. Keep data tests on temporary directories through
  `provide` so one test cannot leak state into another.
- Test UI state and layout without a display: drive screens through
  `jp.ui` models and `ui.FakeShell`/headless windows, assert geometry with
  `snapshot_rects`, assert text/accessibility projection, and run contrast
  lint checks. This runs in the standard Linux CI job and is the required
  gate for UI regressions.
- Test the native OCR/data boundary in a host test binary using the built
  C++ archives. `blood test` VM execution cannot run FFI, so verify which
  native test mode the pinned Blood version uses; if FFI tests require a
  native test build, make that an explicit CI job rather than pretending
  the corpus ran under the VM.
- Headless pixel rendering: `pkg/ui` documents a headless render smoke that
  depends on wgpu-native v29 and Clang 19 on this checkout; optional Linux
  development packages are needed for some headless features. Run a CI
  spike on the pinned runner/toolchain before making pixel goldens a
  required gate. If the dependency set is unstable, keep layout/model tests
  required and run pixel goldens in a pinned container or nightly job.

Pixel golden strategy:

1. Prefer structural assertions (rect snapshots, screen/model snapshots,
   accessibility tree, text extraction) over full-frame pixels.
2. Use pixel goldens for a small, high-value set: home/settings card,
   lookup/dictionary result (including furigana/ruby), vertical and
   horizontal layout, settings/licences, and overlay HUD. Generate them
   from the app itself on a pinned OS/backend/font rasterizer; never
   hand-edit them.
3. Store per-backend or tolerance-bounded goldens. Linux FreeType, macOS
   CoreText and Windows DirectWrite rasterize differently, so share layout
   expectations cross-platform and keep pixel tests per backend. Pin
   fonts from the canonical asset tree, disable animations, fixed window
   size/scale and fixed seed.
4. Capture host-only surfaces (accessibility overlay over other apps,
   CameraX preview, system share sheet, KDE screen capture) with manual or
   instrumented checklists, not headless pixel goldens.

### 4.3 Android tests

Current test layers to preserve or replace with equivalent coverage:

- 81 JVM unit test files under
  `[Android] app/src/test/java/com/holopengin/instantjpdict/` cover
  conformance parsing, database/lookup/cache, dictionary catalog/download,
  deinflection, furigana/ruby, gap detection/blank gaps, normalisation,
  character placement, orientation/manifest/shortcut rules, share refit,
  crash reporting, settings/bookmarks, licence index, engine close/device
  hold, and Rune UI state/screens. After the port, keep JVM tests only for
  Kotlin/Java host behavior (manifest, shortcuts, SAF/intent glue, crash
  host) and move app logic tests to Blood. Delete Rune-only tests after
  mapping each behavior to a Blood `jp.ui` test; do not drop the underlying
  behavior coverage.
- Instrumented tests under `[Android] app/src/androidTest`: CTC decode
  device benchmark, page OCR device test, manual lookup process-text test,
  Rune panes test and example test, with benchmark images under
  `androidTest/assets`. Port the product tests to BloodView/Blood host
  instrumentation. Keep the benchmark build type non-debuggable and
  release-signed where performance is measured (`[Android] app/build.gradle.kts:202,
  270-295`).
- Manual/device matrix required before each Android release: accessibility
  service enablement and overlay over other apps, Back behavior (`REQ_BACK`/
  Escape with `enableOnBackInvokedCallback=false`; interactive predictive-back
  preview is not in `v0.0.22`), rotation/refit, text selection/IME, TalkBack
  projection, camera capture and orientation, share single image, share/
  process-text manual lookup, SAF dictionary import/download, shortcuts, crash
  report and settings/bookmark persistence across upgrade.
- Blood and x86_64 emulator constraint from section 2.5: use arm64 hardware
  or arm64 emulation for Blood-dependent instrumented tests unless a Blood
  x86_64 Android target is added. Keep pure JVM host tests runnable on
  Linux without a device.

### 4.4 Desktop tests

Keep and port:

- font asset discovery and metric tests (`[PC] tests/font_assets.rs`),
  vertical layout integration (`tests/test_vertical.rs`) and dictionary
  lookup/data integration using `tests/data/jitendex/entries.json`;
- headless CLI behavior currently exposed for `--headless`, `--font`,
  `--vert`, `--hybrid`, `--batch-size`, `--det-thresh`, `--det-unclip` and
  relevant tooling flags (`[PC] src/main.rs` argument handling). Preserve
  contract flags where they are used by automation; document intentional
  renames before removing any;
- image decode regression for all supported formats including JXL
  (`[PC] src/main.rs:1-25`);
- data-directory migration from the existing
  `~/.local/share/instantjpdict` layout, including legacy
  `accessibility_daemon` migration behavior in current source;
- capture integration: KWin ScreenShot2 D-Bus capture and `--setup-capture`
  are environment-dependent; test argument handling and setup artifacts in
  CI, and run a real KDE/Plasma capture check manually before release.

### 4.5 Performance benchmarks

Performance gates should compare the Blood port against the current shipped
implementations on the same hardware and release-like settings:

- **OCR latency/throughput:** detection, recognition, CTC decode, kana-size
  scoring and total pipeline on representative screenshots/page images;
  preserve the existing on-device CTC benchmark intent
  (`[Android] app/src/androidTest/.../CtcDecodeDeviceBenchmarkTest.kt`) and
  add desktop CPU timings. Measure release/native builds, warm and cold
  process, arm64 device and Linux x64.
- **Data/lookup:** dictionary lookup, lookup cache hit, deinflection,
  bookmark/settings load, import/download throughput and memory footprint.
- **UI:** frame build and present time, overlay update latency, input to
  next frame, startup to first frame, and memory on Android and desktop.
  Use Blood `bench` public `bench_*` hooks and `profile --save/--compare`
  tooling where applicable (`[Blood] docs/guide/testing.md` and performance
  guide), plus instrumented device timings for ART/Android paths.
- Set explicit budgets from measured baselines before enforcing CI
  tolerances. Environment noise, thermal throttling and emulator/CI
  virtualization make hard gates unreliable; run hardware benchmarks in a
  controlled device/desktop job or report them as tracked benchmarks rather
  than blocking every PR.

### 4.6 Release checklist

Before tagging a release:

1. Pinned Blood toolchain and `package.lock` unchanged or regenerated
   deliberately; `blood check` and all tests pass with offline package
   mode.
2. C++ native build uses pinned ncnn fork and passes patch/artifact gates;
   Blood cdylib links and loads; 16 KB alignment passes for every APK `.so`.
3. Asset provenance hashes/counts and canonical layout verification pass;
   no duplicate model/data/core files and no Git LFS pointers in release
   inputs.
4. Conformance corpus: all 14 kinds pass or have the explicit manual IDs
   signed off; no orphan cases; Android manual/device tests completed.
5. Android JVM host tests, Blood unit/headless tests, PC integration tests,
   data migration tests and applicable instrumented tests pass.
6. Licence generator check passes; `INDEX.txt`, notices, texts and both
   apps' licence viewer fixture are current; Blood/runtime/C++/new
   dependency notices included; no Rune/Rust stale notices remain.
7. Android release APK: production package ID, expected version code/name,
   existing release key cert fingerprint, manifest permissions/components
   and shortcuts verified, no Rust/Rune artifacts.
8. Desktop AppImage: pinned appimagetool, canonical assets/fonts included
   (either found under `assets/fonts/` or staged to the expected `fonts/`
   path), clean-environment launch smoke, stable `AppRun` path, offline
   lookup and licence viewer checked, no Cargo artifacts.
9. Manual matrix signed off: Android overlay/accessibility/TalkBack/camera/
   share/SAF/shortcuts; desktop KDE capture/overlay/settings/bookmarks/
   licence viewer; performance comparison recorded.
10. Rollback artifact and release notes prepared (previous signed APK and
    AppImage, data migration/backup instructions, known issues).

## 5. Phased migration and rollout

### 5.1 Strategy: staged strangler, not a big-bang rewrite

Recommendation: keep the current Rust/Rune apps shippable until the Blood
ports pass their platform gates, and make the final cutover per platform
after parity. Blood is pre-1.0 (pinned here to release tag `v0.0.22`), its
Android target is arm64-only today, its C++ FFI path needs an external build,
and the Android accessibility overlay plus desktop capture/decoder seams are
the highest-risk surfaces. Replacing
both production apps at once would make any one of those failures a full
rollback.

The unified repo can be created in stages without forcing a simultaneous
code cutover:

- **Stage 0 (baseline and contract).** Freeze the conformance corpus,
  current asset hashes, licence inventory, data/settings formats and
  performance baselines. Map every behavior in `02a` to a test or manual
  check. Create the Blood workspace skeleton pinned to `v0.0.22` and a minimal
  FFI/Android spike (C++ static link and `BloodView` overlay/accessibility host
  test).
  Exit gate: known gaps documented (Android x86_64, overlay hosting,
  image codecs/dialogs, data migration).
- **Stage 1 (pure Blood packages and native seam).** Port `jp.core` and the
  pure data transforms, add a Blood runner for pure conformance kinds, and
  wrap the unchanged C++ OCR cores behind the Blood FFI contract. Keep the
  old shipped apps as the user-facing release while both implementations
  are compared against the same corpus. Start making the unified tree
  canonical for native cores, assets and corpus when both builds can
  consume them; otherwise keep temporary read-only verification until the
  repo merge point. Exit gate: all pure conformance cases pass in Blood and
  FFI detection/recognition/kana cases match the PC baseline within
  tolerances.
- **Stage 2 (data and UI behind dev builds).** Port `jp.data` and `jp.ui`
  screens/overlay state, licence viewer and migration adapters. Build a
  `.dev` Android app with the Kotlin host plus BloodView, and a desktop
  developer build with Blood UI. Keep the current production apps
  untouched. Exit gate: inventory coverage, headless UI/layout tests,
  data migration fixtures, and a manual feature smoke on both platforms.
- **Stage 3 (Android production cutover).** Remove Rune/Rust from Android,
  ship a signed release candidate under the existing package ID and key,
  run upgrade-from-rc16 data tests and the full Android device matrix.
  Publish as an RC first through the existing release workflow, not a
  stable tag. Keep the previous signed APK and source tag available. Exit
  gate: release checklist complete; no P0/P1 parity bugs; rollback plan
  tested.
- **Stage 4 (desktop production cutover).** Switch Linux AppImage builds
  and the file dialog/capture/decoder adapters to Blood, remove Cargo/Rune
  from the desktop tree, and ship a release candidate. Preserve the data
  directory and migration path. macOS/Windows work, if approved, follows
  separately and does not block Linux parity. Exit gate:
  AppImage clean-install and KDE capture/overlay checks pass; old AppImage
  rollback available.
- **Stage 5 (cleanup and stable release).** Delete legacy stacks, mirror
  workflows and Rust/Rune licence tooling; enable unified CI/release with
  both artifacts; update `NOTICES.md`, `docs/licenses.md`, README and
  developer docs; publish stable once feedback from RC builds is clear.
  Exit gate: removal guard, release checklist and post-release smoke pass.

### 5.2 Data, settings and rollback compatibility

No user-visible data loss is acceptable even though the old Rust/Rune stack
does not need source compatibility after removal.

- **Android release data.** Final release keeps package ID
  `com.holopengin.instantjpdict` and the existing release signing key so an
  update retains app data. The experiment `.rune` ID and separate dev ID are
  not migration targets for release users; dev users must reinstall/import
  as appropriate. On first Blood launch, read existing dictionary database,
  imported/downloaded dictionaries, pitch data, bookmarks, settings and
  crash-report state through a non-destructive migration. Keep the old files
  or a backed-up copy until migration succeeds; expose clear errors and a
  recovery path if migration fails.
- **PC data.** Preserve `~/.local/share/instantjpdict` and its legacy
  migration behavior (`accessibility_daemon` migration in current source).
  Read old settings, bookmarks and dictionaries through a compatibility
  adapter. Write the new format without destroying the old data until the
  new app has run successfully; retain a backup for rollback.
- **User-visible exports.** If bookmarks or settings have import/export
  formats, keep them readable. Do not silently change dictionary catalog
  metadata URLs, checksums or installed-dictionary identities.
- **Android downgrade limitation.** Installing an older APK over a newer
  version with a higher versionCode fails. A rollback after shipping
  versionCode 17 cannot simply install rc16 (versionCode 16) over it.
  Prepare rollback releases from the previous implementation with an
  incremented versionCode and the same signing key, or document the
  uninstall/data-loss path if no such branch exists. This is a reason to
  keep the old release branch buildable during rollout.
- **Desktop rollback.** Keep the previous AppImage and binary available.
  If the new app writes a new data format, ensure the old app can still
  read its data or restore from the backup before reinstalling the old
  build.
- **Feature flags/dev identity.** During Stages 2-3, use separate dev IDs and
  test directories so migration tests do not corrupt maintainer/user data.
  A release candidate must use production ID and key.

### 5.3 Rough effort estimates and uncertainties

These are order-of-magnitude estimates for one engineer familiar with both
codebases; no team velocity data was available. They exclude upstream Blood
compiler feature work unless listed.

| Stage | Rough effort | Main uncertainty |
|---|---|---|
| Stage 0 baseline, corpus/inventory and FFI/Android host spikes | 1-2 person-weeks | Blood overlay host behavior and Android target availability |
| Stage 1 core/data transforms, Blood conformance runner, C++ FFI integration | 4-8 person-weeks | How much existing Kotlin/Rust algorithm code ports directly; FFI/native test workflow |
| Stage 2 data/ui/desktop host, screens/overlay, licence viewer and migrations | 8-16 person-weeks | UI component/typography parity, image codecs/dialogs, accessibility projection, Android service lifecycle |
| Stage 3 Android cutover, device tests, migration and RC | 4-8 person-weeks | arm64 device access, CameraX/SAF/accessibility host bugs, performance parity |
| Stage 4 desktop cutover, AppImage and KDE capture validation | 2-5 person-weeks | D-Bus capture replacement, codec/dialog bindings, clean-system library set |
| Stage 5 cleanup, removal guards, unified release and docs | 1-3 person-weeks | Legacy tests/dependencies discovered late |
| Optional macOS/Windows support and new capture backends | 3-8+ person-weeks per platform, estimate only | New platform features, packaging/signing, Blood target stability |

Total for Android + Linux desktop parity is roughly 20-42 person-weeks
depending heavily on how much of the UI/app model must be redesigned for
Blood and how much host code can remain Kotlin/Java. Upstream fixes needed
in Blood (for example Android x86_64, FFI C++ support, UI API gaps) are
outside that range and could dominate schedule.

## 6. Open questions and maintainer decisions

1. **Rollout shape.** Approve a staged strangler with old apps shipped until
   each platform passes parity, or require a single big-bang switch? The
   recommendation is staged.
2. **Android host boundary.** Keep the Gradle shell with Kotlin activities,
   `OcrAccessibilityService`, CameraX, SAF and `BloodView` embedding, or
   attempt a more native Blood `NativeActivity` host? How much of the
   accessibility overlay must remain in Android `WindowManager` code?
3. **Blood Android target coverage.** Is arm64-only device testing
   acceptable, or must the Blood compiler gain an `android-x86_64` target
   for emulator/CI coverage? Who owns upstream changes and pinning?
4. **C++ build policy.** Accept an external CMake/clang++ step for
   ncnn/kana and link static archives through Blood FFI, or upstream C++
   source support in Blood? Confirm the FFI link/test contract on Android
   and Linux.
5. **Desktop platform scope.** Is Linux/KDE AppImage the only required
   desktop release for parity, with macOS/Windows deferred? If not, what
   capture backends (ScreenCaptureKit, Windows Graphics Capture), packaging,
   signing and feature expectations apply? Is non-KDE Linux capture in
   scope?
6. **Image formats and dialogs.** Which current PC/Android formats are
   required, especially JXL? Choose C/C++ codec libraries and their licence
   impact, and choose the desktop file-dialog implementation.
7. **Storage and migration.** Approve the storage implementation (retain
   current database format or migrate), the compatibility guarantees for
   existing PC/Android data, and whether downgrades must read new data.
8. **Licence expression and notices.** Confirm the app licence is
   `AGPL-3.0-only` or `AGPL-3.0-or-later` (current files disagree). Confirm
   the exact Blood runtime/package notices and new C/C++/codec/library
   notices to ship, and approve adding the shared in-app licence viewer to
   the PC app so both platforms match.
9. **Release/versioning plan.** Should one tag publish both APK and AppImage,
   what is the desktop version scheme, and who holds signing/notarization
   credentials for macOS/Windows? Keep Android's ancestor-of-master and
   signing-fingerprint checks; decide the desktop release channel and
   update mechanism.
10. **Test/golden infrastructure.** Approve the required CI target for
    headless rendering (wgpu-native/Clang versions, pinned container) and
    device hardware budget for arm64 Android benchmarks. Which pixel
    goldens are release-blocking versus nightly, and which manual checks
    are mandatory sign-offs?
11. **Repo convergence point.** Merge the two repositories early with
    legacy trees plus shared canonical assets, or keep them separate until
    Blood packages reach parity and merge at cutover? Early merge gives one
    asset/corpus source; late merge avoids maintaining legacy builds in a
    new layout during the port.
12. **Blood release tracking.** Track release tags (currently `v0.0.22`) or
    dev? The `v0.0.22` tag lacks dev-only UI APIs (`Style`/`PaintText` scale,
    predictive-back preview, `EV_IME`, `describe_heading`, RTL); decide
    whether to wait for upstream releases/backports or adopt a pinned dev
    commit for any required capability.
