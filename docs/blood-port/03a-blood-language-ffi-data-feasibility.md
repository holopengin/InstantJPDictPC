# 03a — Blood language, FFI and data-stack feasibility

Verified against Blood `v0.0.22` (release commit `0d07ddcf`; installed CLI
`0.0.22 #22a8a91f`) in `/tmp/opencode/blood` (checked out at tag `v0.0.22`):
`docs/guide/{language,ownership,effects,ffi,packages,bytes,concurrency,testing,traps}.md`,
`pkg/{bsqlite,zip,image,jni,http,abi}`, `std/crypto/sha256.blood`,
`compiler/codegen/target_profile.blood`. The earlier draft was checked against dev
`b2863773`; this version is re-verified against the `v0.0.22` release tag (1373 commits
since `v0.0.19`). This doc is the language/native/data half; `01` and `03b` cover the
UI/UI-host half.

## 1. Blood porting primer (for a Rust codebase)

- **Declarations**: `pub` exported items/fields, `priv` hidden (bare new items are refused).
  As of `v0.0.22`, cross-package `priv` struct field reads are rejected with
  `sealed_field_read` (the `std`/compiler bridge remains trusted); expose public fields
  or accessors (`ui.doc.Document.text`, `ui.engine.SemTree.name_bytes`,
  `vt.KittyStack.len`, `cli.Hit.os_path`, `diff.Window.{start,a_end,b_end,base}`,
  `regex.Matcher.*`, `regex.Parsed.has_text_anchor`).
  Types via `struct`, `enum`, `trait`/`impl`, `namespace` (files declare a flat namespace;
  no nested modules); `@derive(Copy, Eq, Hash, Show, std.Default, std.Json, abi.C,
  bind.Pack)` as needed; `@repr(C)`/`@repr(C, uN|iN)` for FFI.
- **Locals/ownership**: locals are reassignable without `let mut` (`let i: u64 = 0; i += 1`);
  `mut`/`move` are parameter/borrow modes; modes are borrow / exclusive `mut` /
  `move`; there are no hidden refcounts. `buf<T>` is `{ptr,len,cap}`; `str` is <=23B
  inline + heap; `Vec`/`Box` own one buffer; recursive enum cells are uniquely owned;
  `.clone()` is needed for deep copies. `Shared<T>`/`Channel<T>`/`Mutex<T>` are
  linear/atomic-RC sharing (`x.share()` inside `fork { .. }`); loops use
  `loop (i: u64 = 0) { ... continue(i + 1) }`, not `recur`.
- **Closures are second-class**: cannot be stored in locals/fields; `layer` cannot
  capture `mut` borrows; use `fn` callbacks, `Ui` message enums, or services. This
  affects porting Rust callbacks (`progress: impl FnMut`, host traits, Rune render
  closures): use message/event enums, `Channel`, or generic `needs` service parameters.
- **Errors**: `fails { E1, E2 }`, `?`, `try { } catch { E { .. } => value }`, `??`
  fallback, `.Some/.None/.Ok/.Err`; `std.NotFound`, `std.Overflow`. No exceptions.
  Traits/impls separate; no `as` casts (`x.to_u64()`); string interpolation `"$x ${e}"`.
  `dbg(expr)` to stderr; `Host` output via `std.sys.Stdio`.
- **Capabilities/effects**: packages declare `caps` (`.Fs .Net .Process .Env .Stdio .Tty
  .Clock .Random .Db .Scheduler`, `[]` none); functions declare `needs { Service }`;
  `main`/tests `provide { ... }` implementations. External deps get opt-in caps/grants
  and `allow_ffi: true`; callbacks need `allow_callbacks` (accepted only on `.Blood`
  or `.Git` deps). Keep UI/core packages capability-minimal and pass platform services
  (download, fs, clipboard, clock) from host `provide` blocks; tests use `MemFs`,
  `SimClock`, stubs.
- **Async/concurrency**: `scope`/`fork`/`all`/`race`/`race_ok`, `PoolTasks`,
  `Task<T,E>`, `CancelToken`, `Shared`/`Mutex`/`WaitFlag`. OCR recognition currently
  fans out across worker threads (`OcrEngine` is `Send` not `Sync`): model this with
  `PoolTasks`/`fork` + per-worker state or a worker service/channel; DB handle should
  be single-writer (`std.sync.Mutex<Database>` or actor task) as `bsqlite` allows one
  active statement per database handle.
- **Manifests/packages**: `Package { name, version?, entry?, caps, test_caps, deps: [Dep {
  name, source: .Blood/.Path{...}/.Git{url,rev,hash}, caps, allow_ffi, allow_callbacks }],
  grants?, ffi: .Some { value: Ffi { symbols: [...], common/macos/linux/windows: Link {
  c_sources, include_dirs, c_flags, libs, lib_dirs, frameworks, ld_flags } } } }` and
  `workspace.blood` for a workspace. `blood pkg add/remove/update/lock/fetch` manages
  dependencies/lock files. **Note**: `Ffi` has only `common`, `macos`, `linux`,
  `windows` sections (no `android` section in the manifest model); Android cdylibs use
  `common` (check whether target-filtering or a separate Android package/link step is
  needed for prebuilt ncnn libs).
- **Build/emit**: `blood build ENTRY [--dev|--release] [--emit exe|dylib|cdylib|
  staticlib|ir] [--target TRIPLE] [-o OUT] [--emit-header]`; `blood test` runs
  sibling `*_tests.blood` / reachable code and `--fuzz/--trace/--release`; `blood
  check` and `blood lint` are finish gates; `blood profile/bench` for performance.
  Native `c_sources` are compiled with Clang (C/Objective-C; **not C++** in the
  documented manifest path — C++ ncnn/kana kernels must be prebuilt or wrapped in C).
  `--emit staticlib` is Apple arm64 + Linux ELF only, not Android; Android uses
  `--emit cdylib --target android-arm64`.
- **Targets supported** (`target_profile.blood:432`): `macos-arm64`, `macos-x64`,
  `linux-x64`, `linux-arm64`, `windows-x64`, `windows-arm64`, `wasm32-unknown`,
  `wasm32-wasi`, iOS/tvOS/watchOS/visionOS + simulators, and **`android-arm64` only**
  (`aarch64-unknown-linux-android28`, NDK Clang, 16 KiB-aligned cdylib). There is no
  `android-x86_64` target today.
- **Caveats**: pre-alpha (no back-compat before 1.0; `std.crypto`/TLS unaudited);
  `Map`/`Set` are unseeded; `match` copies payloads; no `/* */` comments, one statement
  per line; `blood test` exits 2 on zero matches; pin the Blood release tag/revision
  and keep headers/Java host files synced. `v0.0.22` requires diagnostic source
  locations passed to `std.dbg`/`std.test.expect_at` to come directly from
  `std.dbg_site()` (arbitrary `u64` site values are rejected), routes `assert` in tests
  and `std.test.Asserts` through the built-in test check, adds five required fields to
  `regex.PatternInfo` (`mixed_anchor`, `has_lazy`, `has_choice`, `has_multiline`,
  `captures`), adds `pkg/lua` (sandboxed Lua 5.1, not needed for jpdict), and bumps
  `CACHE_FORMAT` 33→34 and `SIG_HASH_DOMAIN` to `b2.sig.v16` (existing query caches are
  invalidated cleanly on first run).

## 2. Data-stack feasibility and recommendations

- **SQLite/FTS5** — `pkg/bsqlite` is a pure-Blood SQLite 3 reader/writer/transaction
  engine (no C SQLite dependency), with `Database.open`/`open_rw`/`open_writer(scratch)`,
  `exec`/`query_params`, prepared statements, transactions/savepoints, triggers, views,
  WAL/rollback journals, and **FTS5** (content-bearing, contentless, external-content
  `content='...' content_rowid='...'`, `unicode61`/`porter` options, `MATCH` queries,
  `integrated` batch writes). Limits/refusals: `WITH RECURSIVE`, `RIGHT/FULL/NATURAL`
  joins, `REGEXP`, custom collations, `ATTACH`, `ANALYZE`, `EXPLAIN`, general correlated
  subqueries, non-FTS5 virtual tables; FTS5 options other than `[porter]
  unicode61 [remove_diacritics]`/`columnsize=1`/`detail=full` fail; writes require
  schema format 4; one active statement per DB handle; file lease/locking semantics are
  documented and deterministic. `v0.0.22` hardened this area: `ShmMap` is sealed
  (read-only callers use `ShmMap.len`/`ShmMap.load_u32_le`), mutable opens reject
  hard-linked sidecars (`-shm`, and `-wal`/`-journal` for writers), and
  `std.sys.Stat.nlink` / `std.sys.Fs.read_regular_bounded_fd` / `std.Ord` for `FileId`
  support descriptor-pinned bounded reads. Custom `std.sys.Fs` layers (including
  test/simulated trees) must report real `nlink` and file IDs or mutable opens fail
  with `Io`; use `std.sim.mem_tree_nlink` for simulated trees. Current schema uses
  `dictionary_meta`, `dictionary`, `dictionary_tag`, `dictionary_gloss`, FTS5
  external-content + AI/AD/AU triggers, `bookmark`, indexes, `PRAGMA user_version` —
  all within bsqlite's supported subset, **verify FTS ranking/bm25 availability**
  (`pkg/bsqlite/fts5/query.blood` exposes MATCH/query plumbing; current gloss search
  already ranks candidates in Blood after candidate retrieval, so implement ranking in
  Blood as today). Import speed/locking of 124k+ row dictionaries and WAL durability
  should be benchmarked in Stage 1; fallback if a hard SQL/performance blocker appears
  is a narrow C shim to SQLite, but pure Blood `bsqlite` is the default/cleaner choice.
- **ZIP** — `pkg/zip` is pure Blood, reads stored + raw DEFLATE, ZIP64, CRC-32,
  bounded `Options` limits (defaults: 16,384 entries, 256 MiB archive, 64 MiB entry,
  128 MiB total inflated); raises limits explicitly for large Yomitan dictionaries if
  needed. `zip.Archive.from_bytes` + `Archive.bytes`/`entries` replaces Rust `zip`.
- **JSON** — `@derive(std.Json)` + `std.json.encode/decode/Cursor` replaces serde for
  settings/catalog/tests; build `FormattedEntry`/`UiEntry` structures with derives; for
  existing fixture JSON compatibility write small adapters or keep serde field names via
  explicit JSON field mapping.
- **SHA-256** — **available in `std.crypto.sha256`** (`sha256(data: [u8]) ->
  [u8; 32]`, `sha256_into`), pure Blood. Use it for catalog download verification
  (compare hex/bytes), with size check; no C shim needed.
- **HTTP/TLS** — `pkg/http` has HTTP/1.1+HTTP/2 clients/servers over `pkg/tls` (TLS
  1.3) with timeouts/redirects/retry/limits and stub tests; **the skill warns TLS/crypto
  are pre-alpha, unaudited, not for production**. `v0.0.22` hardened this stack:
  `pkg/tls`/`pkg/quic`/`pkg/http` (and `pkg/pg`/`pkg/redis`) reject ambiguous numeric
  IPv4 spellings before DNS hostname matching and SNI (`tls.looks_like_ipv4`),
  `pkg/http` bounds inbound HPACK dynamic-name work and adds `HpackError.WorkLimit`
  (handle it in exhaustive matches), and `pkg/quic` now declares `.Fs` in its caps
  (`[.Net, .Clock, .Fs]`), so consumers must grant `.Fs`. Current Android uses
  `HttpURLConnection` with system TLS; PC uses `ureq`/rustls. Recommendation: keep a
  platform `Downloader` host service (Android Kotlin `HttpURLConnection`; desktop C/
  libcurl or evaluated Blood HTTP if acceptable) that downloads to a temp file; Blood
  shared `dict` code performs size+SHA-256 verification and import. This preserves
  production TLS trust and offline behaviour ("Download unavailable").
- **CSV/settings** — `pkg/csv` and std text suffice for bookmark CSV/export and
  settings.json; settings atomic temp-file replace via `std.sys.Fs` (host passes
  data-dir path).
- **ZIP/JSON/image/bsqlite are all pure Blood** → remove Rust `rusqlite`/`zip`/`sha2`/
  `serde`/`image`/`ureq` crates from the unified stack. Only OS/HTTP/native-OCR seams
  remain.

## 3. OCR pipeline and C/C++ interop

- Current native cores: `native/ppocr_ncnn/ppocr_ncnn_core.{h,cpp}` (det/rec net
  wrapper + preprocessing/postprocessing helpers) and `native/kana_size/kana_size_core.
  {h,cpp}`, shared mobile↔PC; PC-only C ABI shells `ppocr_ncnn_capi` and
  `kana_size_capi`; prebuilt ncnn CPU static libs (`third_party/ncnn-pc` Linux, Android
  vendored `lib/arm64-v8a/libncnn.a` + `libomp.so`/`libc++_shared.so`). Rust
  `ppocr_ncnn.rs`/`ocr_engine.rs`/`ppocr.rs`/`page_ocr.rs` orchestrate and do
  detection pre/post + recognition; `ctc_decode.rs`, `char_placement.rs`, `char_boxes.rs`,
  `merge_boxes.rs`, `gutter_trim.rs`, `kana_size.rs`, `rotated_geometry.rs`, etc. are
  pure algorithms to port to Blood.
- Blood FFI can declare `extern service` functions over the existing C ABI with
  `@repr(C)` structs/enums, `[u8]`/`mut [u8]` slice passing, `std.ffi.CStr` strings,
  opaque pointer handles (`Ptr<T>`/`MutPtr<T>` under `std.Unsafe` in a local ffi
  package), and link native code via `Ffi.Link` `libs/lib_dirs/c_sources` (with
  `ffi.symbols` allow-list; `@export` for Blood→C callbacks). Thread workers can call
  C functions safely if the C API is thread-safe (as today). Zero-copy `[u8]` slices
  avoid the Rust serde/IPC copies; keep image buffers in one `Vec<u8>` passed to C.
- **C++**: Blood's `c_sources`/cc build accepts C/ObjC sources, not C++. Since the
  kernels are C++17, build a per-platform static library in an external CMake/NDK/
  clang++ step (Android `ndk-build`/CMake; Linux `tools/build_ncnn_pc.sh`-equivalent
  script) and link that archive via Blood `Ffi.Link` (`libs`, `lib_dirs`). Keep only a
  thin C ABI boundary (existing `*_core` headers can be wrapped by a small C file or the
  C++ file exports `extern "C"`); all orchestration, boxes/placement/CTC/gap/kana/nav
  logic lives in Blood. This satisfies "replace all Rust" while keeping proven ncnn
  C++ inference; performance-critical pre/post can be benchmarked and, only if Blood
  cannot meet latency, moved into C++ helpers (not Rust).
- **Android linking risk**: manifest `Ffi` in `v0.0.22` still has no dedicated
  `android` Link section (only `common`, `macos`, `linux`, `windows`);
  `common.c_sources` is C-coded for host targets, and static libs may need
  target-aware build/lib-dir wiring. Verify in Stage 0/2 (prebuilt ncnn via
  `lib_dirs`/`libs` or a tiny `build.sh` producing the Blood cdylib link inputs; if
  upstream support is missing, add an `android: Link` section to Blood or link via a
  small C shim archive). Test 16 KiB LOAD alignment of resulting `.so`.
- **Conformance gate**: 48-case corpus (cases + images) must run through the Blood
  OCR pipeline on Linux headless + Android device; port C++ header outputs to
  `@repr(C)` records and compare exact/tolerance fields as current `conformance.rs`.

## 4. Concrete Blood snippets

```blood
// Manifest: pure-Blood packages + a C shim/static lib
Package {
    name: "app"
    entry: "app.main"
    caps: []
    deps: [
        Dep { name: "ui", source: .Path { path: "../packages/ui" }, allow_ffi: true,
              allow_callbacks: ["blood_ui_live_relayout_cb"] },
        Dep { name: "dict", source: .Path { path: "../packages/dict" } },
    ]
    ffi: Ffi {
        symbols: ["ocr_det_new", "ocr_det_run", "kana_size_run"]
        common: Link { include_dirs: ["../../native/ppocr_ncnn"],
                        lib_dirs: ["../../native/lib"], libs: ["ncnn", "m"] }
    }
}

// Existing C ABI wrapper called from Blood
@repr(C) pub struct OcrBox { pub x: i32, pub y: i32, pub w: i32, pub h: i32 }
extern service NativeOcr {
    fn ocr_det_new(param: std.ffi.CStr, bin: std.ffi.CStr) -> u64 = "ocr_det_new"
    fn ocr_det_run(handle: u64, rgb: [u8], w: i32, h: i32, mut out: [u8]) -> i32 = "ocr_det_run"
}

// bsqlite FTS5 + settings
let db = bsqlite.Database.open_writer(db_path, scratch_dir)?
defer bsqlite.Database.close(move db)
let rows = db.query_params("SELECT entry_id, definitions FROM dictionary_gloss WHERE text MATCH ? ORDER BY rowid LIMIT 2000", [bsqlite.OwnedVal.text(q)])?
let digest: [u8; 32] = std.crypto.sha256(file_bytes)
```

## 5. Risks and recommendations

1. **C++ static linking on Android** and target-specific `Ffi.Link` wiring — spike in
   Stage 0; fallback upstream add Android Link section.
2. **bsqlite feature/perf validation** (FTS5 ranking/trigger/import throughput, locking
   under worker threads) — Stage 1 gate; narrow C SQLite shim only if needed.
3. **Blood pre-alpha API churn** — pin the rev, keep update diffs small, keep
   Java/C headers synced.
4. **Missing `android-x86_64`** — use arm64 device/emulator for CI or add upstream
   target; don't assume x86 emulator works.
5. **Threading model** — design a bounded worker pool (PoolTasks/actors) for OCR and
   lookup; keep DB single-writer, UI messages on the app thread; verify cancellation/
   backpressure on large page recognition.
6. **TLS** — keep HTTP downloads behind platform host service, verify in Blood.
7. **Pure Blood image decoders/perf** — benchmark JPEG/PNG on Android sizes; Android
   host already has Bitmap decode for share/camera, desktop can use `pkg/image`/C codec
   (JXL support needs a codec seam).
8. **Release-tag vs dev divergence** — `v0.0.22` is the pinned release; dev
   `b2863773` has 135 extra commits and lacks 13 release-hardening commits, so do not
   plan against dev-only APIs (`Style`/`PaintText` scale, predictive-back preview,
   `EV_IME`, `describe_heading`, RTL). Re-verify on each release tag. In `v0.0.22`,
   custom `Fs` layers must report real `Stat.nlink`/`FileId` for `bsqlite`/`kv`
   mutable opens, and cross-package `priv` reads are rejected.
