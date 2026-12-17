# Third-party notices and licences (InstantJPDictPC)

InstantJPDict (PC) is licensed under AGPL-3.0-or-later; see [LICENSE](LICENSE).
This file is the desktop app's notice/about entry point. The shared asset and
licence tree under [`assets/licenses/`](assets/licenses/) is mirrored
byte-for-byte from the Android app (PC-only extras are kept) by
`tools/sync_ppocr_core.sh`; it contains the full licence texts
(`assets/licenses/texts/`), per-component notices
(`assets/licenses/notices/`) and the generated shared index
(`assets/licenses/INDEX.txt`, whose `lib/arm64-v8a/...` paths describe the
Android packaging of the same shared components). PC-specific packaging and
catalog notes are recorded below.

## Shared components shipped by the PC build

`jpdict-core/build.rs` stages `assets/` and `fonts/` next to the binary under
`target/{profile}/`, and `packaging/build_appimage.sh` copies those same
directories into the AppImage, so every notice and licence text below travels
with the desktop app.

| Component | Licence | Notice / text |
|---|---|---|
| InstantJPDictPC binary, `jpdict-core`, `jpdict-ui` | AGPL-3.0-or-later | [LICENSE](LICENSE); `assets/licenses/texts/agpl-3.0.txt` |
| **Rune** (`anomalyco/rune`, `dev` @ `da556304d781a9a112eefec58b3aa16693ff5bbb`) — shared UI runtime; also patches the `wgpu`, `winit`, `sctk-adwaita`, `parley_engine`, `wgpu-hal` and `naga` forks at that rev | MIT (Rune); MIT/Apache-2.0 per transitive crate; OFL-1.1 for Rune's bundled fonts | `assets/licenses/notices/rune.txt`, `assets/licenses/texts/rust/rune-LICENSE`, `assets/licenses/texts/rust/rune-THIRD_PARTY_NOTICES.md`, and the row-per-crate Rust section of `assets/licenses/INDEX.txt` |
| Rune's transitive Rust closure (reproduced from `rune_overlay/Cargo.lock`, including AccessKit, jni, ndk, parley_engine, wgpu, winit, naga, taffy, zune-inflate, …) | per crate (MIT/Apache/MPL/OFL as declared) | per-crate rows and texts under `assets/licenses/texts/rust/`, plus canonical `assets/licenses/texts/{mit,apache-2.0,ofl-1.1}.txt` fallbacks |
| `jpdict-core` Rust dependency closure (SQLite/rusqlite, zip, sha2, image/imageproc, ttf-parser, uniffi, …) | per crate (MPL-2.0 for uniffi, MIT/Apache otherwise, bundled SQLite public domain) | Rust section of `assets/licenses/INDEX.txt` and `assets/licenses/texts/rust/`; the desktop `Cargo.lock` is the source of truth for desktop-only crates |
| Canonical overlay fonts `fonts/NotoSansJP-Regular.ttf`, `fonts/NotoSerifJP-Regular.ttf` | OFL-1.1 | `assets/licenses/texts/ofl-1.1.txt`, `assets/licenses/notices/noto-sans-jp.txt`, `noto-serif-jp.txt` |
| PP-OCRv6 small detection/recognition models + `vocab.json` | Apache-2.0 | `assets/licenses/texts/apache-2.0.txt`, `assets/licenses/notices/paddleocr-pp-ocrv6.txt` |
| Kana-size model `kana_size/nb_all.*` | CC BY-SA 4.0 (weights; code AGPL-3.0) | `assets/licenses/notices/kana-size-model.txt`, `assets/licenses/texts/cc-by-sa-4.0.txt` |
| ncnn (pinned fork `holopengin/ncnn@44d6b005`) | BSD-3-Clause | `assets/licenses/texts/bsd-3-clause-ncnn.txt`, `assets/licenses/notices/ncnn.txt` |
| Kanjium pitch accents `assets/dictionaries/kanjium_pitch_accents.zip` | CC BY-SA 4.0 | `assets/dictionaries/PROVENANCE.txt`, `assets/licenses/notices/kanjium-pitch-accents.txt` |
| KRADFILE/JMdict-derived components & variants, char LM, deinflection rules, kana sound-change rules, catalog metadata | CC BY-SA 4.0 / Unicode-3.0 / GPL-3.0 / public domain / AGPL-3.0 as applicable | `assets/licenses/notices/` and `texts/`; see `assets/licenses/INDEX.txt` and `PROVENANCE.txt` next to each asset |

## Rust dependency note

The Android licence bundle carries rows for the `nav_graph_core` and
`rune_overlay` closures; `rune_overlay` includes the complete Rune workspace
and its patched forks, so the desktop Rune attribution is complete. The desktop
binary additionally links a few desktop-only crates from its root `Cargo.lock`
(for example `zbus`, `rfd`, `jxl-oxide`, `fontdue`, `directories`); their
licence texts are in the crates' published sources and should be added here if
the desktop UI gains a full in-app licence viewer. No notice is omitted for the
shared components above.

## Bundled pitch dictionary (PC packaging)

The Kanjium pitch accents zip ships next to the binary: `jpdict-core/build.rs`
copies `assets/` (including `assets/dictionaries/`) to
`target/{profile}/assets/`, and `packaging/build_appimage.sh` bundles those
files into the AppImage. On first start the desktop app imports it into
`dictionary.sqlite` once and marks it built-in (stable title family
"Kanjium Pitch Accents"); the manager does not let the user delete that row,
and nothing is downloaded. The pin in `assets/dictionaries/PROVENANCE.txt`
(entry count, size, SHA-256 and source ref) is verified against the artifact;
its shared notice is `assets/licenses/notices/kanjium-pitch-accents.txt` and its
licence text is `assets/licenses/texts/cc-by-sa-4.0.txt`.

## Catalog downloads (not bundled)

Jitendex and KANJIDIC are **not** bundled in the repository, binary or AppImage.
They are optional one-click downloads from the pinned catalog
[`assets/catalog/dictionaries.json`](assets/catalog/dictionaries.json); the
installed zip's own attribution travels inside it. The PC-specific notices
[`assets/licenses/notices/jitendex.txt`](assets/licenses/notices/jitendex.txt)
and [`assets/licenses/notices/kanjidic.txt`](assets/licenses/notices/kanjidic.txt)
record the upstream release, SHA-256, licence and share-alike terms for those
downloads.
The pitch dictionary **is** bundled and auto-installed as a built-in (see
`assets/dictionaries/PROVENANCE.txt`); it never appears as a catalog row.

## AppImage

`packaging/build_appimage.sh` copies `target/release/assets` (including
`assets/licenses/`) and `target/release/fonts` into the AppDir next to the
binary, so this file's references resolve inside the AppImage as well.
