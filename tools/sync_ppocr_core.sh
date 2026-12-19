#!/usr/bin/env bash
# Keep the shared OCR backend and bundled assets in lockstep with the Android
# app, and keep Android's conformance corpus in lockstep with this repo.
#
# The Android app and this repo compile the same native cores and ship the
# same model/data assets:
#   InstantJPDict:      app/src/main/cpp/{ppocr_ncnn_core,kana_size_core}.{h,cpp}
#   InstantJPDictPC:    native/ppocr_ncnn/ppocr_ncnn_core.{h,cpp}
#                       native/kana_size/kana_size_core.{h,cpp}
# The JNI shells and the C ABI shells are platform shells and are allowed to
# differ.
#
# Model assets, shared pipeline data, fonts, the bundled pitch dictionary and
# the licence/notice tree are mirrored mobile -> PC byte-for-byte:
#   PP-OCRv6_small_ncnn/*, kana_size/*, deinflect.json, catalog, components,
#   lm, variants, fonts/*.ttf, assets/dictionaries/*, and the whole
#   assets/licenses/ tree (PC-only extras are kept).
#
# The conformance corpus goes the other way (PC -> mobile): this script
# mirrors tests/conformance/cases/*.json and the top-level tests/conformance/
# images/* into the Android checkout's app/src/test/resources/conformance/ and
# rewrites its generated PIN.txt. The recognition/char_placement image folders
# stay PC-hosted on purpose (see the mobile conformance README).
#
# The Rune git pin must match between this repo's root and jpdict-ui
# Cargo.toml files and the Android rune_overlay/Cargo.toml, with no
# [patch.crates-io] entries (Rune ships zero vendored crates); that check is
# integrated here (tools/check_rune_pin.sh) so both pre-commit hooks run it.
#
# Usage:
#   tools/sync_ppocr_core.sh --check  /path/to/InstantJPDict   # CI / pre-commit
#   tools/sync_ppocr_core.sh --update /path/to/InstantJPDict   # mirror
#
# A native-core/asset change must land in the Android repo first; PC mirrors
# it, never the other way around. Conformance cases are the exception: PC is
# their source of truth and --update copies them into the Android checkout.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
MODE=""
MOBILE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check; shift;;
    --update) MODE=update; shift;;
    -*) echo "unknown arg: $1" >&2; exit 1;;
    *) MOBILE="$1"; shift;;
  esac
done
[ -n "$MODE" ] && [ -n "$MOBILE" ] || {
  echo "usage: $0 --check|--update /path/to/InstantJPDict" >&2
  exit 1
}

status=0

# mobile-relative source | PC-relative destination
FILES=(
  "app/src/main/cpp/ppocr_ncnn_core.h|native/ppocr_ncnn/ppocr_ncnn_core.h"
  "app/src/main/cpp/ppocr_ncnn_core.cpp|native/ppocr_ncnn/ppocr_ncnn_core.cpp"
  "app/src/main/cpp/kana_size_core.h|native/kana_size/kana_size_core.h"
  "app/src/main/cpp/kana_size_core.cpp|native/kana_size/kana_size_core.cpp"

  "app/src/main/assets/PP-OCRv6_small_ncnn/PROVENANCE.txt|assets/PP-OCRv6_small_ncnn/PROVENANCE.txt"
  "app/src/main/assets/PP-OCRv6_small_ncnn/det.param|assets/PP-OCRv6_small_ncnn/det.param"
  "app/src/main/assets/PP-OCRv6_small_ncnn/det.bin|assets/PP-OCRv6_small_ncnn/det.bin"
  "app/src/main/assets/PP-OCRv6_small_ncnn/rec_dyn.param|assets/PP-OCRv6_small_ncnn/rec_dyn.param"
  "app/src/main/assets/PP-OCRv6_small_ncnn/rec_dyn.bin|assets/PP-OCRv6_small_ncnn/rec_dyn.bin"
  "app/src/main/assets/PP-OCRv6_small_ncnn/vocab.json|assets/PP-OCRv6_small_ncnn/vocab.json"
  "app/src/main/assets/PP-OCRv6_small_ncnn/rec_remap.txt|assets/PP-OCRv6_small_ncnn/rec_remap.txt"

  "app/src/main/assets/kana_size/PROVENANCE.txt|assets/kana_size/PROVENANCE.txt"
  "app/src/main/assets/kana_size/nb_all.param|assets/kana_size/nb_all.param"
  "app/src/main/assets/kana_size/nb_all.bin|assets/kana_size/nb_all.bin"

  "app/src/main/assets/deinflect.json|assets/deinflect.json"
  "app/src/main/assets/catalog/dictionaries.json|assets/catalog/dictionaries.json"
  "app/src/main/assets/components/krad_components.txt|assets/components/krad_components.txt"
  "app/src/main/assets/components/PROVENANCE.txt|assets/components/PROVENANCE.txt"
  "app/src/main/assets/lm/char_lm.bin|assets/lm/char_lm.bin"
  "app/src/main/assets/lm/PROVENANCE.txt|assets/lm/PROVENANCE.txt"
  "app/src/main/assets/variants/kanji_variants.txt|assets/variants/kanji_variants.txt"
  "app/src/main/assets/variants/PROVENANCE.txt|assets/variants/PROVENANCE.txt"

  # Canonical bundled overlay faces (mobile is the visual source of truth).
  "app/src/main/assets/fonts/NotoSansJP-Regular.ttf|fonts/NotoSansJP-Regular.ttf"
  "app/src/main/assets/fonts/NotoSerifJP-Regular.ttf|fonts/NotoSerifJP-Regular.ttf"

  # Bundled pitch dictionary: one path on both platforms.
  "app/src/main/assets/dictionaries/kanjium_pitch_accents.zip|assets/dictionaries/kanjium_pitch_accents.zip"
  "app/src/main/assets/dictionaries/PROVENANCE.txt|assets/dictionaries/PROVENANCE.txt"

  # Shared test fixture: the Android conformance runner resolves
  # `definitions_ref` cases through this copy.
  "app/src/test/resources/jitendex/entries.json|tests/data/jitendex/entries.json"
)

# mobile-relative tree | PC-relative tree
# Every file under the mobile tree must exist byte-identically under the PC
# tree. PC-only extras (for example notices for catalog downloads) stay put:
# this is a subset mirror, not a destructive rsync.
TREES=(
  "app/src/main/assets/licenses|assets/licenses"
)

for entry in "${FILES[@]}"; do
  IFS='|' read -r src dst <<< "$entry"
  src_path="$MOBILE/$src"
  dst_path="$HERE/$dst"

  if [ ! -f "$src_path" ]; then
    echo "ERROR: missing mobile file: $src_path" >&2
    status=1
    continue
  fi

  if [ "$MODE" = update ]; then
    mkdir -p "$(dirname "$dst_path")"
    cp "$src_path" "$dst_path"
    echo "copied $dst"
  else
    if [ ! -f "$dst_path" ]; then
      echo "MISSING: $dst (PC copy)" >&2
      status=1
    elif ! cmp -s "$src_path" "$dst_path"; then
      echo "DIFFERS: $dst (mobile $src)" >&2
      status=1
    else
      echo "ok: $dst"
    fi
  fi
done

for entry in "${TREES[@]}"; do
  IFS='|' read -r src dst <<< "$entry"
  src_root="$MOBILE/$src"
  dst_root="$HERE/$dst"

  if [ ! -d "$src_root" ]; then
    echo "ERROR: missing mobile tree: $src_root" >&2
    status=1
    continue
  fi

  copied=0
  checked=0
  tree_mismatches=0
  while IFS= read -r -d '' src_path; do
    rel="${src_path#"$src_root"/}"
    dst_path="$dst_root/$rel"
    if [ "$MODE" = update ]; then
      mkdir -p "$(dirname "$dst_path")"
      cp "$src_path" "$dst_path"
      copied=$((copied + 1))
    else
      checked=$((checked + 1))
      if [ ! -f "$dst_path" ]; then
        echo "MISSING: $dst/$rel (PC copy of mobile $src/$rel)" >&2
        tree_mismatches=$((tree_mismatches + 1))
      elif ! cmp -s "$src_path" "$dst_path"; then
        echo "DIFFERS: $dst/$rel (mobile $src/$rel)" >&2
        tree_mismatches=$((tree_mismatches + 1))
      fi
    fi
  done < <(find "$src_root" -type f -print0 | LC_ALL=C sort -z)

  if [ "$MODE" = update ]; then
    echo "mirrored tree $src -> $dst ($copied files)"
  elif [ "$tree_mismatches" = 0 ]; then
    echo "ok: tree $dst ($checked files match mobile $src)"
  else
    echo "tree $dst: $tree_mismatches of $checked mobile files missing/differ" >&2
    status=1
  fi
done

# ── Conformance corpus: PC -> mobile ────────────────────────────────────────
# Cases and all images (including the nested char_placement/ and recognition/
# directories) are copied byte-for-byte; the mobile directory carries no
# extras. PIN.txt is rewritten from the PC tree so the recorded provenance
# cannot be hand-edited stale.

# Recursive file manifest, relative to the directory, LC_ALL=C sorted.
corpus_files() {
  ( cd "$1" && find . -type f -printf '%P\n' | LC_ALL=C sort )
}

manifest_hash() {
  local dir="$1"
  (
    cd "$dir"
    find . -type f -printf '%P\0' | LC_ALL=C sort -z |
      while IFS= read -r -d '' name; do
        sha256sum -- "$name"
      done
  ) | sha256sum | cut -d' ' -f1
}

file_count() {
  find "$1" -type f | wc -l | tr -d ' '
}

# sync_corpus_dir <label> <pc_dir> <mobile_dir>
# Copies exactly the PC files (recursively) into the mobile dir; fails --check
# on a missing, differing or extra mobile file.
sync_corpus_dir() {
  local label="$1" pc_dir="$2" mob_dir="$3"
  local pc_list mob_list name
  if [ ! -d "$pc_dir" ]; then
    echo "MISSING: PC conformance $label directory $pc_dir" >&2
    return 1
  fi
  pc_list=$(corpus_files "$pc_dir")

  if [ "$MODE" = update ]; then
    mkdir -p "$mob_dir"
    # Drop files the PC corpus no longer has (exact mirror), then prune
    # directories left empty by removed files.
    while IFS= read -r name; do
      [ -n "$name" ] || continue
      if ! printf '%s\n' "$pc_list" | grep -Fxq -- "$name"; then
        rm -f -- "$mob_dir/$name"
        echo "removed stale $label: $name"
      fi
    done < <(corpus_files "$mob_dir")
    find "$mob_dir" -mindepth 1 -depth -type d -empty -delete
    while IFS= read -r name; do
      [ -n "$name" ] || continue
      mkdir -p "$(dirname "$mob_dir/$name")"
      cp -- "$pc_dir/$name" "$mob_dir/$name"
    done <<< "$pc_list"
    echo "synced $label -> $mob_dir ($(printf '%s\n' "$pc_list" | grep -c . || true) files)"
    return 0
  fi

  if [ ! -d "$mob_dir" ]; then
    echo "MISSING: mobile conformance $label directory $mob_dir" >&2
    return 1
  fi
  mob_list=$(corpus_files "$mob_dir")
  local local_status=0
  if [ "$pc_list" != "$mob_list" ]; then
    local missing extra
    missing=$(comm -23 <(printf '%s\n' "$pc_list") <(printf '%s\n' "$mob_list"))
    extra=$(comm -13 <(printf '%s\n' "$pc_list") <(printf '%s\n' "$mob_list"))
    if [ -n "$missing" ]; then
      while IFS= read -r name; do
        [ -n "$name" ] && echo "MISSING mobile conformance $label: $name" >&2
      done <<< "$missing"
    fi
    if [ -n "$extra" ]; then
      while IFS= read -r name; do
        [ -n "$name" ] && echo "EXTRA mobile conformance $label: $name (not in PC corpus)" >&2
      done <<< "$extra"
    fi
    local_status=1
  fi
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    if [ -f "$mob_dir/$name" ] && ! cmp -s -- "$pc_dir/$name" "$mob_dir/$name"; then
      echo "DIFFERS mobile conformance $label: $name" >&2
      local_status=1
    fi
  done <<< "$pc_list"
  if [ "$local_status" = 0 ]; then
    echo "ok: conformance $label ($(printf '%s\n' "$pc_list" | grep -c . || true) files)"
  fi
  return "$local_status"
}

PC_CASES="$HERE/tests/conformance/cases"
PC_IMAGES="$HERE/tests/conformance/images"
MOB_CONF="$MOBILE/app/src/test/resources/conformance"
MOB_CASES="$MOB_CONF/cases"
MOB_IMAGES="$MOB_CONF/images"
PIN="$MOB_CONF/PIN.txt"

sync_corpus_dir "cases" "$PC_CASES" "$MOB_CASES" || status=1
sync_corpus_dir "images" "$PC_IMAGES" "$MOB_IMAGES" || status=1

cases_n=$(file_count "$PC_CASES")
cases_hash=$(manifest_hash "$PC_CASES")
images_n=$(file_count "$PC_IMAGES")
images_hash=$(manifest_hash "$PC_IMAGES")
pc_commit=$(git -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)

if [ "$MODE" = update ]; then
  mkdir -p "$MOB_CONF"
  {
    echo "# GENERATED by InstantJPDictPC tools/sync_ppocr_core.sh --update — do not edit."
    echo "# Android copies of the PC conformance corpus are byte-identical;"
    echo "# see README.md beside this file."
    echo "source_commit $pc_commit"
    echo "cases $cases_n"
    echo "cases_sha256 $cases_hash"
    echo "images $images_n"
    echo "images_sha256 $images_hash"
  } > "$PIN"
  echo "wrote conformance PIN -> $PIN ($cases_n cases, $images_n images)"
else
  if [ ! -f "$PIN" ]; then
    echo "MISSING mobile conformance PIN: $PIN" >&2
    status=1
  else
    pin_value() { sed -n "s/^$1 //p" "$PIN" | head -n1; }
    pin_status=0
    [ "$(pin_value cases)" = "$cases_n" ] || {
      echo "STALE conformance PIN cases: have '$(pin_value cases)', PC has '$cases_n'" >&2
      pin_status=1
    }
    [ "$(pin_value cases_sha256)" = "$cases_hash" ] || {
      echo "STALE conformance PIN cases_sha256: have '$(pin_value cases_sha256)', PC has '$cases_hash'" >&2
      pin_status=1
    }
    [ "$(pin_value images)" = "$images_n" ] || {
      echo "STALE conformance PIN images: have '$(pin_value images)', PC has '$images_n'" >&2
      pin_status=1
    }
    [ "$(pin_value images_sha256)" = "$images_hash" ] || {
      echo "STALE conformance PIN images_sha256: have '$(pin_value images_sha256)', PC has '$images_hash'" >&2
      pin_status=1
    }
    pin_commit=$(pin_value source_commit)
    if [ "$pin_commit" != "$pc_commit" ]; then
      echo "note: conformance PIN records source_commit $pin_commit (PC HEAD is $pc_commit)" >&2
    fi
    if [ "$pin_status" = 0 ]; then
      echo "ok: conformance PIN ($cases_n cases, $images_n images)"
    else
      status=1
    fi
  fi
fi

# ── Rune pin / zero-patch guard ─────────────────────────────────────────────
if [ -f "$HERE/tools/check_rune_pin.sh" ]; then
  if ! bash "$HERE/tools/check_rune_pin.sh" "$MOBILE"; then
    status=1
  fi
fi

if [ "$status" != 0 ]; then
  if [ "$MODE" = check ]; then
    echo "Shared OCR backend / assets / corpus out of sync; run: $0 --update $MOBILE" >&2
  fi
  exit 1
fi
