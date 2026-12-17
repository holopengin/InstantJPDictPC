#!/usr/bin/env bash
# Guard the Rune pin shared by both frontends.
#
# The PC app (root Cargo.toml) and the Android Rune host
# (InstantJPDict/rune_overlay/Cargo.toml) must depend on the same Rune `dev`
# revision and patch the same crates-io forks at that same revision: the
# shared UI crate and both hosts resolve a single `rune` crate, and Android's
# vendored `dev.rune.*` Kotlin bindings are copied from that exact checkout.
#
# Usage:
#   tools/check_rune_pin.sh [/path/to/InstantJPDict]
#
# Default mobile checkout: $INSTANTJPDICT_MOBILE or ../InstantJPDict.
# Invoked by tools/sync_ppocr_core.sh, so both pre-commit hooks enforce it.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
PC_TOML="$HERE/Cargo.toml"
MOBILE="${1:-${INSTANTJPDICT_MOBILE:-$HERE/../InstantJPDict}}"
MOBILE_TOML="$MOBILE/rune_overlay/Cargo.toml"

if [ ! -f "$PC_TOML" ]; then
  echo "check_rune_pin: missing $PC_TOML" >&2
  exit 1
fi
if [ ! -f "$MOBILE_TOML" ]; then
  echo "check_rune_pin: missing $MOBILE_TOML (pass /path/to/InstantJPDict)" >&2
  exit 1
fi

# The revision on the `rune = { ... rev = "<sha>" ... }` dependency line.
rune_rev() {
  sed -n 's/^[[:space:]]*rune[[:space:]]*=[[:space:]]*{[^}]*rev[[:space:]]*=[[:space:]]*"\([0-9a-f]\{40\}\)".*/\1/p' "$1" | head -n1
}

# Every `name = { ... }` key in [patch.crates-io], sorted one per line.
patch_rows() {
  awk '
    /^[[:space:]]*\[patch\.crates-io\][[:space:]]*$/ { in_patch = 1; next }
    /^[[:space:]]*\[/ { in_patch = 0 }
    in_patch && /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=/ {
      line = $0
      sub(/[[:space:]]*=.*/, "", line)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
      print line " " $0
    }
  ' "$1"
}

patch_keys() {
  patch_rows "$1" | awk '{ print $1 }' | LC_ALL=C sort -u
}

patch_rev() {
  local file="$1" key="$2"
  patch_rows "$file" | awk -v k="$key" '$1 == k { print }' |
    sed -n 's/.*rev[[:space:]]*=[[:space:]]*"\([0-9a-f]\{40\}\)".*/\1/p' | head -n1
}

pc_rev=$(rune_rev "$PC_TOML")
mob_rev=$(rune_rev "$MOBILE_TOML")
status=0

if [ -z "$pc_rev" ]; then
  echo "ERROR: no [dependencies] rune rev found in $PC_TOML" >&2
  status=1
fi
if [ -z "$mob_rev" ]; then
  echo "ERROR: no [dependencies] rune rev found in $MOBILE_TOML" >&2
  status=1
fi

if [ -n "$pc_rev" ] && [ -n "$mob_rev" ]; then
  if [ "$pc_rev" = "$mob_rev" ]; then
    echo "ok: rune pin $pc_rev (PC == mobile)"
  else
    echo "DRIFT: rune rev differs: PC $pc_rev != mobile $mob_rev" >&2
    status=1
  fi
fi

pc_patches=$(patch_keys "$PC_TOML")
mob_patches=$(patch_keys "$MOBILE_TOML")
if [ "$pc_patches" = "$mob_patches" ]; then
  echo "ok: [patch.crates-io] sets match ($(printf '%s\n' "$pc_patches" | grep -c . || true) entries)"
else
  only_pc=$(comm -23 <(printf '%s\n' "$pc_patches") <(printf '%s\n' "$mob_patches"))
  only_mob=$(comm -13 <(printf '%s\n' "$pc_patches") <(printf '%s\n' "$mob_patches"))
  [ -z "$only_pc" ] || echo "DRIFT: [patch.crates-io] only in PC: $(echo $only_pc)" >&2
  [ -z "$only_mob" ] || echo "DRIFT: [patch.crates-io] only in mobile: $(echo $only_mob)" >&2
  status=1
fi

# Each patched fork must be pinned to the same Rune rev as well.
while IFS= read -r key; do
  [ -n "$key" ] || continue
  pr=$(patch_rev "$PC_TOML" "$key")
  mr=$(patch_rev "$MOBILE_TOML" "$key")
  if [ -n "$pc_rev" ] && [ "$pr" != "$pc_rev" ]; then
    echo "DRIFT: PC patch $key rev '${pr:-?}' != rune rev $pc_rev" >&2
    status=1
  fi
  if [ -n "$mob_rev" ] && [ "$mr" != "$mob_rev" ]; then
    echo "DRIFT: mobile patch $key rev '${mr:-?}' != rune rev $mob_rev" >&2
    status=1
  fi
done <<< "$pc_patches"

exit "$status"
