#!/usr/bin/env bash
# Guard the Rune pin shared by both frontends.
#
# The PC app (root Cargo.toml, jpdict-ui/Cargo.toml) and the Android Rune host
# (InstantJPDict/rune_overlay/Cargo.toml) must depend on the same Rune `dev`
# revision. Rune 8fba5ae (and current `dev`) ships zero vendored crates and
# requires no `[patch.crates-io]` entries in downstream workspaces, so both
# workspaces must carry an empty patch set: the shared UI crate and both hosts
# resolve a single `rune` crate, and Android's vendored `dev.rune.*` Kotlin
# bindings are copied from that exact checkout.
#
# Usage:
#   tools/check_rune_pin.sh [/path/to/InstantJPDict]
#
# Default mobile checkout: $INSTANTJPDICT_MOBILE or ../InstantJPDict.
# Invoked by tools/sync_ppocr_core.sh, so both pre-commit hooks enforce it.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
PC_TOML="$HERE/Cargo.toml"
UI_TOML="$HERE/jpdict-ui/Cargo.toml"
MOBILE="${1:-${INSTANTJPDICT_MOBILE:-$HERE/../InstantJPDict}}"
MOBILE_TOML="$MOBILE/rune_overlay/Cargo.toml"

if [ ! -f "$PC_TOML" ]; then
  echo "check_rune_pin: missing $PC_TOML" >&2
  exit 1
fi
if [ ! -f "$UI_TOML" ]; then
  echo "check_rune_pin: missing $UI_TOML" >&2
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
patch_keys() {
  awk '
    /^[[:space:]]*\[patch\.crates-io\][[:space:]]*$/ { in_patch = 1; next }
    /^[[:space:]]*\[/ { in_patch = 0 }
    in_patch && /^[[:space:]]*[A-Za-z0-9_-]+[[:space:]]*=/ {
      line = $0
      sub(/[[:space:]]*=.*/, "", line)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
      print line
    }
  ' "$1" | LC_ALL=C sort -u
}

pc_rev=$(rune_rev "$PC_TOML")
ui_rev=$(rune_rev "$UI_TOML")
mob_rev=$(rune_rev "$MOBILE_TOML")
status=0

if [ -z "$pc_rev" ]; then
  echo "ERROR: no [dependencies] rune rev found in $PC_TOML" >&2
  status=1
fi
if [ -z "$ui_rev" ]; then
  echo "ERROR: no [dependencies] rune rev found in $UI_TOML" >&2
  status=1
fi
if [ -z "$mob_rev" ]; then
  echo "ERROR: no [dependencies] rune rev found in $MOBILE_TOML" >&2
  status=1
fi

if [ -n "$pc_rev" ] && [ -n "$ui_rev" ] && [ -n "$mob_rev" ]; then
  if [ "$pc_rev" = "$mob_rev" ] && [ "$pc_rev" = "$ui_rev" ]; then
    echo "ok: rune pin $pc_rev (PC == jpdict-ui == mobile)"
  else
    [ "$pc_rev" = "$mob_rev" ] || echo "DRIFT: rune rev differs: PC $pc_rev != mobile $mob_rev" >&2
    [ "$pc_rev" = "$ui_rev" ] || echo "DRIFT: rune rev differs: PC $pc_rev != jpdict-ui $ui_rev" >&2
    status=1
  fi
fi

# Rune ships zero vendored crates and requires no [patch.crates-io] entries.
# Any entry means a stale fork set survived a Rune bump (or an unexpected local
# patch was added without updating this check); both manifests must stay empty.
for manifest in "$PC_TOML" "$UI_TOML" "$MOBILE_TOML"; do
  keys=$(patch_keys "$manifest")
  if [ -n "$keys" ]; then
    echo "DRIFT: unexpected [patch.crates-io] entries in $manifest: $(printf '%s' "$keys" | tr '\n' ' ')" >&2
    echo "       Rune 8fba5ae ships zero vendored crates and requires no patches" >&2
    status=1
  fi
done
if [ "$status" = 0 ]; then
  echo "ok: [patch.crates-io] is empty (zero-patch Rune pin)"
fi

exit "$status"
