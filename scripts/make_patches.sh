#!/usr/bin/env bash
# Generate diffs of our AMOT modifications against upstream.
#
# We do not redistribute AMOT's source. This clones upstream, diffs our two
# modified files against it, and writes .patch files that show exactly what
# was added -- which is both the honest way to present the contribution and
# the correct way to respect their license.
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOD="$ROOT/patches/modified_upstream"
OUT="$ROOT/patches"
TMP="/tmp/amot_upstream"

if [ ! -d "$MOD" ]; then
  echo "No modified files found at $MOD"
  echo "Run scripts/populate_from_drive.py first."
  exit 1
fi

if [ ! -d "$TMP" ]; then
  echo "Cloning upstream AMOT..."
  git clone --depth 1 https://github.com/ydhcg-BoBo/AMOT.git "$TMP"
fi

for f in multitracker.py matching.py; do
  UP="$TMP/src/lib/tracker/$f"
  OURS="$MOD/$f"
  if [ -f "$UP" ] && [ -f "$OURS" ]; then
    diff -u "$UP" "$OURS" > "$OUT/${f%.py}.patch" || true
    lines=$(grep -c '^+' "$OUT/${f%.py}.patch" 2>/dev/null || echo 0)
    echo "  ${f%.py}.patch   (+$lines lines)"
  else
    echo "  [skip] $f -- missing upstream or modified copy"
  fi
done

echo
echo "Apply with:  patch -p0 < patches/multitracker.patch"
