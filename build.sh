#!/usr/bin/env bash
# build.sh — compile a .skill file from the skill source directory.
#
# A .skill file is just a zip archive containing a single top-level folder
# (matching the skill name) with a SKILL.md at its root, plus any bundled
# scripts/, references/, and assets/ subdirectories. The .skill extension
# is what Claude's UI looks for when installing.
#
# Usage:
#     ./build.sh                      # defaults to ./numpy-computer-vision
#     ./build.sh path/to/skill-dir    # package a different skill directory
#
# Requires: zip (pre-installed on macOS and most Linux distros;
#           Debian/Ubuntu: apt install zip).

set -euo pipefail

SKILL_DIR="${1:-numpy-computer-vision}"

# Basic sanity checks
if [[ ! -d "$SKILL_DIR" ]]; then
  echo "error: '$SKILL_DIR' is not a directory" >&2
  exit 1
fi
if [[ ! -f "$SKILL_DIR/SKILL.md" ]]; then
  echo "error: '$SKILL_DIR/SKILL.md' not found — every skill must have SKILL.md at its root" >&2
  exit 1
fi

SKILL_NAME="$(basename "$SKILL_DIR")"
OUTPUT="${SKILL_NAME}.skill"

# Remove any previous build so we don't accidentally ship stale files
rm -f "$OUTPUT"

# Zip the directory. -r = recursive. -X strips extra file attrs (cleaner, portable).
# We exclude junk that shouldn't ship: __pycache__, .DS_Store, .git, editor swap files.
zip -rX "$OUTPUT" "$SKILL_NAME" \
    -x "*/__pycache__/*" \
    -x "*.pyc" \
    -x "*/.DS_Store" \
    -x "*/.git/*" \
    -x "*.swp"

echo
echo "✅ Built $OUTPUT"
echo "   Install: upload this file in Claude → Settings → Capabilities → Skills."
echo "   Inspect: unzip -l $OUTPUT"
