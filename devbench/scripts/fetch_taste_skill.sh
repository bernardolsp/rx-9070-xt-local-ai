#!/usr/bin/env bash
# Fetch canonical Leonxlnx/taste-skill v2.6.0 into devbench/skills/taste-skill
# (strictly isolated inside devbench/; never modifies user ~/.omp or ~/.agents).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/skills/taste-skill"
TAG="${1:-v2.6.0}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone --depth 1 --branch "$TAG" https://github.com/Leonxlnx/taste-skill.git "$TMP/taste-skill"
rm -rf "$DEST"
mkdir -p "$ROOT/skills"
cp -R "$TMP/taste-skill/skills/taste-skill" "$DEST"
cp "$TMP/taste-skill/LICENSE" "$DEST/LICENSE" 2>/dev/null || true
echo "Installed Taste Skill ($TAG) at $DEST"
