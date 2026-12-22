#!/usr/bin/env bash
# WP7 Colab offload: pack the working tree (tracked + untracked, minus gitignored, minus training_logs)
# and the BC checkpoints into one tarball to upload to Google Drive (MyDrive/go1/).
# Usage: scripts/pack_for_colab.sh [out.tar.gz]      default: dist/go1_colab_<UTC>.tar.gz
# The working tree is packed as is (uncommitted changes included), so Colab runs the same code
# as the Mac; the tarball's git commit and dirty-file list are in COLAB_BUNDLE.txt inside it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${1:-dist/go1_colab_$(date -u +%Y%m%dT%H%M%SZ).tar.gz}"
mkdir -p "$(dirname "$OUT")"
LIST="$(mktemp)"
{ git ls-files; git ls-files --others --exclude-standard; } | grep -v '^training_logs/' | grep -v '^dist/' | grep -v '^RUN_MANIFEST' | grep -v '^runs_' | grep -v '^results/' | grep -v '\.tar$' | grep -v '\.DS_Store$' \
  | while read -r f; do [ -f "$f" ] && echo "$f"; done > "$LIST"
for s in 1 2 3; do
  for f in go1_bc_policy.zip go1_bc_policy.zip.meta.json bc_record.json; do
    p="runs/bc/bc_s$s/$f"; [ -f "$p" ] && echo "$p" >> "$LIST" || { echo "missing $p"; exit 1; }
  done
done
{ echo "packed_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "git_commit: $(git rev-parse HEAD)";
  echo "dirty_files:"; git status --porcelain | sed 's/^/  /'; } > COLAB_BUNDLE.txt
echo COLAB_BUNDLE.txt >> "$LIST"
COPYFILE_DISABLE=1 tar -czf "$OUT" -T "$LIST"
rm -f "$LIST" COLAB_BUNDLE.txt
echo "packed $(wc -l < <(tar -tzf "$OUT")) files, $(du -h "$OUT" | cut -f1) -> $OUT"
echo "upload to Google Drive as MyDrive/go1/go1_colab.tar.gz"
