#!/bin/bash
# Pack everything worth keeping into one file: final model weights (no optimizer state),
# tokenizer, stage markers, eval logs and the comparison table.
# Download it from the chat page (/download?key=...) before destroying the machine.
set -euo pipefail
BASE=${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}
OUT="$BASE/rotbot_models.tar"
[ -f "$OUT" ] && { echo "already packaged: $OUT"; exit 0; }
cp -f comparison.md brainrot_run.log "$BASE/" 2>/dev/null || true
cd "$BASE"
FILES=(tokenizer)
for f in comparison.md brainrot_run.log; do [ -f "$f" ] && FILES+=("$f"); done
for d in base_checkpoints/d24 chatsft_checkpoints/d24 chatsft_checkpoints/brainrot; do
    [ -d "$d" ] || continue
    LAST=$(ls "$d"/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt/\1/' | sort -n | tail -1)
    FILES+=("$d/model_$LAST.pt" "$d/meta_$LAST.json")
done
FILES+=($(ls .done_* *eval*.log 2>/dev/null || true))
tar -cf "$OUT.tmp" "${FILES[@]}"
mv "$OUT.tmp" "$OUT"
echo "packaged $(du -h "$OUT" | cut -f1) -> $OUT"
