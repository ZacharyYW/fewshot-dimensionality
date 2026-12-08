#!/usr/bin/env bash
# Download Sorscher et al.'s reference code and concept list at a pinned commit.
# Their repo has no license, so it is fetched into a git-ignored folder, not committed.
set -euo pipefail
SHA=fee5d47334cfda2f533bb92c6ab6e0c581d61daa
BASE="https://raw.githubusercontent.com/bsorsch/geometry-fewshot-learning/$SHA"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/reference/sorscher"
mkdir -p "$DEST" "$ROOT/data"
for f in embeddings.py generalization_error.py Embeddings.ipynb; do
  curl -fsSL "$BASE/$f" -o "$DEST/$f"
done
for f in evaluation_class_wnids.npy evaluation_class_names.npy; do
  curl -fsSL "$BASE/$f" -o "$ROOT/data/$f"
done
echo "Reference code -> $DEST"
echo "Concept list   -> $ROOT/data/evaluation_class_wnids.npy (1000 wnids)"
