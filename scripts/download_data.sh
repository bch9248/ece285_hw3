#!/usr/bin/env bash
# Download the Kaggle dataset rushilprajapati/data-final and keep only data/Histopathology (5179 PNGs).
# The zip is 2.3 GB (all six classes), so by default it goes to local /tmp, not the quota-limited home dir.
# Usage: bash scripts/download_data.sh [DEST]      (default DEST=/tmp/$USER/histo)
# Needs a Kaggle API token: ~/.kaggle/access_token (new style) or ~/.kaggle/kaggle.json.
set -euo pipefail
DEST="${1:-/tmp/$USER/histo}"
mkdir -p "$DEST"
export PATH="$HOME/.local/bin:$PATH"
command -v kaggle >/dev/null || pip install --user kaggle
cd "$DEST"
if [ ! -d data/Histopathology ]; then
  kaggle datasets download rushilprajapati/data-final -p .
  unzip -q -o data-final.zip 'data/Histopathology/*' -d .
  rm -f data-final.zip
fi
echo ">> $(ls data/Histopathology | wc -l) images in $DEST/data/Histopathology"
