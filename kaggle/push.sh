#!/usr/bin/env bash
# Upload the code and data as a private Kaggle dataset, then (with "run") start the kernel.
#   kaggle/push.sh        upload code only
#   kaggle/push.sh run    upload code and push the training kernel
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f "$HOME/.kaggle/credentials.json" ] && export KAGGLE_CONFIG_DIR="$HOME/.kaggle"

STAGE=kaggle/_staging
rm -rf "$STAGE"
mkdir -p "$STAGE/data"
cp -r src scripts pyproject.toml "$STAGE/"
cp -r data/processed "$STAGE/data/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
cat > "$STAGE/dataset-metadata.json" <<'EOF'
{"title": "code-repair-rl src", "id": "aniruduh9/code-repair-rl-src", "licenses": [{"name": "CC-BY-4.0"}]}
EOF

if kaggle datasets status aniruduh9/code-repair-rl-src >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE" -m "update $(date +%F_%T)" --dir-mode zip
else
  kaggle datasets create -p "$STAGE" --dir-mode zip
fi

if [ "${1:-}" = "run" ]; then
  kaggle kernels push -p kaggle/kernel
fi
