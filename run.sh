#!/bin/bash
# bash run.sh : sends the scripts newcomer/*.py to GitHub, runs them there, prints what they print (about 3 minutes)
set -euo pipefail
cd "$(dirname "$0")"; R=lisa-analysis-tools/lisa-analysis-tools; B=trial-docs-newcomer
git add newcomer .github/workflows/tests-dev.yml
git diff --cached --quiet || git commit -q -m "Trial: scripts of a newcomer"
git push -q https://github.com/$R.git HEAD:refs/heads/$B 2>&1 | grep -v "^remote:" || true
id=$(gh workflow run tests-dev.yml -R $R --ref $B -f notebooks=none -f pages=no | grep -o "[0-9]*$"); echo "run $id"
for i in $(seq 60); do [ "$(gh run view $id -R $R --json status --jq .status)" = completed ] && break; sleep 8; done
rm -rf /tmp/newcomer_out; gh run download $id -R $R -n docs-pass -D /tmp/newcomer_out; cat /tmp/newcomer_out/executed/scripts.txt
