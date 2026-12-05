#!/bin/bash
# Fill the agents' /visible/v2/ before the loop starts under protocol v2 (run once by the operator).
#   seed_visible.sh BAR_SHA ROOT [ROOT...]      ROOT: a loop folder whose visible/ the agents' containers mount
# Writes into each ROOT/visible/v2/: questions/<bench>.jsonl (the analysis-half question texts, from the question files
# in benches.sh), BAR, and optionally:
#   SEED_BASELINES=FILE   lines "<label> <benchmark> <run dir>": earlier graded runs on the analysis halves, copied to
#                         baseline/<label>/<benchmark>/ (transcripts and per-question scores, by export_visible.py).
#                         The study gave the agents the frozen and the starting harness, 3 tries each (labels
#                         frozen-t1..3 and start-t1..3).
#   SEED_AUDIT=FILE       a notes file copied to audit/ (the study's was an audit of the conventions in the harness,
#                         built from the analysis halves; it is not part of this repository).
# Needs LOOP_PROFILE (benches.sh) for the question files.
set -euo pipefail
V2=$(cd "$(dirname "$0")" && pwd); BAR=${1:?bar sha}; shift
ROOTS=("$@"); [ ${#ROOTS[@]} -gt 0 ] || { echo "give at least one loop folder (ROOT)" >&2; exit 2; }
source "$V2/benches.sh"
for r in "${ROOTS[@]}"; do
  V=$r/visible/v2; mkdir -p "$V/questions"
  python3 -I - "$V/questions" "$(qfile fdr_ana)" "$(qfile fb_ana)" "$(qfile fsc_ana)" "$(qfile fr_ana)" <<'PY'
import json, sys
from pathlib import Path
files = dict(zip(("findeepresearch", "financebench", "finsearchcomp", "finretrieval"), sys.argv[2:6]))
for bench, f in files.items():
    rows = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    Path(sys.argv[1], bench + ".jsonl").write_text("".join(
        json.dumps({"id": r.get("id") or r.get("question_id"), "question": r["question"]}, ensure_ascii=False) + "\n" for r in rows))
PY
  if [ -n "${SEED_BASELINES:-}" ]; then
    while read -r label bench run; do
      [ -n "$label" ] && [ "${label:0:1}" != "#" ] || continue
      python3 -I "$V2/export_visible.py" "$run" "$bench" "$V/baseline/$label/$bench" > /dev/null
    done < "$SEED_BASELINES"
  fi
  if [ -n "${SEED_AUDIT:-}" ]; then mkdir -p "$V/audit"; cp "$SEED_AUDIT" "$V/audit/"; fi
  echo "$BAR" > "$V/BAR"
  echo "seeded $V: $(find "$V" -path '*/baseline/*' -name generation.json | wc -l) baseline tries"
done
