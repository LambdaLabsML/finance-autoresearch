# Benchmark halves for the loop's protocol v2 (sourced by evaluate_v2.sh, submit_chunks.sh and run_chunks.sh).
# Chunk benches: <bench>_eval (evaluation half: scores only reach the agents as a per-benchmark summary),
# <bench>_ana (analysis half: the agents read its transcripts and per-question scores), fa2 (practice set, tracked only),
# <bench>_probe (an agent's quick check: analysis-half questions it chose, listed in PROBE_DIR/<benchmark>.jsonl).
#
# Settings come from the loop's cluster profile, lab/clusters/$LOOP_PROFILE.env: BENCH_DIR (the benchmarks folder; its
# layout is in README.md), BENCH_PY (the Python that runs the benchmarks' graders) and RUNS_ROOT (where the loop's runs
# are written; LOOP_RUNS overrides it). LOOP_SPLIT_FILE (default $BENCH_DIR/splits.json) is the fixed split of each
# benchmark into analysis and evaluation halves. The graders and question files are not part of this repository.
_V2_TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${LOOP_PROFILE:?set LOOP_PROFILE, the cluster profile for the loop runs (lab/clusters/<name>.env)}"
profile_var() { (source "$_V2_TOP/lab/clusters/$LOOP_PROFILE.env" > /dev/null && printf '%s' "${!1:-}"); }
BD=$(profile_var BENCH_DIR); PY=$(profile_var BENCH_PY); RUNS=${LOOP_RUNS:-$(profile_var RUNS_ROOT)}
[ -n "$BD" ] && [ -n "$PY" ] && [ -n "$RUNS" ] ||
  { echo "lab/clusters/$LOOP_PROFILE.env needs BENCH_DIR, BENCH_PY and RUNS_ROOT for protocol v2" >&2; exit 2; }
export LOOP_SPLIT_FILE=${LOOP_SPLIT_FILE:-$BD/splits.json}
EVAL_BENCHES="fsc_eval fr_eval fb_eval fdr_eval"
qfile() { case $1 in
  fsc_eval) echo $BD/finsearchcomp/questions_eval.jsonl ;;   fsc_ana) echo $BD/finsearchcomp/questions_analysis.jsonl ;;
  fr_eval) echo $BD/finretrieval-eval/questions.jsonl ;;     fr_ana) echo $BD/finretrieval-analysis/questions.jsonl ;;
  fb_eval) echo $BD/financebench/questions_eval.jsonl ;;     fb_ana) echo $BD/financebench/questions_analysis.jsonl ;;
  fdr_eval) echo $BD/findeepresearch/questions_eval.jsonl ;; fdr_ana) echo $BD/findeepresearch/questions_analysis.jsonl ;;
  fa2) echo $BD/fa2_27.txt ;;
  fsc_probe|fr_probe|fb_probe|fdr_probe) echo "${PROBE_DIR:?}/$(bench_name $1).jsonl" ;; esac; }
bench_name() { case $1 in fsc_*) echo finsearchcomp ;; fr_*) echo finretrieval ;; fb_*) echo financebench ;;
  fdr_*) echo findeepresearch ;; fa2) echo fa2 ;; esac; }
grade_chunk() {  # RUN_DIR BENCH WORKTREE: the benchmark's own grader
  local D=$1
  case $2 in
    fb_eval|fb_ana|fb_probe) "$BD/grade_bench_subset.sh" financebench "$D" 1 ;;
    fdr_eval|fdr_ana|fdr_probe) "$PY" -I "$BD/findeepresearch/grade.py" "$D" ;;
    fsc_eval|fsc_ana|fsc_probe) "$PY" -I "$BD/finsearchcomp/grade.py" "$D" ;;
    fr_probe) "$PY" -I "$BD/finretrieval/grade.py" "$D" --bench-dir "${PROBE_DIR:?}/finretrieval" ;;
    fr_eval) "$PY" -I "$BD/finretrieval/grade.py" "$D" --bench-dir "$BD/finretrieval-eval" ;;
    fr_ana) "$PY" -I "$BD/finretrieval/grade.py" "$D" --bench-dir "$BD/finretrieval-analysis" ;;
    fa2) ( cd "$3" && MODEL=qwen3.5-9b JUDGE=openai GRADE_PROFILE=$LOOP_PROFILE ./lab.sh grade "$D" 1 ) ;;
  esac > "$D/bench_grade.log" 2>&1
}
