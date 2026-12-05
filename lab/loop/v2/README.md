# Loop protocol v2 (2026-11-21): four development benchmarks, analysis and evaluation halves

Agents read the analysis halves; candidates are judged only on the evaluation halves; the study's sealed final test is
never run in the loop, and its questions never appear (`../PROMPT.v2.md` quotes two aggregate results of earlier harness
versions on it). Agent instructions: `../PROMPT.v2.md`. Keep rule and its statistics: `judge.py` docstring. Settings:
`../settings.example.env` (loop) and `../../clusters/example.env` (cluster: `BENCH_DIR`, `BENCH_PY`, `RUNS_ROOT`).

| File | Does |
|---|---|
| `evaluate_v2.sh` | one test of one candidate (run by `../score_daemon.sh` with `LOOP_EVALUATE=v2/evaluate_v2.sh`) |
| `submit_chunks.sh`, `queued_job.sh`, `job.sbatch`, `benches.sh` | one-try runs as ordinary queued GPU jobs (default since 2026-11-22), graded by each benchmark's grader |
| `run_chunks.sh`, `slot.sh` | the same on a held GPU pair (`LOOP_RUNNER=slots`, `../../jobs/b200_holder.sbatch`) |
| `scores.py` | per-question scores (0-100) of a graded run |
| `judge.py` | keep or drop: pooled gain > 0 at 0.95, no benchmark > 2 points worse at 0.90; or the repair rule (ground-truth test, not worse where it acted, not probably > 2 worse); leak questions excluded |
| `export_visible.py` | copies analysis-half tries (never evaluation-half) where agents can read them |
| `seed_visible.sh` | one-time: analysis-half question texts, optional baseline transcripts and notes, `BAR` |
| `make_split.py`, `make_halves.py` | one-time: the fixed random split into halves, and each half's question file |
| `build_names.py` | one-time: the company and ticker names the candidate check refuses |
| `build_order.py` | optional: start each run's slowest questions first |
| `wake_agents.sh` | restarts an agent whose session has gone quiet |

Shared state: `$LOOP_V2_STATE/` (`best.json`, `candidates.txt`, `history.jsonl`, per-test logs, specs and summaries).

## Starting it

The study started protocol v2 on 2026-11-22 with the frozen harness of protocol v1 plus one repair as the bar. These
steps start it from a bar of your choice: the commit at the HEAD of the trusted checkout (`$LOOP_TRUSTED`), whose
`harness/` is the bar's and whose cluster profile is committed (candidates are scored on that HEAD). The agents' clone
must have that commit too.

1. Measure the bar, from the trusted checkout, with the loop settings and the cluster profile loaded: 3 tries on each
   evaluation half (what decisions are judged against) and 1 try on each analysis half (what quick checks are
   compared with, and what the agents read). `submit_chunks.sh` returns when every run is graded, after a few hours;
   check its log for `GRADING FAILED`.

   ```bash
   set -a; source /path/to/loop.env; source "lab/clusters/$LOOP_PROFILE.env"; set +a
   export LOOP_SPLIT_FILE=${LOOP_SPLIT_FILE:-$BENCH_DIR/splits.json} RUNS=${LOOP_RUNS:-$RUNS_ROOT}
   BAR=$(git rev-parse HEAD)
   ./lab.sh env "$LOOP_PROFILE" && mkdir -p "$LOOP_V2_STATE"
   chunks=()
   for t in 1 2 3; do for c in fsc_eval fr_eval fb_eval fdr_eval; do chunks+=("bar0-$c-t$t:$PWD:$c"); done; done
   for c in fsc_ana fr_ana fb_ana fdr_ana; do chunks+=("bar0-$c:$PWD:$c"); done
   lab/loop/v2/submit_chunks.sh "$LOOP_V2_STATE/bar0.chunks.log" "${chunks[@]}"
   ```

2. In the same shell, write `$LOOP_V2_STATE/best.json` from those runs (`ready: true` lets decisions be judged), and
   give the agents the bar's analysis-half tries (`/visible/v2/bar/`). After each keep, `evaluate_v2.sh` measures the
   new bar the same way by itself.

   ```bash
   python3 -I - "$LOOP_V2_STATE/best.json" "$BAR" "$RUNS" <<'PY'
   import json, sys
   path, sha, runs = sys.argv[1:4]
   names = {"fsc": "finsearchcomp", "fr": "finretrieval", "fb": "financebench", "fdr": "findeepresearch"}
   best = {"sha": sha, "ready": True,
           "runs": {f"{b}_eval": [f"{runs}/bar0-{b}_eval-t{t}/qwen3.5-9b" for t in (1, 2, 3)] for b in names},
           "analysis_runs": {n: f"{runs}/bar0-{b}_ana/qwen3.5-9b" for b, n in names.items()}}
   json.dump(best, open(path, "w"), indent=1)
   PY
   for b in fsc:finsearchcomp fr:finretrieval fb:financebench fdr:findeepresearch; do
     python3 -I lab/loop/v2/export_visible.py "$RUNS/bar0-${b%%:*}_ana/qwen3.5-9b" "${b#*:}" "$LOOP_ROOT/visible/v2/bar/${b#*:}"
   done
   ```

3. `lab/loop/v2/seed_visible.sh "$BAR" "$LOOP_ROOT"` (both agents mount that folder's `visible/`), and the practice
   questions the instructions point to: `python3 -I lab/loop/make_visible_questions.py
   /path/to/finance-agent-v2/data/public.csv "$LOOP_ROOT/visible/questions.csv"` (never `public.csv` itself, which
   holds the grading checklists).
4. `.the_lab/PROMPT.md` and `.the_lab/PROMPT.b.md` in the agents' clone: each agent's role from
   `../PROMPT.v2.roles.md`, followed by `../PROMPT.v2.md`.
5. One helper, from the trusted checkout, with the loop settings loaded:
   `lab/loop/score_daemon.sh "$LOOP_AGENT_CLONE"`; then the spend watchdogs and the agents' containers
   (`agent.sbatch`, then `agent-b.sbatch`), and `wake_agents.sh`. The main README's protocol v1 example shows the
   folders, watchdog and submit commands.
