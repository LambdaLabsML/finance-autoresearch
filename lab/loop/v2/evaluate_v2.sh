#!/bin/bash
# Score one loop request under protocol v2 (2026-11-21; staged 2026-11-23): run by score_daemon.sh with
# LOOP_EVALUATE=v2/evaluate_v2.sh, from the worktree that holds the candidate's harness/ on the trusted checkout.
#
#   evaluate_v2.sh probe      a quick check: one try on up to 80 analysis-half questions the agent chose (listed in
#                             $LOOP_ROOT/requests/$LOOP_REQUEST_ID.questions); transcripts and per-question scores come
#                             back next to the bar's. Decides nothing, not counted, runs alongside anything else.
#   evaluate_v2.sh screen     the held-out decision, counted toward the cap of 12: step 1, one try on each evaluation
#                             half (FinSearchComp 101, FinRetrieval 247, FinanceBench 75, FinDeepResearch 24), dropped
#                             early if probably worse; step 2, two more tries, then the keep rule (judge.py). After a
#                             keep, the new bar is measured at once (3 tries per evaluation half, 1 per analysis half, 3
#                             of the practice set) before any other decision is judged.
# State shared by every agent: $V2STATE/best.json {"sha", "ready", "runs": {bench: [run dirs]}, "analysis_runs":
# {bench: run dir}}, candidates.txt, history.jsonl.
# Settings (environment): LOOP_ROOT, LOOP_V2_STATE (the shared state folder), LOOP_PROFILE (the cluster profile the
# runs use; see benches.sh for what it must hold), LOOP_V2_ROOTS (the loop folders whose visible/ the agents read;
# default LOOP_ROOT), LOOP_MAX_CANDIDATES (12), LOOP_PARALLEL (3), LOOP_RUNNER (queued, or slots for a held GPU pair).
set -uo pipefail
STAGE=${1:-screen}
V2=$(cd "$(dirname "$0")" && pwd); HERE=$(cd "$V2/../../.." && pwd); source "$V2/benches.sh"
SHA=${LOOP_CANDIDATE_SHA:?set by score_daemon.sh}
: "${LOOP_ROOT:?}" "${LOOP_V2_STATE:?set LOOP_V2_STATE, the protocol v2 state folder}"
V2STATE=$LOOP_V2_STATE; mkdir -p "$V2STATE"
MAX=${LOOP_MAX_CANDIDATES:-12}; TRIES=3; B=$RUNS   # RUNS: from benches.sh (the profile's RUNS_ROOT, or LOOP_RUNS)
ROOTS=${LOOP_V2_ROOTS:-$LOOP_ROOT}   # both agents' containers mount this one at /visible
# All runs are queued jobs, so the helper may take the next request (a quick check) at once.
[ -n "${LOOP_GPU_DONE:-}" ] && touch "$LOOP_GPU_DONE"
publish_bar() { for r in $ROOTS; do mkdir -p "$r/visible/v2" && echo "$1" > "$r/visible/v2/BAR"; done; }
REGISTERED=
refuse() {  # a refusal after the commit was counted gives its place back
  [ -n "$REGISTERED" ] && sed -i "/^$SHA\$/d" "$V2STATE/candidates.txt"
  echo "$1" >&2; echo '{"metrics": {"refused": 1}}'; exit 2; }
best() { python3 -I -c 'import json, sys; b = json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {"b": b}))' "$V2STATE/best.json" "$1"; }
wait_ready() { until [ "$(best 'b.get("ready", True)')" = True ]; do sleep 300; done; }
run_all() {  # LOG CHUNK...: queued jobs (LOOP_RUNNER=slots: a held pair)
  local log=$1; shift
  if [ "${LOOP_RUNNER:-queued}" = slots ]; then "$V2/run_chunks.sh" "${LOOP_SLOTS:?}" "${LOOP_LOCKP:-b200slot}" "$log" "$@" > /dev/null
  else "$V2/submit_chunks.sh" "$log" "$@" > /dev/null; fi
  grep "GRADING FAILED\|SUBMIT FAILED" "$log" | sed 's/^/  /'; }
assemble() {  # SHA -> a worktree with that commit's harness on this trusted checkout, with its environment
  local sha=$1 base d; base=$(git -C "$HERE" rev-parse HEAD^); d=$LOOP_ROOT/worktrees/${sha:0:12}-on-${base:0:12}
  exec 6> "$d.lock"; flock 6
  if [ ! -d "$d" ]; then
    git -C "$HERE" worktree add -q --detach "$d" "$base" && git -C "$d" rm -r -q harness && git -C "$d" checkout "$sha" -- harness &&
      git -C "$d" -c user.name="loop scorer" -c user.email=loop@localhost commit -q --allow-empty \
        -m "Candidate ${sha} harness on trusted ${base}" > /dev/null || { flock -u 6; return 1; }
  fi
  (cd "$d" && ./lab.sh env "$LOOP_PROFILE" > /dev/null) || { flock -u 6; return 1; }
  flock -u 6; echo "$d"; }
case $STAGE in probe|screen) ;; *) refuse "protocol v2 stages: 'probe FILE' (a quick check) or 'screen' (the decision)" ;; esac
# Refuse at once a commit that is not built on the current bar (it would otherwise wait hours to be refused).
on_bar() { git -C "$HERE" merge-base --is-ancestor "$(best 'b["sha"]')" "$SHA" 2>/dev/null; }
on_bar || refuse "commit ${SHA:0:12} is not built on the current bar $(best 'b["sha"]' | cut -c1-12) (/visible/v2/BAR): rebase or cherry-pick your change onto it"
(cd "$HERE" && ./lab.sh env "$LOOP_PROFILE" > /dev/null) || refuse "could not build your harness environment"

if [ "$STAGE" = probe ]; then
  # ---- Quick check ----
  # Quick checks wait while the bar is being measured: every decision waits for the bar, so it goes first
  # (2026-11-23).
  if [ "$(best 'b.get("ready", True)')" != True ]; then echo "the bar is being measured; quick checks wait until it is ready"; fi
  wait_ready
  BAR=$(best 'b["sha"]')
  git -C "$HERE" merge-base --is-ancestor "$BAR" "$SHA" 2>/dev/null ||
    refuse "commit ${SHA:0:12} is not built on the current bar ${BAR:0:12}: rebase or cherry-pick your change onto it"
  QF=$LOOP_ROOT/requests/${LOOP_REQUEST_ID:?}.questions
  [ -s "$QF" ] || refuse "no question list came with the request"
  TAG=probe-${SHA:0:10}-$(date -u +%m%dT%H%M%S); export PROBE_DIR=$V2STATE/probes/$TAG; mkdir -p "$PROBE_DIR"
  why=$(python3 -I - "$QF" "$PROBE_DIR" "$LOOP_SPLIT_FILE" "$(qfile fdr_ana)" "$(qfile fb_ana)" "$(qfile fsc_ana)" "$(qfile fr_ana)" <<'PY'
import json, sys
from pathlib import Path
qf, out = Path(sys.argv[1]), Path(sys.argv[2])
split = json.load(open(sys.argv[3]))
files = dict(zip(("findeepresearch", "financebench", "finsearchcomp", "finretrieval"), sys.argv[4:8]))
want = list(dict.fromkeys(l.strip() for l in qf.read_text().splitlines() if l.strip()))
analysis = {q: b for b, v in split.items() for q in v["analysis"]}
bad = [q for q in want if q not in analysis]
if bad:
    print(f"not analysis-half question ids (see /visible/v2/questions/): {' '.join(bad[:8])}"); sys.exit(1)
if not 1 <= len(want) <= 80:
    print(f"a quick check takes 1 to 80 questions, not {len(want)}"); sys.exit(1)
for b, f in files.items():
    rows = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
    keep = [r for r in rows if (r.get("id") or r.get("question_id")) in want]
    if not keep:
        continue
    (out / f"{b}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    if b == "finretrieval":  # its grader reads questions and references from one folder, in run order
        d = out / "finretrieval"; d.mkdir()
        (d / "questions.jsonl").write_text((out / f"{b}.jsonl").read_text())
        ids = [r["id"] for r in keep]
        refs = {json.loads(l)["id"]: l for l in Path(f).with_name("reference.jsonl").read_text().splitlines() if l.strip()}
        (d / "reference.jsonl").write_text("".join(refs[i] + "\n" for i in ids))
PY
  ) || refuse "$why"
  Q=(); for b in fsc fr fb fdr; do [ -f "$PROBE_DIR/$(bench_name ${b}_probe).jsonl" ] && Q+=("$TAG-$b:$HERE:${b}_probe"); done
  echo "=== quick check $TAG: $(cat "$PROBE_DIR"/*.jsonl | grep -c .) questions, ${#Q[@]} queued GPU job(s) from $(date -u +%FT%TZ)"
  run_all "$V2STATE/$TAG.chunks.log" "${Q[@]}"
  for c in "${Q[@]}"; do
    IFS=: read -r run _ bench <<< "$c"; name=$(bench_name "$bench")
    for r in $ROOTS; do python3 -I "$V2/export_visible.py" "$B/$run/qwen3.5-9b" "$name" "$r/visible/v2/probes/$TAG/$name" > /dev/null; done
  done
  python3 -I - "$V2" "$V2STATE/best.json" "$B" "$TAG" "$PROBE_DIR" "${Q[@]}" <<'PY' | tee "$V2STATE/$TAG.summary.txt"
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
best, B, tag, pdir, chunks = json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4], Path(sys.argv[5]), sys.argv[6:]
from scores import run_scores
names = {"fsc_probe": "finsearchcomp", "fr_probe": "finretrieval", "fb_probe": "financebench", "fdr_probe": "findeepresearch"}
for c in chunks:
    run, _, bench = c.split(":")
    name = names[bench]
    qs = [json.loads(l).get("id") or json.loads(l).get("question_id") for l in (pdir / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    mine = run_scores(f"{B}/{run}/qwen3.5-9b", name)
    bar_dir = (best.get("analysis_runs") or {}).get(name)
    bar = run_scores(bar_dir, name) if bar_dir else {}
    m = st.mean(st.mean(mine.get(q) or [0.0]) for q in qs)
    line = f"{name}: {len(qs)} questions, your version {m:.1f}"
    if bar:
        bq = [q for q in qs if q in bar]
        line += f"; the bar's earlier try on the same {len(bq)}: {st.mean(st.mean(bar[q]) for q in bq):.1f}" if bq else ""
        changed = sum(1 for q in bq if abs(st.mean(mine.get(q) or [0.0]) - st.mean(bar[q])) > 1e-9)
        line += f" ({changed} questions scored differently; one try each, so expect luck)"
    print(line)
print(f"transcripts and per-question scores: /visible/v2/probes/{tag}/; the bar's: /visible/v2/bar/")
PY
  echo "{\"metrics\": {\"probe\": 1}}"
  exit 0
fi

# ---- Held-out decision ----
# Up to LOOP_PARALLEL (3) decisions at once (2026-11-23); each is judged against the bar it started on (a
# snapshot of best.json), and only a keep is serialized: if the bar moved meanwhile, a winning change is not applied
# but sent back to be rebased and requested again (not counted).
PAR=${LOOP_PARALLEL:-3}; echo "waiting for one of $PAR decision places"
until for i in $(seq 0 $((PAR - 1))); do exec 7> "$V2STATE/decision.$i.lock"; flock -n 7 && break 2; done; false; do sleep 30; done
wait_ready
BAR=$(best 'b["sha"]')
git -C "$HERE" merge-base --is-ancestor "$BAR" "$SHA" 2>/dev/null ||
  refuse "commit ${SHA:0:12} is not built on the current bar ${BAR:0:12}: rebase or cherry-pick your change onto it"
[ "$SHA" != "$BAR" ] || refuse "this commit is the bar"
grep -qx "$SHA" "$V2STATE/candidates.txt" 2>/dev/null && refuse "commit ${SHA:0:12} was already tested"
MSG=$(git -C "$HERE" log -1 --format=%B "$SHA")
grep -qiE '^Kind: *(verification|mindset|convention|removal)\b' <<< "$MSG" ||
  refuse "add a line 'Kind: verification|mindset|convention|removal' to the commit message"
exec 5> "$V2STATE/candidates.lock"; flock 5   # count and register together (decisions run in parallel)
grep -qx "$SHA" "$V2STATE/candidates.txt" 2>/dev/null && refuse "commit ${SHA:0:12} was already tested"
used=$(grep -c . "$V2STATE/candidates.txt" 2>/dev/null); used=${used:-0}   # grep prints 0 itself for an empty file
[ "$used" -lt "$MAX" ] || refuse "the cap of $MAX tested candidates is reached; ask the operator"
echo "$SHA" >> "$V2STATE/candidates.txt"; REGISTERED=1; flock -u 5
BAR_HERE=$(assemble "$BAR") || refuse "could not assemble the bar's harness"
# Repairs (2026-11-21): "Repair-test: harness/tests/<file>.py" and "Acted-when: <regex>" in the commit message.
RT=$(sed -n 's/^Repair-test: *//p' <<< "$MSG" | head -1); AW=$(sed -n 's/^Acted-when: *//p' <<< "$MSG" | head -1)
REPAIR=
if [ -n "$RT" ]; then
  [[ $RT =~ ^harness/tests/[A-Za-z0-9_./-]+\.py$ ]] && [ -f "$HERE/$RT" ] || refuse "Repair-test must name a file under harness/tests/ in your commit"
  [ -n "$AW" ] && python3 -I -c 'import re, sys; re.compile(sys.argv[1])' "$AW" 2>/dev/null || refuse "a repair needs a valid 'Acted-when: <Python regex>' line"
  PRIVATE=${LAB_PRIVATE_ENV:-$HOME/.config/finance-autoresearch/private.env}
  UA=$( { [ -f "$PRIVATE" ] && sed -n 's/^FH_SEC_USER_AGENT=//p' "$PRIVATE"; } | head -1 | tr -d "\"'"); UA=${UA:-${FH_SEC_USER_AGENT:-}}
  # The test file is copied into each version's own harness/tests/ and run there, so whatever path it computes from its
  # own location points at that version's code (a test that put its own folder on sys.path ran the candidate's code
  # against the bar too: agent B's first repair, 2026-11-23).
  rtest() {
    local copy=$1/harness/tests/.loop_rtest_${SHA:0:10}.py rc
    mkdir -p "$1/harness/tests" && cp "$HERE/$RT" "$copy"
    (cd "$1/harness" && timeout 1800 env -i HOME="$HOME" PATH=/usr/bin:/bin FH_SEC_USER_AGENT="$UA" XDG_CACHE_HOME="$V2STATE/rtest-cache" \
      .venv/bin/python -B "$copy") > "$V2STATE/$2.log" 2>&1; rc=$?
    rm -f "$copy"; return $rc; }
  rtest "$HERE" "rtest-${SHA:0:10}-candidate" && C_OK=true || C_OK=false
  rtest "$BAR_HERE" "rtest-${SHA:0:10}-bar" && B_FAIL=false || B_FAIL=true
  echo "repair test $RT: passes on your commit: $C_OK; fails on the bar: $B_FAIL"
  REPAIR=$(python3 -I -c 'import json, sys; print(json.dumps({"acted_regex": sys.argv[1], "test_passes_on_candidate": sys.argv[2] == "true", "test_fails_on_bar": sys.argv[3] == "true"}))' "$AW" "$C_OK" "$B_FAIL")
fi
echo "decision $((used + 1)) of at most $MAX: ${SHA:0:12} against the bar ${BAR:0:12}"
TAG=v2-${SHA:0:10}-$(date -u +%m%dT%H%M)
cp "$V2STATE/best.json" "$V2STATE/$TAG.bar.json"   # the bar this decision is judged against
judge() {  # STAGE TRIES -> summary on stdout, metrics in $METRICS, decision in $DECISION
  local spec=$V2STATE/$TAG.$1.spec.json out
  python3 -I - "$V2STATE/$TAG.bar.json" "$B" "$TAG" "$2" "$REPAIR" "$1" "$LOOP_SPLIT_FILE" > "$spec" <<'PY'
import json, sys
best, b, tag, tries, stage = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[6]
repair = json.loads(sys.argv[5]) if sys.argv[5] else None
split = json.load(open(sys.argv[7]))
names = {"fsc_eval": "finsearchcomp", "fr_eval": "finretrieval", "fb_eval": "financebench", "fdr_eval": "findeepresearch"}
cand = lambda c: [f"{b}/{tag}-cand-{c}-t{t}/qwen3.5-9b" for t in range(1, tries + 1)]
print(json.dumps({"stage": stage,
    "benches": {n: {"questions": split[n]["evaluation"], "cand": cand(c), "bar": best["runs"].get(c, [])[:3]} for c, n in names.items()},
    **({"repair": repair} if repair else {})}))
PY
  out=$(python3 -I "$V2/judge.py" "$spec") || { echo "judging failed"; echo '{"metrics": {"failed": 1}}'; exit 3; }
  METRICS=$(grep '^{"metrics"' <<< "$out"); grep -v '^{"metrics"' <<< "$out"
  DECISION=$(python3 -I -c 'import json, sys; print(json.load(sys.stdin)["metrics"]["decision"])' <<< "$METRICS"); }
report() {
  for r in $ROOTS; do mkdir -p "$r/visible/v2/$TAG" && cp "$V2STATE/$TAG.summary.txt" "$r/visible/v2/$TAG/summary.txt"; done
  echo "{\"tag\": \"$TAG\", \"sha\": \"$SHA\", \"bar\": \"$BAR\", \"time\": \"$(date -u +%FT%TZ)\", \"result\": $METRICS}" >> "$V2STATE/history.jsonl"; }
# Step 1: one try on each evaluation half.
Q=(); for b in $EVAL_BENCHES; do Q+=("$TAG-cand-$b-t1:$HERE:$b"); done
echo "=== $TAG step 1: one try on each evaluation half, 4 queued GPU jobs from $(date -u +%FT%TZ) (about an hour)"
run_all "$V2STATE/$TAG.chunks.log" "${Q[@]}"
judge screen 1 > "$V2STATE/$TAG.summary.txt"; cat "$V2STATE/$TAG.summary.txt"   # not a pipe: judge sets DECISION
void() { report; sed -i "/^$SHA\$/d" "$V2STATE/candidates.txt"; echo "void (sec.gov throttling): not counted; request it again"; echo "$METRICS"; exit 0; }
[ "$DECISION" = void ] && void
if [ "$DECISION" = drop ]; then report; echo "dropped at step 1"; echo "$METRICS"; exit 0; fi
# Step 2: two more tries.
Q=(); for t in 2 3; do for b in $EVAL_BENCHES; do Q+=("$TAG-cand-$b-t$t:$HERE:$b"); done; done
echo "=== $TAG step 2: two more tries, 8 queued GPU jobs from $(date -u +%FT%TZ) (about an hour)"
run_all "$V2STATE/$TAG.chunks.log" "${Q[@]}"
judge final 3 > "$V2STATE/$TAG.final.txt"; cat "$V2STATE/$TAG.final.txt" | tee -a "$V2STATE/$TAG.summary.txt"
[ "$DECISION" = void ] && void
report
if [ "$DECISION" = keep ]; then
  exec 4> "$V2STATE/keep.lock"; flock 4   # one keep at a time
  if [ "$(best 'b["sha"]')" != "$BAR" ]; then
    sed -i "/^$SHA\$/d" "$V2STATE/candidates.txt"
    echo "won against the bar it started on (${BAR:0:12}), but another change was kept meanwhile: the bar is now"
    echo "$(best 'b["sha"]' | cut -c1-12). Rebase or cherry-pick your change onto it and request the decision again (not counted)."
    echo "$METRICS" | sed 's/"decision": "keep"/"decision": "won-on-old-bar"/'; exit 0
  fi
  # Measure the new bar now, before any other decision is judged: fresh tries, not the ones that got it kept.
  # Quick checks keep comparing with the previous bar's analysis tries until the new bar's own are run (last, below).
  python3 -I -c 'import json, sys; o = json.load(open(sys.argv[1])); json.dump({"sha": sys.argv[2], "ready": False, "runs": {}, "previous": sys.argv[3], "analysis_ready": True, "analysis_runs": o.get("analysis_runs", {})}, open(sys.argv[1], "w"), indent=1)' \
    "$V2STATE/best.json" "$SHA" "$BAR"
  publish_bar "$SHA"
  echo "kept: ${SHA:0:12} is the new bar (/visible/v2/BAR); build later changes on it. Measuring it now (1-2 hours);"
  echo "decisions wait for that."
  BT=bar-${SHA:0:10}-$(date -u +%m%dT%H%M)
  # First the 12 runs decisions are judged against: the bar is ready as soon as they are graded.
  Q=(); for t in 1 2 3; do for b in $EVAL_BENCHES; do Q+=("$BT-$b-t$t:$HERE:$b"); done; done
  LOOP_PRIORITY=1 run_all "$V2STATE/$BT.chunks.log" "${Q[@]}"   # every decision waits for these: first in the queue
  python3 -I - "$V2STATE/best.json" "$B" "$BT" <<'PY'
import json, os, sys
p, B, bt = sys.argv[1], sys.argv[2], sys.argv[3]
best = json.load(open(p))
best["runs"] = {c: [f"{B}/{bt}-{c}-t{t}/qwen3.5-9b" for t in (1, 2, 3)] for c in ("fsc_eval", "fr_eval", "fb_eval", "fdr_eval")}
best["ready"] = True
json.dump(best, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
PY
  echo "the new bar's evaluation tries are graded: decisions are judged again"
  # Then the practice set (shown only) and one analysis-half try per benchmark (what quick checks are compared with).
  Q=(); for t in 1 2 3; do Q+=("$BT-fa2-t$t:$HERE:fa2"); done
  for b in fsc_ana fr_ana fb_ana fdr_ana; do Q+=("$BT-$b:$HERE:$b"); done
  run_all "$V2STATE/$BT.chunks.log" "${Q[@]}"
  python3 -I - "$V2STATE/best.json" "$B" "$BT" "$SHA" <<'PY'
import json, os, sys
p, B, bt, sha = sys.argv[1:5]
best = json.load(open(p))
if best["sha"] == sha:  # unless the bar moved again meanwhile
    best["runs"]["fa2"] = [f"{B}/{bt}-fa2-t{t}/qwen3.5-9b" for t in (1, 2, 3)]
    best["analysis_runs"] = {n: f"{B}/{bt}-{c}/qwen3.5-9b" for c, n in (("fsc_ana", "finsearchcomp"), ("fr_ana", "finretrieval"), ("fb_ana", "financebench"), ("fdr_ana", "findeepresearch"))}
    json.dump(best, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
PY
  for b in fsc_ana fr_ana fb_ana fdr_ana; do
    for r in $ROOTS; do rm -rf "$r/visible/v2/bar/$(bench_name $b)"; python3 -I "$V2/export_visible.py" "$B/$BT-$b/qwen3.5-9b" "$(bench_name $b)" "$r/visible/v2/bar/$(bench_name $b)" > /dev/null; done
  done
  echo "the new bar is measured; its analysis-half tries are in /visible/v2/bar/"
fi
echo "$METRICS"
[ "$DECISION" != incomplete ]
