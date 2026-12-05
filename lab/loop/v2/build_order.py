"""Longest-first question order for each benchmark half, from earlier runs' try durations (operator; rerun any time).

  python3 -I build_order.py RUNS_ROOT OUT_DIR QUESTION_FILE=RUN_GLOB[,RUN_GLOB...] ...

For each QUESTION_FILE (a half's question file, as qfile in benches.sh prints it), reads the try durations of earlier
runs whose folder under RUNS_ROOT matches one of the RUN_GLOBs (any harness version: only durations are used), and
writes OUT_DIR/<key>.txt: a comma list of question numbers, slowest first. queued_job.sh passes the list to the runner
when one exists for the run's question file (OUT_DIR is LOOP_ORDER_DIR, default $LOOP_V2_STATE/order); key = first 16
hex of sha1(realpath of the file). A question file that is not JSON lines (the practice set's fa2_27.txt) is keyed by
question number instead of question id. Example, from a shell that sourced benches.sh:

  python3 -I lab/loop/v2/build_order.py "$RUNS" "$LOOP_V2_STATE/order" "$(qfile fsc_eval)=bar1-fsc_eval-t*,bar2-fsc_eval-t*"

A run can't finish before its slowest try, so starting the slowest questions first shortens runs (FinSearchComp 43 -> 34
min in a replay, 2026-11-23). Only the start order changes: the same tries run, folder names (qNN = line NN of the
question file) and grading are unchanged. Reads only generation.json's elapsed_s and question_id.
"""
import glob
import hashlib
import json
import os
import statistics as st
import sys
from pathlib import Path


def key(path):
    return hashlib.sha1(os.path.realpath(path).encode()).hexdigest()[:16]


def main(runs_root, out_dir, specs):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        qfile, _, globs = spec.partition("=")
        by_number = not qfile.endswith(".jsonl")
        lines = [line for line in open(qfile) if line.strip()]
        ids = [str(i) for i in range(len(lines))] if by_number else \
            [json.loads(line).get("id") or json.loads(line).get("question_id") for line in lines]
        secs = {q: [] for q in ids}
        for pat in filter(None, globs.split(",")):
            for d in glob.glob(f"{runs_root}/{pat}/qwen3.5-9b"):
                for g in glob.glob(f"{d}/q*-r0/generation.json"):
                    try:
                        x = json.load(open(g))
                    except (OSError, ValueError):
                        continue
                    q = str(int(Path(g).parent.name[1:].split("-")[0])) if by_number else x.get("question_id")
                    if q in secs and x.get("elapsed_s"):
                        secs[q].append(float(x["elapsed_s"]))
        known = [st.median(v) for v in secs.values() if v]
        fill = st.median(known) if known else 0.0
        order = sorted(range(len(ids)), key=lambda i: -(st.median(secs[ids[i]]) if secs[ids[i]] else fill))
        (out / f"{key(qfile)}.txt").write_text(",".join(map(str, order)) + "\n")
        print(f"{qfile}: {len(ids)} questions, {sum(1 for v in secs.values() if v)} with timings -> {key(qfile)}.txt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
