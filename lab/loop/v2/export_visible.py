"""Copy the analysis-half tries of a graded run where the loop's agents can read them; never an evaluation-half try.

  python3 -I export_visible.py RUN_DIR BENCH OUT_DIR

LOOP_SPLIT_FILE (environment) is the split file, {benchmark: {"analysis": [ids], "evaluation": [ids]}}; benches.sh
sets it for the loop's scripts.

Copies, per try of an analysis-half question: generation.json (the answer), trajectory.json and fh.log (what the
harness did), into OUT_DIR/<question_id>-r<k>/, and writes OUT_DIR/scores.json {question_id: [score per try]} and,
for FinDeepResearch, the per-section scores (S1-S6) of each try. Never copied: reference answers, grading checklists
or rubric items, the judge's comments, gym input files. A try of a question outside the analysis half is skipped and
counted; the export refuses to write anything if a question id is in the evaluation half.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scores import graded_rows, run_scores, tries  # noqa: E402

COPY = ("generation.json", "trajectory.json", "fh.log")


def export(run_dir, bench, out):
    split = json.loads(Path(os.environ["LOOP_SPLIT_FILE"]).read_text())
    analysis, evaluation = set(split[bench]["analysis"]), set(split[bench]["evaluation"])
    run_dir, out = Path(run_dir), Path(out)
    picked, skipped = [], 0
    for folder, q in tries(run_dir).items():
        if q in analysis:
            picked.append((folder, q))
        else:
            skipped += 1
    assert not {q for _, q in picked} & evaluation
    out.mkdir(parents=True, exist_ok=True)
    seen = {}
    for folder, q in picked:
        k = seen[q] = seen.get(q, -1) + 1
        dest = out / f"{q}-r{k}"
        dest.mkdir(exist_ok=True)
        for name in COPY:
            if (run_dir / folder / name).exists():
                shutil.copy2(run_dir / folder / name, dest / name)
    s = {q: v for q, v in run_scores(run_dir, bench).items() if q in analysis}
    (out / "scores.json").write_text(json.dumps(s, indent=1, sort_keys=True))
    if bench == "findeepresearch":
        sections = {}
        for r in graded_rows(run_dir, bench):
            if r["question_id"] in analysis:
                sections.setdefault(r["question_id"], []).append((r.get("details") or {}).get("sections"))
        (out / "sections.json").write_text(json.dumps(sections, indent=1, sort_keys=True))
    return len(picked), skipped


if __name__ == "__main__":
    n, skipped = export(*sys.argv[1:4])
    print(f"exported {n} analysis tries ({skipped} other tries not exported) to {sys.argv[3]}")
