"""Per-question scores (0-100) of one graded run folder, for the loop's four development benchmarks.

  from scores import run_scores
  run_scores(run_dir, bench) -> {question_id: [score of each try]}

Benchmarks (each scored by its own grader, which writes the file read here):
  financebench   graded.jsonl (NeMo Gym), reward 0/1 per try, keyed by financebench_id
  finsearchcomp  finsearchcomp_graded.jsonl, 0/1
  finretrieval   finretrieval_graded.jsonl, 0/1
  findeepresearch findeepresearch_graded.jsonl: information precision over the items of report sections 1-5
                 (marks-weighted; section 6 needs paid data), which reproduces the Nov 20 baseline (27.9 vs 23.4)
  fa2            graded.jsonl (NeMo Gym, Finance Agent v2 practice set): rubric partial credit, keyed by question number;
                 tracked only, never part of a decision (the first loop tuned on it)
A try the runner made but the grader has no row for scores 0 and is counted as missing (see missing()).
"""
import json
from collections import defaultdict
from pathlib import Path

FILES = {"fa2": "graded.jsonl", "financebench": "graded.jsonl", "finsearchcomp": "finsearchcomp_graded.jsonl",
         "finretrieval": "finretrieval_graded.jsonl", "findeepresearch": "findeepresearch_graded.jsonl"}
SECTIONS = ("S1", "S2", "S3", "S4", "S5")


def _fdr(details):
    items = [i for i in details.get("items") or [] if i["no"].split(".")[0] in SECTIONS]
    weight = sum(i["weight"] for i in items)
    return 100 * sum(i["weighted_mark"] for i in items) / weight if weight else 0.0


def graded_rows(run_dir, bench):
    path = Path(run_dir) / FILES[bench]
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def tries(run_dir):
    """{try folder name: question_id} for every try the runner made."""
    out = {}
    for g in sorted(Path(run_dir).glob("q*-r*/generation.json")):
        try:
            out[g.parent.name] = json.loads(g.read_text()).get("question_id")
        except ValueError:
            out[g.parent.name] = None
    return out


def run_scores(run_dir, bench):
    got = defaultdict(list)
    for r in graded_rows(run_dir, bench):
        if bench == "fa2":
            got[str(int(r["_ng_task_index"]))].append(100 * float(r.get("rubric_partial_credit") or 0))
        elif bench == "financebench":
            got[r["financebench_id"]].append(100 * float(r["reward"]))
        elif bench == "findeepresearch":
            got[r["question_id"]].append(_fdr(r.get("details") or {}))
        else:
            got[r["question_id"]].append(100 * float(r["score"] or 0))
    made = defaultdict(int)
    for folder, q in tries(run_dir).items():
        if bench == "fa2":
            q = str(int(folder[1:].split("-")[0]))
        if q:
            made[q] += 1
    for q, n in made.items():  # tries with an answer the grader never scored count as 0
        got[q].extend([0.0] * max(0, n - len(got[q])))
    return dict(got)


def missing(run_dir, bench, questions):
    """Questions of the half with fewer scored tries than the run made, or none at all."""
    s = run_scores(run_dir, bench)
    return sorted(q for q in questions if q not in s)
