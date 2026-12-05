"""Write the analysis-half and evaluation-half question files of the four development benchmarks (run once by the operator).

  python3 -I make_halves.py SPLIT_FILE BENCH_DIR

SPLIT_FILE: {benchmark: {"analysis": [ids], "evaluation": [ids]}}, fixed before any results (make_split.py writes one).
BENCH_DIR holds each benchmark's full question file, one JSON object per line with "id" (or "question_id") and
"question" (FinanceBench's rows may carry other fields too); writes the halves next to it, in the layout benches.sh reads:
  findeepresearch/questions.jsonl  -> findeepresearch/questions_{analysis,eval}.jsonl
  financebench/questions.jsonl     -> financebench/questions_{analysis,eval}.jsonl
  finsearchcomp/questions.jsonl    -> finsearchcomp/questions_{analysis,eval}.jsonl
  finretrieval/{questions,reference}.jsonl -> finretrieval-analysis/ and finretrieval-eval/ (its grader reads questions
                                              and references from one folder, --bench-dir)
The analysis halves are what the loop's agents read; the evaluation halves judge their changes.
"""
import json
import sys
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def qid(row):
    return row.get("id") or row.get("question_id")


def write(path, keep):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))


def main(split_file, bench_dir):
    split, bd = json.loads(Path(split_file).read_text()), Path(bench_dir)
    for bench in ("findeepresearch", "financebench", "finsearchcomp", "finretrieval"):
        assert not set(split[bench]["analysis"]) & set(split[bench]["evaluation"]), bench
        full = rows(bd / bench / "questions.jsonl")
        for half, name in (("analysis", "analysis"), ("evaluation", "eval")):
            want = set(split[bench][half])
            keep = [r for r in full if qid(r) in want]
            assert len(keep) == len(want), (bench, half, len(keep), len(want))
            if bench == "finretrieval":
                out = bd / f"finretrieval-{name}"
                write(out / "questions.jsonl", keep)
                ref = [r for r in rows(bd / bench / "reference.jsonl") if qid(r) in want]
                assert len(ref) == len(want), (bench, half, "references")
                write(out / "reference.jsonl", ref)
            else:
                out = bd / bench / f"questions_{name}.jsonl"
                write(out, keep)
            print(f"{bench}: {len(keep)} {half}-half questions -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
