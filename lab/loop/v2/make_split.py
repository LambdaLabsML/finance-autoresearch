"""Split each development benchmark's questions at random into an analysis half and an evaluation half.

  python3 -I make_split.py BENCH_DIR SEED > splits.json

Reads BENCH_DIR/<benchmark>/questions.jsonl ("id" or "question_id" per line) for the four benchmarks of protocol v2 and
prints {benchmark: {"analysis": [ids], "evaluation": [ids]}}, the format make_halves.py, export_visible.py and
evaluate_v2.sh read. Make the split once, before any results, and keep it fixed. (The study's own split file is not
published; its halves had FinDeepResearch 24/24, FinanceBench 75/75, FinRetrieval 246/247 and FinSearchComp 100/101
questions, analysis/evaluation.)
"""
import json
import random
import sys
from pathlib import Path

BENCHES = ("findeepresearch", "financebench", "finsearchcomp", "finretrieval")


def main(bench_dir, seed):
    rng, out = random.Random(int(seed)), {}
    for bench in BENCHES:
        ids = [json.loads(line) for line in (Path(bench_dir) / bench / "questions.jsonl").read_text().splitlines() if line.strip()]
        ids = sorted(r.get("id") or r.get("question_id") for r in ids)
        rng.shuffle(ids)
        half = len(ids) // 2
        out[bench] = {"analysis": sorted(ids[:half]), "evaluation": sorted(ids[half:])}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
