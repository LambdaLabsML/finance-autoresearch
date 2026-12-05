"""Write the practice questions the agents may read, from Vals AI's Finance Agent v2 data/public.csv (run once by the
operator).

  python3 -I make_visible_questions.py PUBLIC_CSV OUT_CSV      OUT_CSV: $LOOP_ROOT/visible/questions.csv

Columns: question (q00-q26, the order of public.csv, which is how runs and scores number the questions),
question_type and text. public.csv's Rubric column (each question's grading checklist) and expert-time column are never
copied: the agents must not see the checklists.
"""
import csv
import sys


def main(src: str, out: str) -> None:
    with open(src, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "question_type", "text"])
        for i, r in enumerate(rows):
            w.writerow([f"q{i:02d}", r["Question Type"], r["Question"]])
    print(f"{len(rows)} questions -> {out} (question, question_type, text; no rubric)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
