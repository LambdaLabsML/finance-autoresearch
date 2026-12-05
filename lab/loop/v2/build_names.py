"""List the companies and tickers named in the questions the agents can read, for check_candidate.py (run once by the
operator, for each list the loop needs).

  python3 -I build_names.py OUT.txt QUESTION_FILE...   asks gpt-5-mini (OpenAI) to pull company names and tickers out of
                                                       each question; needs OPENAI_API_KEY in the environment

QUESTION_FILE: JSON lines with a "question" field (protocol v2: the four analysis-half files, as qfile in benches.sh
prints them for fdr_ana, fb_ana, fsc_ana and fr_ana), or a CSV file with a "Question" column (protocol v1: Vals AI's
data/public.csv, the 27 practice questions). Output lines `company: <name>` and `ticker: <symbol>`, the format
check_candidate.py reads (LOOP_NAMES_FILE). For each company both the name as written and its short distinctive form
(e.g. "Acme" for "Acme Holdings Inc.") are listed. Countries, central banks, statistics agencies and indexes are not
companies and are left out. Read the list before using it: an extraction can miss a name or add a common word.
"""
import csv
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

PROMPT = ("For each numbered finance question below, list every company (business firm, fund or listed entity) it "
          "names and every stock ticker it names. Do not list countries, governments, central banks, statistics "
          "agencies, international organisations, stock exchanges or market indexes. For each company give the "
          "name as written and its short distinctive name (the part a person would use, e.g. 'Acme' for "
          "'Acme Holdings Inc.'). Answer only with JSON: {\"items\": [{\"n\": <number>, \"companies\": [{\"written\": "
          "str, \"short\": str}], \"tickers\": [str]}]}.\n\n")
STOP = {"ON", "IT", "ALL", "ARE", "CAN", "FOR", "NOW", "KEY", "ONE", "SO", "BE", "AN", "OR", "US", "UK", "EU", "GDP",
        "CPI", "IMF", "EPS", "FY", "CEO", "CFO", "SEC", "USD", "EUR", "GBP", "JPY", "TRY", "INR", "HK", "AI"}


def key():
    k = os.environ.get("OPENAI_API_KEY")
    if not k:
        sys.exit("no OPENAI_API_KEY in the environment")
    return k


def questions(path):
    if path.endswith(".csv"):
        with open(path, newline="") as f:
            return [r["Question"] for r in csv.DictReader(f)]
    return [json.loads(line)["question"] for line in Path(path).read_text().splitlines() if line.strip()]


def ask(questions, k):
    body = PROMPT + "\n".join(f"{i}. {q}" for i, q in enumerate(questions))
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", method="POST",
                                 headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"},
                                 data=json.dumps({"model": "gpt-5-mini", "response_format": {"type": "json_object"},
                                                  "messages": [{"role": "user", "content": body}]}).encode())
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])["items"]


def main(out, files):
    qs = []
    for f in files:
        for q in questions(f):
            qs.append(q[:600])  # FinDeepResearch's long template: the company is named at the start
    k, companies, tickers = key(), set(), set()
    for i in range(0, len(qs), 25):
        for item in ask(qs[i:i + 25], k):
            for c in item.get("companies") or []:
                for name in (c.get("written"), c.get("short")):
                    if name and len(name.strip()) >= 3:
                        companies.add(name.strip())
            for t in item.get("tickers") or []:
                t = t.strip().upper().split(":")[-1]
                if t and t not in STOP and re.fullmatch(r"[A-Z0-9.^-]{2,10}", t):
                    tickers.add(t)
        print(f"{min(i + 25, len(qs))}/{len(qs)} questions", file=sys.stderr)
    lines = ["# Companies and tickers in: " + " ".join(Path(f).name for f in files),
             f"# (lab/loop/v2/build_names.py; gpt-5-mini extraction, {time.strftime('%Y-%m-%d')})."]
    lines += [f"ticker: {t}" for t in sorted(tickers)] + [f"company: {c}" for c in sorted(companies)]
    Path(out).write_text("\n".join(lines) + "\n")
    print(f"{len(companies)} company names, {len(tickers)} tickers -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
