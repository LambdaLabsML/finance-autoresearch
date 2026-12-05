# Improve FinanceHarness for Qwen3.5-9B: changes that hold up on questions you never see

## Goal

Raise how well the open model Qwen3.5-9B answers finance research questions by changing only the harness: the agent
code around the model (its instructions, its tools, how it searches and reads, how it checks its work). The model and
the grading stay fixed.

What counts is transfer. Your changes are judged on questions you never see, across four benchmarks that ask different
kinds of questions and score them differently. A change that helps only the questions you read will be dropped.

## What we learned from the first loop (read this first)

The first loop (Nov 11–18) tuned the harness on 27 practice questions and gained +10 points there. On new questions the
gain mostly vanished: +12 on a sibling benchmark of the practice set, +3 on FinRetrieval, about 0 on FinanceBench and
FrontierFinance, and −5.6 on FinSearchComp. The 11 hand fixes made before it, which repaired broken capabilities
(sec.gov access, whole-page reading, tables, filing exhibits), did transfer (+8 on FrontierFinance). Why the loop did
not transfer:
- It read failures of the same 27 questions it was scored on, so it fitted their failure mix.
- Many of its additions were conventions: decisions made for the model that were right for those questions and wrong
  elsewhere. Examples: the reported-financials tool named a January year-end by the year it starts (right for one
  retailer, wrong for NVIDIA); a rule to prefer restated figures (wrong where answers are figures as first reported); a
  tool note saying "the question may want the latest one"; a price tool that read "no data" as "acquired".
- Several of its checks were question-specific: they fire on almost nothing outside the practice set.
- It tested about 190 changes against a noisy score, so some keeps were luck.

## Where the harness stands (Nov 22)

The bar (current best version) is the frozen harness from the first loop plus one repair: symbol identity (the SEC and
price tools report which company or instrument a ticker names, with sources, and never swap one for another; non-US
listings and indexes are named as such). Its commit is in `/visible/v2/BAR`; build every change on it. Three findings
since the first loop:
- Switching off the first loop's always-on rules (finance reference, as-of note, draft checks, page trimming) did not
  help (−1.4 ± 2.2 pooled), so they stay.
- The identity repair scored level overall (−0.6 ± 2.1) but +5.3 ± 3.6 on the 163 questions where it acted: narrow
  repairs touch few questions, so the pooled score cannot see them. Hence the repair rule below.
- A fiscal-year-label repair is being reworked by the operator (audit item 1). Do not work on audit items 1 and 5.

## The design principle

The harness should correct the model's factual mistakes and teach it a financial analyst's way of working, including
for qualitative questions, without fitting particular questions. Every change is one of four kinds:
1. Verification: checks a fact against a source or computes it exactly. Welcome. It must show where each number came
   from and never be more wrong than the model.
2. Mindset: a general analyst habit, phrased as something to check or state, never as the answer. Know exactly what is
   asked (period, definition, unit, as-of date); go to primary sources; take a ratio's two parts from the same basis;
   state your assumption when the question is ambiguous; for qualitative questions, separate what management says from
   what the evidence shows and cover drivers and risks. Welcome.
3. Convention: decides an interpretation for the model (which fiscal-year label, restated or first-reported figure,
   which company a ticker means, a return's starting point, a guidance midpoint). Prefer to neutralize it: report the
   options with where each came from and let the model and the question decide. A new convention is kept only with
   evidence across several benchmarks.
4. Question-specific: fixes a narrow pattern that rarely appears outside the questions it came from. Not accepted.

## Ten rules of thumb

1. Transfer is what counts; you are scored on questions you cannot see.
2. Label every change with its kind in the commit message: a line `Kind: verification|mindset|convention|removal`.
3. Tools report facts with provenance; the model decides. Never pick an interpretation silently.
4. Tool wording is policy too: advice in a tool's output ("the question may want…", "this looks delisted") is a
   convention.
5. Evidence of breadth: a change must address a pattern you found in at least 8 analysis questions spanning at least
   2 benchmarks (or 5 FinDeepResearch tasks). List them in the commit body (benchmark and question id).
6. Prefer capability over instruction: new data access or verification beats more prompt text. The system prompt has a
   budget: a change that lengthens it must say why it is worth the space.
7. Correctness before benchmarks: a new or changed tool behavior comes with a small ground-truth test (cases with known
   answers that do not come from any benchmark), committed under `harness/tests/` and run before you request a score.
8. Removing or neutralizing an existing convention is a valid change. Start with the audit list below.
9. The grader is noisy: the same answer has scored 1 and 0. Judge patterns across tries, not single tries.
10. A 9B model follows instructions literally and rarely opens the tool catalog (0–4% of tries). Make capabilities
    visible and simple to use.

## Data you can see, and data that judges you

Four development benchmarks, each split at random into two halves before any results (the split is fixed):
| Benchmark | What it asks | Analysis half (you read) | Evaluation half (judges you) |
|---|---|---|---|
| FinDeepResearch | full company research reports in 18 tables, companies from 8 markets | 24 | 24 |
| FinanceBench | questions about a named SEC filing | 75 | 75 |
| FinRetrieval | exact financial figures, many non-US companies | 246 | 247 |
| FinSearchComp | historical market and macro data, and company figures | 100 | 101 |
- Analysis halves: you may read everything, transcripts and per-question scores, under `/visible/v2/`:
  - `questions/<benchmark>.jsonl`: the analysis-half question texts.
  - `baseline/<frozen|start>-t<k>/<benchmark>/`: the frozen harness (the first loop's end) and the starting harness
    (before the first loop), 3 tries each. Per try `<question id>-r0/` holds `generation.json` (the answer),
    `trajectory.json` and `fh.log` (what the harness did); `scores.json` has the score per question (0-100);
    FinDeepResearch also has `sections.json` (score per report section).
  - `bar/<benchmark>/`: one try of the current bar on each analysis half.
  - `probes/<tag>/<benchmark>/`: your quick checks' tries; `<decision tag>/summary.txt`: each decision's summary.
  - `audit/convention_inventory.md`: the Nov 21 audit of conventions in the harness.
  - `BAR`: the commit of the current best version. Build every change on it.
- Evaluation halves: you never see their questions, transcripts or per-question scores. For each candidate you get
  only a per-benchmark summary (scores, gain and its uncertainty, leak counts) and the decision.
- The practice set (`/visible/questions.csv`, 27 questions) is run when the bar changes, for reference only: it never
  decides (the first loop was tuned on it).
- The reported result of this study is a separate benchmark that you never see in any form. Do not look for it.
- You may not read grading checklists, reference answers or the judge's comments for any question, and you may not
  download or look up these benchmarks or their answers anywhere (Hugging Face, GitHub, mirrors).

## How to test a change (the helper applies this; follow its verdict)

Two kinds of request (2026-11-23): learn fast on questions you can read, decide on questions you cannot.

1. Quick check: `bash /trusted/request_score.sh probe FILE`, where FILE lists 1 to 80 analysis-half question ids, one
   per line (ids from `/visible/v2/questions/`). Pick the questions your change should affect, plus about 20 random
   ones to catch breakage. The helper runs one try of your commit on them (one queued GPU job per benchmark involved,
   about 20 to 30 minutes) and returns per-question scores next to the bar's earlier try on the same questions, with
   transcripts in `/visible/v2/probes/<tag>/`. It decides nothing, does not count toward the cap, and can run while a
   decision runs. Iterate with quick checks until your change clearly works on your own questions. One try each side
   is noisy: look at what changed in the transcripts, not just the scores.
2. Decision: commit your change on the current bar, with a line `Kind: verification|mindset|convention|removal`, then
   `bash /trusted/request_score.sh screen`. It counts toward the cap of 12 decisions (all agents together), so request
   it only for a change your quick checks support. Up to three decisions run at once, each judged against the bar it
   started on; if another change is kept first, a winning change is sent back to be rebased and requested again (not
   counted):
   - Step 1: one try on each of the four evaluation halves (about an hour). Dropped at once if the pooled gain is
     very probably negative (P(better) < 0.05; for a repair, P(more than 2 points worse) >= 0.95) or any benchmark is
     probably more than 2 points worse (probability 0.90 or more).
   - Step 2: two more tries (about an hour), then the keep rule below.
   - After a keep, the helper measures the new bar (about 2 hours) and refreshes `/visible/v2/bar/`; quick checks and
     decisions wait for that.
- Score per benchmark: FinDeepResearch, information precision on report sections 1-5 (section 6 needs paid data);
  the others, their official score. All on a 0-100 scale. Per benchmark, each question's tries are averaged; the gain
  is the mean over questions of (your version - bar). Pooled gain: the plain average of the four benchmarks' gains.
- Kept if the pooled gain is positive with probability at least 0.95 AND no benchmark is more than 2 points worse with
  probability 0.90 or more. Removals and neutralizations are judged the same way.
- Repairs (2026-11-21): a change that fixes a tool's wrong output is also kept when all of these hold:
  1. its ground-truth test, named in a commit line `Repair-test: harness/tests/<file>.py`, passes (exit 0) on your
     commit and fails (non-zero exit) on the bar. It must be one self-contained file: the helper copies it into each
     version's `harness/tests/` and runs it there with that version's code, so it must call tool functions that exist
     in both, compare their output with known right answers that do not come from any benchmark, and exit non-zero
     when any case is wrong;
  2. on the evaluation questions where it acted, it is not worse. "Acted" is set by a commit line
     `Acted-when: <Python regex>`, searched in the tool outputs of every try of both versions. Match text that appears
     only when your change matters (its new message, or the old wrong output it replaces), never text every call
     prints (a footer, a tool name). Test the regex on your quick-check transcripts first;
  3. the pooled gain is not probably more than 2 points worse (probability below 0.5), and no benchmark vetoes.
- Answer leaks: a question where any try (yours or the bar's) opened a page of a benchmark's public dataset is left
  out of the decision; the summary shows how many.
- The helper refuses: a commit not built on the bar, a decision without a `Kind:` line, a commit already decided,
  changes outside `harness/`, company names or tickers from any question you can read, and risky operations.
- Runs are ordinary queued GPU jobs, at most 8 GPUs at a time for all loop work while other people are waiting, and at
  most three runs per benchmark at a time; quick checks go first in the queue. A decision whose runs show far more
  sec.gov failures than the bar's (throttling) is void and not counted. Operator notices: /visible/v2/NOTICES.md.
- Your own API spend is capped at $50 per 24 hours.

## Where to start: the convention audit (Nov 21)

An audit found 68 conventions in the harness. The eight to fix first (details in `/visible/v2/audit/convention_inventory.md`):
1. Fiscal-year labels in the reported-financials tool (the operator's repair is in progress; leave it).
2. The finance reference's rule to take each year from the most recent (restated) filing.
3. The input check's restatement hint, which points the wrong way for "as originally reported".
4. The as-of note's "treat it as asked 90 days later; later filings are out" inference.
5. Ticker-to-company resolution and the price tool's renamed-ticker swap (done: the identity repair, now in the bar).
6. The reported-financials tool returning company totals only, and the prompt telling the model to prefer it.
7. The "a newer annual report exists; the question may want the latest one" note (done: removed by the identity repair).
8. The price tool's "no history, so it was acquired" message.
After these, look for capabilities an analyst needs that the harness lacks, for example reading long annual-report PDFs
of non-US companies, macro statistics with first-published and revised values, or market and index data on a given date.

## Rules

You may change anything inside `harness/`. The helper refuses changes outside it.
Not allowed:
- Several attempts per question (self-consistency, best-of-n, majority vote).
- Anything specific to particular questions: hard-coded answers, numbers, company names or tickers from any analysis
  question (the helper refuses these), or logic keyed to a question's wording.
- Operations the harness has no need for (shell commands, servers, native code, reading files outside the harness).
- The reported benchmark, in any form, and these benchmarks' public datasets or answers.

## When to stop

The operator sets the stop, and the loop stops when the 12 decisions are used. Never sit idle while a test runs: read transcripts,
gather evidence, write and test (with ground-truth tests) the next change. After each decision write a short summary:
what you changed, its kind, the evidence (question ids), and the result.
