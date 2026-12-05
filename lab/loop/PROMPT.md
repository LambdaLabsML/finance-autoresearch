# Improve FinanceHarness for Qwen3.5-9B on the 27 Finance Agent v2 practice questions

## Goal

Raise the score of the open model Qwen3.5-9B on the 27 public Finance Agent v2 questions by changing only the
harness: the agent code around the model (its instructions, its tools, how it searches and reads pages, how it decides
it is done). The model, the questions and the grading stay fixed.

The score is an AI judge's partial credit for each answer against that question's grading checklist (0 to 100),
averaged over tries and then over the 27 questions. Higher is better.

Success means a final harness that beats the starting harness by more than luck explains, confirmed by a fresh rerun.
This is a research study: every candidate counts, including the ones that fail, and every one is logged.

Why it matters: the study asks whether a better harness or training closes the gap between small open models and
frontier models on finance questions. The harness this loop produces is later tested once on a separate sealed
benchmark that the loop never sees. The difference between the gain here and the gain there shows how much the loop
overfit to these 27 questions, which is a result in its own right.

## Background

- Starting harness: FinanceHarness at commit 1573d09 (branch harness-fixes-3), in `harness/`. Over 12 tries per
  question it scores 27.9; this is the starting bar. Vals' own agent scores 38.8 with the same model.
- Scores move a lot by luck, because the model answers differently each time. On the starting harness:
  - One try per question: two passes of the identical harness are typically 6 points apart, 1 in 10 are 12.5 or more
    apart, and the largest gap was 14.5.
  - Three tries per question, averaged: typically 3 points apart, 1 in 10 are 7.3 or more apart.
- 12 of the 27 questions scored zero on every try, none scored full marks every time, and 15 vary from try to try.
- About 83% of each try is spent waiting on the model, the rest on web searches and downloads. Web pages handed to
  the model whole make up about 59% of everything the model reads.
- The starting harness already contains 11 fixes (commits 98d0a5d to 1573d09): a declared User-Agent for sec.gov,
  whole-page reading, kept tables, exhibit reading, a free SEC filing search, price-tool fixes, a retry when the page
  reader runs out of output, and refusing a blank final answer. Do not redo these.

## Setup

- You work in a container with no GPU. You cannot run the model yourself; every test goes through the scoring helper.
- To test a commit, create an experiment whose script is `bash lab/loop/request_score.sh <stage>` (stages below).
  Commit your harness change first; the script refuses uncommitted work. The scoring helper, outside your container,
  runs the 27 questions on one NVIDIA GH200 (27 tries at once), grades the answers, applies the keep-or-drop rule, and
  returns a metrics line. There are two GH200s, so two requests run at once (two experiments in the lab's queue); others wait in line. Compare
  results only through the helper's metrics: the two GPUs have slightly different drivers.
- From 2026-11-14 01:40 UTC a `screen` request runs the whole ladder by itself: a passed screen continues to its
  confirm, an accepted confirm to its paired remeasure, a compute-candidate to its paired test, all in the same
  request. The log shows each stage's result ("screen result: ...", "confirm result: ..."); the metrics line is the
  last stage reached. Do not request confirm or remeasure separately for such a commit. A request takes 30 minutes
  (dropped at screen) to about 3 hours (kept). Requests run on whichever GH200 frees first.
- Never stop work waiting for an answer from the operator. Ask by message, then keep testing under the current rules
  and note the caveat in your conclusions; the operator will change the rules if needed (2026-11-14: the GPUs sat
  idle from 11:50 to 17:40 while a question waited).
- The stored bar is the mean of all the bar commit's tries (pooled, 2026-11-14), re-pooled whenever its code runs
  again; `bar` in the metrics is that pooled score.
- Never sit idle waiting for a result. While passes run, build, commit and queue the next changes: requests wait in
  line for a free GH200, so keep at least two queued. Check results when they arrive, not by waiting in a loop.
- Runtime: a screen (one try per question) takes about 25 to 30 minutes; a confirm, remeasure or final takes about
  45 to 60 minutes. Wait with `the-lab wait` in the background rather than polling.
- What you can read after a pass: `/visible/<run>/` holds each try's transcript (`generation.json`, `trajectory.json`,
  `fh.log`, folders `qNN-rM` for question NN, try M) and `scores.json` (score per question per try).
  `/visible/questions.csv` has the 27 question texts. `/visible/results/<request>.log` has the helper's log.
- Metrics: `bar` (the current best's score), `screen_score`, `screen_gap`, `screen_pass`, `confirm_score`,
  `confirm_gain`, `accepted`, `remeasure_score`, `remeasure_gain`, `kept`, `final_score`, `judge_errors`, `missing_answers`,
  and `incomplete`, `refused` or `failed` when a pass decided nothing. Higher is better for every score and gain.
  Compute metrics (from 2026-11-13 evening): `computed_prompt_tokens_per_try` (prompt tokens the GPU had to compute,
  i.e. not served from vLLM's prefix cache; lower is cheaper), `compute_share_of_bar`, `compute_candidate`,
  `paired_score`, `paired_bar_score`, `paired_gain`, `bar_computed_prompt_tokens_per_try`.

## How a candidate is judged (the helper applies this; follow its verdict)

From 2026-11-14 night, the statistical keep rule. A `screen` request runs everything by itself.
- The bar is the pooled mean of every try of the bar's code (`bar` in the metrics). Runs of identical code vary
  exactly as much as try-to-try luck predicts (checked over 35 versions), so no side-by-side runs are needed.
- After each stage the helper computes your change's estimated gain over the bar (`est_gain`), its standard error
  (`se`, from each question's measured try-to-try variance), and `p_better`, the probability the change is better.
- Decision by your change's total tries: after 1 try (screen) drop if p_better < 0.05; after 3 (confirm) keep if
  > 0.95, drop if < 0.20; after 6 (`more`) keep if > 0.90, drop if < 0.30; after 9 (`more` again) keep if > 0.70,
  otherwise drop. Undecided stages continue automatically with 3 more tries. `decision` is keep, drop or continue.
- Compute rule, same thresholds: a change using at most 85% of the bar's computed prompt tokens per try is kept if
  `p_within_2` (probability it is no more than 2 points worse) passes the keep threshold (`kept_by`: compute).
- Bug fixes (2026-11-16): start the commit subject with `Bug fix:` when the change repairs a tool that
  demonstrably misbehaves (wrong output for an input it should handle), and give the evidence from your transcripts in
  the commit body (how many calls hit the bug, one example). Such a commit is also kept when `p_within_2` passes the
  keep threshold (`kept_by`: bug fix): a repair that scores level is still worth keeping, because a broken tool
  misleads every later test. A fix that is probably worse is still dropped. Use it only for real bugs, never for new
  behavior.
- Did it fire (2026-11-16): add one line `Fires-when: <Python regex>` to the commit message. The helper
  searches each try's trajectory.json for it; questions with a match are the ones your change acted on
  (`fired_questions`). The decision then uses the gain on those questions (`targeted_gain`, `p_better_targeted`),
  since elsewhere the change did nothing and score movement there is luck (`untouched_gain` shows that luck). Guard:
  if the overall result says the change is probably more than 2 points worse (`p_within_2` at or below 0.5), it is
  not kept at that stage. No match after 3 tries: dropped as `never fired`. The regex must match text that appears
  only when the change acts (its tool output, a new note's wording, a new argument), never a tool name or system
  prompt text, which are in every transcript. Test it on your own past transcripts first. Leave the line out for a
  change that acts on every question (a system-prompt rule).
- Steadier bar (2026-11-16, fix A): when a kept change has a `Fires-when:` line, on the questions where it
  never acted the bar also counts the tries of the version it was built on (the code there behaves the same), so the
  bar rests on many more tries. Another reason to always write a good `Fires-when:` line.
- Undoing a keep (2026-11-16, fix B): after the new bar's fresh tries (`final`), they are compared with the
  version it replaced. If the change is probably worse there (P(better) under 0.20 after 3 fresh tries, 0.30 after 6;
  for a bug fix, probably more than 2 points worse), the keep is undone (`undone: 1` in the metrics): the bar goes back
  to the previous version, and the undone commit and anything built on it are refused. Cherry-pick any later changes
  you still want onto the restored bar and screen them again.
- Pooled bar (2026-11-16 21:30; replaces the same-time bar of 05:50): your change is compared with every
  unselected try of the bar, from any time and both GPU types (repeat runs of identical code vary no more than luck
  predicts, and B200 and GH200 score the same). The helper runs 3 tries of the bar every 6 hours on each GPU type to grow
  that pool and to check for drift. `bar` in your metrics is the pooled bar; `bar_tries` how many tries it rests on.
- When the bar moves during a test (2026-11-16 evening): a change already under test finishes its stages
  against the bar it was built on. If it would be kept there, it ends as `won` instead: cherry-pick it onto the
  current bar, add a line `Won-on-base: <full sha of the winning commit>` to the commit message, and request `screen`.
  That screen becomes a 3-try confirmation on the current bar (`merge`): kept if it is probably no more than 2 points
  worse (p_within_2 above 0.80), dropped if probably more, otherwise it continues with the usual stages. A request
  still waiting in the queue when the bar moves is refused as before (it has not started).
- After a keep, 3 fresh tries of the new bar run automatically (`final`), so its pooled score is not just the tries
  that got it picked. Every later change must be built on the new bar (the helper refuses others).
- Expect about 7 tries per change on average: roughly 25 minutes for a quick drop, 2 to 3 hours for a close call.
6. Never rank on `screen_score`; rank on `confirm_gain`. Tag every experiment `data-fa2-public27` and one of
   `stage-screen`, `stage-confirm`, `stage-remeasure`, `stage-final` (a confirm that runs the paired test keeps
   `stage-confirm`).

## Retest list from the operator, 2026-11-16 (an audit of every change tried so far)

An audit read the transcripts of the 46 changes tried so far. About a quarter were tested with a bug in the change
itself, were judged against an inflated bar, or ran in the bad stretch on 2026-11-15 19:00 to 20:35 UTC when scores
fell for reasons outside the harness. Those results say nothing about the idea. Work through this list in order before
new ideas, each built on the current bar, each with a `Fires-when:` line where the change acts on specific output.

1. `Bug fix:` sec_reported_financials, list arguments given as text. When the model passes the line items as a text
   string such as `["Revenue", "Net income"]` instead of a list, the tool splits on commas and keeps the brackets and
   quotes, so it searches for headings like `["Revenue` (225 of 234 such headings in the best version's
   transcripts). Splitting on commas also breaks names that contain one: 34 lookups landed on "Revenue, Remaining
   Performance Obligation". Parse a list-looking string as JSON; otherwise split only outside quotes; strip brackets
   and quotes.
2. `Bug fix:` sec_reported_financials, "total stockholders equity" is mapped first to LiabilitiesAndStockholdersEquity
   (total liabilities and equity): 375 of 868 equity lookups. Map it to StockholdersEquity first. Items 1 and 2 may
   share one commit to save GPU time.
3. The reader marks readable pages unreadable when it is given the question as its goal (7212bfa, 954cadc): it often
   returns an empty summary and the page is labelled "could not read / paywall" (12% of large pages, 2% without the
   goal). Make the reader set accessible=false only for a paywall, an error page or an empty page, never because
   nothing relevant was found; then retest 7212bfa's idea with that fix in the same commit. 954cadc's tighter view
   only if that holds. If the bar itself mislabels readable pages, the fix alone is a `Bug fix:`.
4. The reader "copy figures exactly" prompt alone, from 85a17f (it was bundled with an anchor_date change that never
   ran, and judged against an inflated bar).
5. 331a9d4 (input-qualifier check), rebased and retested: leaned positive under the old rule, about 25% more compute.
6. b51665a (guidance midpoints), retested with the matching kept within one line: the later version fa3dbae let 92 of
   633 annotations land on the next row. Its losses came from questions it did not touch.
7. Rerun unchanged on the bar: c63426d (calc named results; the mechanism worked, 324 of 345 results named),
   aefcb2b (find_in_page sentence pieces), e5775c8 (EBITDAR rule; skip it if a126ee5 is kept, which covers the case).
8. Low priority: c7924b9 (8-K 7.01/8.01 fallback keeps only the newest 10 of 20 to 30 8-Ks, dropping older releases;
   fix the cap first); dbbf558 (related XBRL items matched by the last word of the name, pulling unrelated items; use
   the filing's calculation relationships instead); 71ebd62 (labels 404 pages and directory listings "not blocked").

Do not retry, in any form: the 8-K "event date" label, "use the latest restated figures", "quote the stated premium".
Their transcripts show the change itself steering answers wrong where it acted.

## Bug fixes from the operator, 2026-11-13 evening (from comparing passing and failing tries of the same questions)

Three general defects, to fix before new ideas. Do them as two changes: (A) the page-search fix alone, (B) the
list-argument fix and the filing date labels together. Small correct fixes rarely move the 27-question average
by 4 points on their own, which is why B is grouped. Branch from the current bar.

A. `find_in_page` drops its best passages (tools/research/find.py, `find_passages`). It picks the top-scored
   passages, re-sorts them into page order, then stops at the first passage that would pass the 9,000-character
   limit (`if used + len(block) > _MAX_OUTPUT_CHARS and out: break`). Long early passages use up the space and the
   best-scoring ones, often tables and notes late in a filing, are cut. About 90% of find_in_page calls in recent
   runs returned fewer passages than requested. Fix: apply the limit in score order (keep the best, skip any
   passage that does not fit rather than stopping), then sort the kept passages into page order for display, and
   say how many matching passages were left out and how to get them (more specific terms).
B1. List arguments written as text are misread (runtime/arg_coercion.py `coerce_stringified_json`; tools/research/
   xbrl.py `_wrap` and `_match`). When the model sends `items` as the string "['revenue']", the tool searches for
   that literal text and its matcher ranks a looser label ("Cost of Revenue") above the real one; 55 of 1,551
   sec_reported_financials calls sent such strings. Fix: parse Python- or JSON-style list strings into lists, strip
   brackets and quotes in `_wrap`, prefer exact label matches in `_match`, and say so when a match is loose.
B2. Filing dates are ambiguous (tools/research/filings.py `_render`, which prints "filed DATE, period DATE"). For
   current reports (8-K, 8-K/A, 6-K) the "period" is the date of the earliest event reported, not when the news
   became public, and tries used it as the announcement date. Fix: for those forms print "made public (filed) DATE
   · event date DATE"; keep "period" for periodic reports. Add one line to runtime/prompts.py: a market reaction to
   news is measured from the first trading day the news was public (its filing or press-release date), not from
   the event date.

Retests (the operator, 2026-11-13 night), after bug fixes A and B: these were screened once and never confirmed. Rebuild
each on the current bar and take it through screen and confirm: (1) ideas 19+20 together, as in idea 21 (exact calc
output instead of '.6g', tolerant multi-step worksheet, npv/irr); (2) idea 23 (the price tool explains a delisted
or acquired ticker and points to where its pre-deal price is documented).

More fixes from the pass/fail comparison (the operator, 2026-11-13 night), after the retests above. General only: no
company, ticker, person, number or date from the 27 questions in code, prompts or examples.
C. One change, bundling C1 and C2 (each is small on its own):
   C1. Page reader copies, never derives (tools/research/visit_reader.py, EXTRACTOR_PROMPT): figures, dates and
       lists exactly as the page states them, with their labels, periods and units; no ratios or rounding of its own;
       never attach a date to an event unless the page states that date for it; keep every item of a list.
   C2. Calendar-day price changes in code (tools/data/equity/prices.py): optional anchor date and calendar-day
       offsets; for each offset return the target date, the trading day actually used (the next open day when the
       market is closed), its close and the percent change from the anchor close.
D. One change: a compact finance reference in runtime/prompts.py covering the standard concepts broadly, written
   from general finance knowledge, not only the ones the practice questions exposed (the operator: add all relevant
   concepts). Metrics: growth and CAGR; gross, operating, EBITDA and net margins; adjusted (non-GAAP) measures; free
   cash flow; ROE, ROA, ROIC; inventory, receivable and payable turnover and days (inventory and payables over cost
   of sales, receivables over revenue); leverage and interest or fixed-charge coverage; P/E, EV/EBITDA, EV/sales;
   per-share figures; dividends, payout and yield; percent vs percentage points vs basis points. Data rules: for a
   series across years take each year from the most recent filing that reports it (later filings restate earlier
   years, e.g. after a divestiture, "continuing operations"); GAAP figures are in 10-K/10-Q, non-GAAP ones in
   earnings releases (8-K exhibit 99.1); guidance ranges use midpoints and guided-over-guided ratios; both sides of a
   ratio from the same table and basis; divide unrounded figures; fiscal-year naming by period end; calendar vs
   trading days; units and scale. Keep it under about 1,500 tokens (the prefix cache keeps a fixed system prompt
   cheap). Ideas 32 and 33 were narrower versions and inconclusive.

## Focus from the operator, 2026-11-15: the questions that never score

Five questions earned no credit in any of the 180 tries since Nov 14: q04, q09, q11, q17 and q25 (q19, q23 and q24
score only rarely). Each one that starts passing is worth about +3.7 on the average, more than any recent change.
Make them your main focus until further notice:
1. For each, read the question and several recent transcripts end to end. There is no passing try to compare with, so
   ask instead: what would a correct answer need (which documents, which figures, which periods, which calculation)
   that the run never obtained or got wrong? Classify: missing source or tool, missing finance knowledge, wrong
   method, or the run ran out of rounds or context.
2. Look at what is out there. You may use web search for a short review of how published finance agents, papers on
   financial question answering, and open-source tools handle these task types (adjusted EBITDAR and rent
   adjustments, comparable-company multiples at a given date, gross-margin bridges from 8-Ks, LBO models). Use it for
   methods and tool ideas only. Never search for the questions' own wording, companies or tickers, or for this
   benchmark's answers: a third-party page that publishes some of its answers already exists, and using it would be
   cheating.
3. Fix the general cause and test each fix on its own (a tool or source change separately from any edit to the
   finance reference; two reference edits scored far below the bar on their first try).
Report what you find for each question in a message, even when the fix fails.

## On hold (the operator, 2026-11-15): removal experiments

Do not test removals (shortening the finance reference, cutting prompt sections or tools) until the operator says so.

## Your own ideas (the operator, 2026-11-14): a standing part of the job

Most recent ideas came from the operator's lists. Keep generating your own: at least one of every three changes you queue
should be your own idea, backed by evidence from transcripts. A procedure that worked well (the operator's pass/fail
comparison, 2026-11-13):
1. From /visible/<run>/scores.json, pick a question that passes in some tries and fails in others within the same
   run (the most informative), or one that never scores.
2. Put a passing and a failing try of that run side by side (trajectory.json tool_log, tool results, final answer)
   and find the first point where they diverge: which tool call, which tool output, which reasoning step.
3. Classify the cause (tool gave bad or misleading output; wrong call or arguments; right data, wrong reasoning;
   answer incomplete; luck) and check how often it recurs across other tries and questions.
4. Propose the general fix the evidence points to, and say how many tries it would have changed.
Also look across all questions for costly patterns (repeated searches, long pages read for one figure, retries) and
for the seven questions that have never scored: what would a correct answer have needed that the run never found?

## Rules

You may change anything inside `harness/`: prompts, tools, search and page-reading logic, stopping rules, retries.
The helper refuses any commit that changes files outside `harness/` (the model, the server settings, the job scripts,
the grading and this protocol are fixed).

Not allowed:
- Several attempts per question (self-consistency, best-of-n, majority vote, parallel research passes with a
  pick): the operator, 2026-11-13, "just a waste of GPU time". Fix why a try goes wrong instead.
- FrontierFinance, in any form. It is not in your container; do not look for it elsewhere.
- Anything specific to these 27 questions: hard-coded answers, numbers, company names or tickers, or
  question-by-question logic. This includes examples in tool descriptions and prompts: the model reads those on
  every question, so an example drawn from a practice question is a hint about it. Use companies that are not in
  `/visible/questions.csv`. Every change must make sense for an unseen finance question.
- Operations the harness has no need for: sudo, running shell commands or other programs, raw sockets or servers,
  native code, deleting directory trees, or reading files outside the harness. Harness code runs on a shared GPU
  account, so the helper refuses these.
- The 27 questions' grading checklists, reference answers and the judge's item-by-item comments. They are not in your
  container. You may read the questions, your transcripts and the per-question scores.

## Note from the operator, 2026-11-12

Seven of yesterday's versions used companies from the practice questions as examples in tool descriptions (Electronic
Arts / EA, CrowdStrike / CRWD, SUI): d9b35237, d7a0952f, accd38b8, c28661db, 3ff6d5ae, c1a6c033 and e4bb8198. Their
scores may include a hint from those examples, so they don't count. The helper now refuses any commit that adds a name
or ticker from the 27 questions, and tells you which one. Redo the promising ones with examples from other companies,
as new commits, and screen them again. Start with the reported-financials tool (3ff6d5ae, confirm gain +6.8) and the
fiscal-year naming fix (e4bb8198), since they came closest.

## Directions from the operator, 2026-11-13

Measured on the starting harness: web pages are 59% of everything the model reads, and 59% of page visits go to a
page that is read more than once (564 visits, 336 distinct pages, 97 repeats within a single try). Explore these, each
as its own idea, judged by the usual rule (and note the time per try, since the point is also cost):
1. Separate the document from the goal. Today the page reader's prompt puts the research goal before the page, so the
   server can never reuse its work on a page it has read before. Put the page first and the goal after, so repeat reads
   share their opening text and the server's prefix cache can skip recomputing them.
2. Process each page once per try: cache the fetched and cleaned text by URL and content hash within a try. Do not
   share the cache across tries: each try must stay independent.
3. Clean pages before the model reads them: strip navigation, scripts, repeated headers and boilerplate; write tables
   compactly. Check that no figures are lost (an earlier fix exists because a reader that cut pages short lost tables).
4. Prefer structured, machine-readable sources over reading whole documents: the SEC's XBRL data (company facts,
   frames) for reported figures, structured financial statements, and EDGAR full-text search, instead of reading a
   whole filing to find one number.

## More directions, from a review of failed tries (2026-11-13)

A review of the starting harness's transcripts on the questions it never gets credit for found that most failures are
the model choosing the wrong formula or definition, or the wrong period or filing, and some answers skip a required
part. Tool ideas worth testing, each as its own idea and each general (nothing specific to any practice question):
1. A finance formula library: standard definitions (for example days inventory, capex intensity, EV/EBITDA, deal
   premium over the undisturbed price, CAGR, adjusted versus reported metrics), each stating which inputs it needs.
2. A date and fiscal-period calculator: days between dates, fiscal-year boundaries, which fiscal quarter a date is in.
3. A worksheet that records each figure with its company, fiscal period and source before any calculation, for
   comparables and multi-year models.
4. All arithmetic through the calculator, plus a check that every number in the final answer matches a calculation.
5. A final-answer checker that splits the question into its required parts and confirms each has a number and source.
6. Confirm that a ticker maps to the intended company before researching it.
7. Prefer the latest restated figures when building a multi-year series.
8. When an 8-K's main document is an empty shell, open its exhibits (the earnings release) automatically.
9. Stop repeated near-identical web searches.
Two harness bugs the review found: (a) final answers sometimes contradict the agent's own calculation results; a review
pass that rewrites the report may cause it, so keep the draft and compare; (b) the reported-financials tool has returned
the wrong concept for total equity (you may already have fixed this).

## First ideas

Build and test these six first, one idea each, in this order, each branching from the current bar's commit. They
were chosen by hand from traced failures (mostly on Qwen3.5-27B):
1. A find-in-document tool that returns the exact passage or table row from a page, instead of a summary.
2. A page reader that quotes figures exactly instead of summarizing them.
3. Filing search results labeled with the fiscal period each filing covers.
4. Give the agent the question's as-of date.
5. Before the final answer, a checklist of the question's parts, so none is left unanswered.
6. Catch repeated searches (the same or nearly the same query) and tell the agent.

After the six, propose your own ideas, each naming the failure it fixes (with transcript evidence). Two places worth
looking: long pages dominate the model's work, so giving the model only the relevant parts may help both speed and
accuracy; and 12 questions never get credit, so read their transcripts to find out why before changing anything.

## When to stop

Stop at the freeze date, 2026-11-18. Your own API spend is capped at $50 per 24 hours, counted from 17:36 UTC each day, not by calendar day (raised from $30 on 2026-11-13); when the day's cap is reached you are
paused until 00:00 UTC, so keep notes on the idea you are working on. Then run `final` and write a summary: what was
tried, what was accepted, and the final number.
