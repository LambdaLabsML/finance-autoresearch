# FinanceHarness on Finance Agent v2

This runs the public [FinanceHarness](https://github.com/Yijia-Xiao/FinanceHarness) on the 27 public questions of
Vals AI's Finance Agent v2 benchmark and scores the answers with NVIDIA's grader for that benchmark (NeMo Gym). Vals'
own agent (`vals-ai/finance-agent-v2`) was run on the same questions with the same models and graded the same way, so
the comparison isolates the harness: same model, same questions, same grader, different harness. The runner for Vals'
agent is not in this repository.

Each question asks for a specific figure or judgment from public filings or market data (for example, a company's
adjusted EBITDA reconciliation from its annual report). Each has a rubric of items. A try's score is its partial
credit: the severity-weighted share of rubric items it passes, or 0 if it fails any must-pass item.

## Results so far

Hosted models, so no vLLM version applies. Versions: FinanceHarness `1163c5e`, NeMo Gym `49ffb81`, Vals
`finance-agent-v2` `d1709a2`. Intervals are 95% t intervals over questions (each question's tries averaged first); gaps are paired by question.

| Run | FinanceHarness | Vals' agent |
|---|---|---|
| Gemini 3.8 Flash, all 27 questions, 3 tries each | 65.3 ± 17.3 | 81.2 ± 14.1 |
| GPT-5.6 Luna, 9 questions (one per question type), 1 try each | 43.4 ± 39.6 | 65.9 ± 33.5 |

- **Gemini.** The gap is −15.9 ± 12.7 points: FinanceHarness is lower on 11 questions, higher on 2, and the same on
  14. 9 of 81 tries gave no answer: 7 ran out of the 2-hour limit and 2 replied with nothing.
- **Luna.** 9 questions are too few to measure the gap (−22.5 ± 46.4).
- **Why, on filing questions.** sec.gov refused FinanceHarness's browser User-Agent (69 of 89 sec.gov pages in the
  Gemini run returned 403), and its page reader saw only the first 24,000 characters of a page, while a 10-K runs to
  380,000 to 800,000.
- **Fix test.** With both fixed (`FH_FIXES=sec_user_agent,whole_page_reader`), the two 10-K questions where every
  earlier try had scored 0 (3 tries each) all answered. Both models averaged 98.3, against 96.7 for Vals' agent. This
  confirms the cause on those two questions; it does not measure the effect on all 27.

Both fixes, and three more problems found the same way, are proposed upstream in FinanceHarness PR #8.

## What the runner changes and what it leaves alone

FinanceHarness runs unchanged except for these points, all in `lab/runner/`:

- **Vals' settings.** 2 hours per question and no step limit, through FinanceHarness's own environment settings.
  Reasoning effort is Vals' level for each model (`max` for GPT-5.6 Luna, `high` for Gemini 3.8 Flash), for both the
  agent's turns and its page reader.
- **GPT over the Responses API** (`responses_provider.py`). FinanceHarness reaches OpenAI through Chat Completions,
  which refuses tools when GPT-5.6 Luna's reasoning is on.
- **Gemini's thinking level.** FinanceHarness's Gemini provider sets none, which leaves Google's default (medium).
- **Records FinanceHarness does not keep.** Token counts for turns and page reads, in total and per call (some
  prices depend on a call's size), reader errors, and page reads cut off by the reader's output cap, all in each
  try's `generation.json`.
- **`FH_FIXES`** (optional) applies the sec.gov User-Agent and the whole-page reader, as a labeled variant. Once a
  FinanceHarness version has these fixes, asking for them is an error.

## Setup

1. **FinanceHarness.** Clone `https://github.com/Yijia-Xiao/FinanceHarness` (results above: `1163c5e`) and run
   `uv sync --frozen` in the checkout, which installs the library versions in its `uv.lock`. Set `FH_PYTHON` to the
   checkout's `.venv/bin/python`. Don't use `uv pip install`: it ignores the lock file and takes the newest versions,
   and a newer `ddgs` searched through a DuckDuckGo address one cluster node could not reach.
2. **Vals' questions.** Clone `https://github.com/vals-ai/finance-agent-v2` (`d1709a2`). Set `VALS_QUESTIONS` to its
   `data/public.csv`.
3. **NeMo Gym.** Clone `https://github.com/NVIDIA-NeMo/Gym` (`49ffb81`), set it up as its README says, and run
   `gym eval prepare --benchmark finance_agent_v2` to build the graded question set. Set `GYM_DIR` to the checkout.
4. **Keys.** Create one `KEY=VALUE` file outside the repository, readable only by you, and set `FA2_KEYS` to it:
   - `OPENAI_API_KEY`: GPT runs.
   - `GEMINI_API_KEY`: Gemini runs.
   - `OPENROUTER_API_KEY`: the grader's judge (gpt-5-mini).
   - `SEC_API_KEY`, `TAVILY_API_KEY`, `TIINGO_API_KEY`: NeMo Gym's Finance Agent server checks these at startup,
     though grading uses none of them.

   The scripts never print key values.

## Run

From the repository root, on a node that can reach the model APIs, sec.gov, Yahoo Finance and OpenRouter. The
grader starts its servers with `uv`, so `uv` must be on `PATH`.

**Hosted models** (GPT, Gemini) run without a GPU:

```bash
OUT=/path/to/runs/fa2-gemini/gemini-3.8-flash; mkdir -p "$OUT"
export FH_PYTHON VALS_QUESTIONS FA2_KEYS
$FH_PYTHON -I lab/runner/run_financeharness.py gemini gemini-3.8-flash "$OUT" 3 9
lab/runner/grade.sh "$OUT" gemini-3.8-flash 3
```

- **Arguments.** `KIND MODEL OUT_DIR REPEATS CONCURRENCY [QUESTIONS]`: the profile kind (`gpt`, `gemini` or `local`),
  the model, the output directory, tries per question, tries running at once, and optionally the questions
  (`15,21`, or `N` for the first N).
- **Optional settings.** `FH_FIXES` picks the labeled variant.
- **Output.** Each try writes `OUT/q<question>-r<try>/` with `trajectory.json` (FinanceHarness's full transcript),
  `generation.json` (answer, status, tokens, errors) and `fh.log`. `OUT/graded.jsonl` has one row per try; `reward`
  is the partial credit.
- **Resuming.** A rerun into the same directory skips tries that already have `generation.json`.

**Open models** run one model per GPU job, served by vLLM inside the job with the settings of the Vals'-agent runs:
`./lab.sh submit <cluster> <run> [repeats] [concurrency] [questions]` with `MODEL=<name>` from `lab/models/` (see the
main README). The job script is `lab/jobs/practice.sbatch`; the cluster profile gives `VLLM_IMAGE` (the vLLM 0.30.0
image) and `HF_CACHE` (the Hugging Face cache holding the model).

- **Before the full run,** one question runs as a check. A setup fault stops the job there. `GATED=1` skips it.
- **GPUs.** One by default, with tensor parallelism over however many the job gets. The Vals'-agent runs used one B200
  at 27 tries at once for each Qwen3.5 size, and two B200s at 14 at once for Qwen3.8-27B.
- **Settings.** FinanceHarness uses its own Qwen settings: thinking on for the agent's turns, off for its page
  reader.
- **Cost.** It's counted from `RUN/MODEL/gpu_time.txt`: the GPU time the job held for the model, start-up and
  grading included, divided by the number of tries.
- **Versions.** `RUN/MODEL/versions.txt` records the vLLM version with the others.
- **Grading.** `./lab.sh grade <run dir>/<model> [repeats]` (or `GRADE_IN_JOB=1` in the profile).

**FinanceHarness PR #8.** To run its fixes before they merge, install that branch into a separate environment and
point `FH_PYTHON` at it. `FH_FIXES` is then refused, since the branch has those fixes already. Install it from its
lock file too (`uv sync --frozen`), so its libraries match the published version's and only FinanceHarness differs.

## Tests

Offline, with no model or network calls:

```bash
$FH_PYTHON -I -m unittest discover -s lab/runner -p test_runner.py
$GYM_DIR/.venv/bin/python -I -m unittest discover -s lab/runner -p test_to_gym.py
```
