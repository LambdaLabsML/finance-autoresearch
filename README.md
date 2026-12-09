# Finance Autoresearch: the loop code

This repository holds the automated loop in which two AI coding agents improved
[FinanceHarness](https://github.com/Yijia-Xiao/FinanceHarness), an open-source finance research agent, for a small open
model, Qwen3.5-9B. The agents changed only the harness: the instructions, tools and checks the model works through.
A scoring service outside the agents' reach ran each change on GPUs, graded the answers, and decided whether to keep it.

- What the loop did, and the results: [Finance Autoresearch at Lambda](https://lambdalabsml.github.io/finance-autoresearch/).
- The harness the loop produced: [sofasogood/FinanceHarness](https://github.com/sofasogood/FinanceHarness) (tag
  `finance-autoresearch-2026-11-30` is the measured version).

The code is published as the record of the method and as a starting point for running a similar loop. It was written
for one Slurm setup and is configured through settings files, so expect to adapt it to your cluster.

## What is and isn't in this repository

Included:

- The scoring service (the "helper"), both keep-or-drop rules, and the candidate checks.
- The job scripts that serve the model with vLLM, run the harness on a question set, and record GPU use.
- The runner and grading adapter for Vals AI's Finance Agent v2 public questions (graded with NVIDIA's NeMo Gym).
- The agents' instructions for both protocols, their container jobs, and the spend watchdog.
- Example settings files with placeholders.

Not included:

- FinanceHarness itself. You place it in `harness/` (see [Put the harness in place](#put-the-harness-in-place)).
- Grading for FrontierFinance, the study's sealed final test. Its questions, answers and per-question scores never
  reached the loop, and its grading scripts are not published here. Protocol v2's instructions
  (`lab/loop/PROMPT.v2.md`) do quote two aggregate FrontierFinance results of earlier harness versions: +8 points for
  the hand fixes made before the loop, and about 0 for the first loop's frozen harness.
- Material the study built from the questions its agents could read: the lists of company names and tickers the
  candidate check refuses, and an audit of conventions in the harness that the agents started from. The scripts that
  build the name lists and the benchmark halves are included, so you can build your own from the data you use (see
  [Run protocol v2](#run-protocol-v2)).
- The graders and question files of the four development benchmarks that protocol v2 uses. You bring your own; the
  interface they must follow is described below.
- Run data, transcripts, logs and the git history of the study's working repository.

## How the loop works

Each agent works in a container with no GPU. It sees only its clone of this repository, a read-only folder of results
(`/visible`), a folder where it drops scoring requests (`/requests`), and pause flags. Of all keys, only its own
Anthropic API key goes in. The agents ran Claude Code (version 2.1.322; the job scripts default to the model
`claude-opus-5-5`) and shared a lab server from [the_lab.api](https://github.com/LambdaLabsML/the_lab.api) for their
experiments, ideas and messages.

One round of the loop:

1. An agent changes files under `harness/`, commits, and runs `request_score.sh`, which writes a request file
   (`{"id", "sha", "stage"}`) and waits for the result.
2. The helper (`lab/loop/score_daemon.sh`), running outside the containers from the operator's trusted checkout,
   claims the request and fetches the commit from the agents' clone.
3. `lab/loop/check_candidate.py` refuses the commit if it changes anything outside `harness/`, adds a company name or
   ticker from any question the agents can read, or adds operations the harness has no need for (shell commands,
   servers, native code, and so on).
4. The helper builds a worktree with the candidate's `harness/` on top of the trusted checkout, so the job scripts,
   grading and rules are always the operator's.
5. The evaluate script for the protocol runs the questions as Slurm GPU jobs (vLLM serves the model inside each job),
   grades the answers, and applies the keep-or-drop rule.
6. The helper writes a metrics line and a log where the agent can read them, and copies the transcripts the agent is
   allowed to see. Grading checklists, reference answers and the judge's comments are never copied.

Around the loop, `lab/loop/watchdog.sh` totals each agent's API spend from its session logs and pauses the agent for
the rest of a 24-hour period once it reaches the cap ($50 in the study).

## How the loop decides what to keep

The model answers differently on each try, so one run of the 27 practice questions moves by about 4 points by chance,
which is about the size of a real improvement. Both protocols compare a change with the current best version (the
"bar") question by question and turn the estimated gain and its standard error into a probability that the change is
better: P(better) = Φ(gain / SE).

### Protocol v1: the 27 practice questions

Protocol v1 (November 11 to 18, 2026) scored each change on Vals AI's 27 public Finance Agent v2 questions, graded
with partial credit by NeMo Gym's grader with GPT-5 mini as the judge. The rule is in `lab/loop/loop_state.py`:

- The bar is the pooled mean of every try of the bar's code, with each question's try-to-try variance measured over
  all runs.
- A change gets one try per question, then more tries while the answer is unclear. After 1 try it is dropped if
  P(better) < 0.05; after 3 tries it is kept if P(better) > 0.95 and dropped if < 0.20; after 6, kept if > 0.90 and
  dropped if < 0.30; after 9, kept if > 0.70, otherwise dropped.
- Compute rule: a change that uses at most 85% of the bar's computed prompt tokens per try (prompt tokens vLLM's
  prefix cache could not serve, from `lab/loop/compute.py`) is kept if it is probably no more than 2 points worse.
- Commit-message lines steer the rule: `Bug fix:` (a repair, kept if probably no more than 2 points worse),
  `Fires-when: <regex>` (judge the change on the questions where its output appears), and `Won-on-base: <sha>` (a
  winning change moved onto a newer bar).
- After a keep, fresh tries of the new bar run at once; if the keep looks worse on them than the version it replaced,
  it is undone.

### Protocol v2: four benchmarks, split into halves

Protocol v1 fitted the practice questions: on new questions much of its gain did not hold. Protocol v2 (from
November 22, 2026) judges changes on questions the agents never see. Each of four development benchmarks
(FinDeepResearch, FinanceBench, FinRetrieval and FinSearchComp) is split at random, once, into an analysis half that
the agents read and an evaluation half that judges them. The rule is in `lab/loop/v2/judge.py`:

- Quick check (`request_score.sh probe FILE`): one try on up to 80 analysis-half questions the agent picks. It
  returns transcripts and per-question scores next to the bar's, and decides nothing.
- Decision (`request_score.sh screen`): one try on each evaluation half, dropped early if P(better) < 0.05 or any
  benchmark is probably more than 2 points worse; otherwise two more tries.
- Keep if P(pooled gain > 0) ≥ 0.95 and no benchmark has P(more than 2 points worse) ≥ 0.90. The pooled gain is the
  plain average of the four benchmarks' gains.
- Repair rule: a fix to a tool's wrong output is also kept if its ground-truth test passes on the change and fails on
  the bar, it is not worse on the questions where it acted (`Acted-when: <regex>`), and it is not probably more than
  2 points worse overall.
- Questions where any try opened a benchmark's public dataset page are left out. A decision whose runs show far more
  sec.gov failures than the bar's is void and run again.
- Every decision needs a `Kind: verification|mindset|convention|removal` line. The agents share a cap of 12
  decisions; up to three run at once.

| | Protocol v1 | Protocol v2 |
|---|---|---|
| Questions that judge a change | The 27 practice questions | Evaluation halves of four benchmarks |
| Questions the agents read | The same 27 | Analysis halves (practice set shown for reference only) |
| Tries per change | 1, 3, 6 or 9 per question, as the rule needs | 1, then 3 per evaluation half |
| Feedback without a decision | None | Quick checks on analysis-half questions |
| GPUs in the study | Two GH200s over ssh (agent A), a held B200 pair (agent B) | Queued single-B200 jobs |
| Evaluate script | `lab/loop/evaluate.sh` | `lab/loop/v2/evaluate_v2.sh` |
| Agent instructions | `lab/loop/PROMPT.md`, `PROMPT.b.header.md` | `lab/loop/PROMPT.v2.md`, `PROMPT.v2.roles.md` |

The instructions are kept as the agents read them, dated decisions included, as a record of the method, with these
differences:

- People's names are removed or replaced by "the operator".
- Protocol v1's files (`PROMPT.md`, `PROMPT.b.header.md`) are the versions committed on 2026-11-16. The edits made
  after that, until the freeze on 2026-11-19, are not included: mostly build orders for single ideas from the operator's
  transcript comparisons (187 added lines in agent A's file, 224 in agent B's), a later freeze time, and an updated
  agent B header.
- Commit IDs, branch names (such as `harness-fixes-3`), and message and idea numbers in the instructions refer to the
  study's unpublished working repository and its lab server, so you can't look them up.

## File map

| Path | What it does |
|---|---|
| `lab.sh` | Entry point: build the harness environment, submit, check and fetch practice runs, grade |
| `lab/clusters/example.env` | Cluster profile with placeholders: Slurm options, vLLM image, caches, data and grader locations |
| `lab/clusters/example-remote.env` | Profile for a second cluster reached over ssh, with vLLM in a Python environment |
| `lab/models/*.env` | The served model's Hugging Face revision and vLLM parsers (`qwen3.5-9b` is the loop's model) |
| `lab/jobs/practice.sbatch` | One practice run: serves the model, checks the network, runs the tries, samples the GPU |
| `lab/jobs/b200_holder.sbatch` | Holds a pair of GPUs and runs one practice run per GPU on request |
| `lab/bench/gpu_sampler.py` | Records the GPU's memory and counters every second (`gpu.csv`) |
| `lab/runner/` | Runs FinanceHarness on a question set, one process per try, and grades Finance Agent v2 with NeMo Gym ([README](lab/runner/README-finance-agent-v2.md)) |
| `lab/setup/vllm_env.sh`, `vllm_local_env.sh` | One-time vLLM setup for `VLLM_MODE=venv` profiles |
| `lab/loop/settings.example.env` | The loop's settings with placeholders |
| `lab/loop/score_daemon.sh` | The helper: claims requests, checks and assembles candidates, runs the evaluate script |
| `lab/loop/check_candidate.py` | Refuses changes outside `harness/`, names from readable questions, and risky operations |
| `lab/loop/parse_request.py` | Validates request files |
| `lab/loop/request_score.sh`, `container/request_score.sh` | The agents' request script (the container copy is mounted read-only) |
| `lab/loop/request_score_b200.sh` | Protocol v1: agent B's request script, which marks its requests for its own helper |
| `lab/loop/make_visible_questions.py` | Writes the practice questions the agents read, without the grading checklists |
| `lab/loop/evaluate.sh`, `loop_state.py`, `compute.py` | Protocol v1: stages, keep rule and bookkeeping, compute measure |
| `lab/loop/b200_slot.sh`, `bar_controls.sh` | Protocol v1: a run on the held pair; periodic fresh tries of the bar |
| `lab/loop/v2/` | Protocol v2: evaluate script, keep rule, scores, job scheduling, setup tools ([notes](lab/loop/v2/README.md)) |
| `lab/loop/container/` | The agents' image build, container jobs and in-container supervisors |
| `lab/loop/watchdog.sh`, `spend.py` | Spend cap per agent |
| `lab/loop/PROMPT*.md` | The agents' instructions |

## Requirements

- A Slurm cluster with NVIDIA GPUs. Each run uses one GPU; Qwen3.5-9B is served in 16-bit weights. The study used B200
  and GH200 GPUs.
- vLLM 0.30.0, either as an enroot image run through pyxis (`VLLM_MODE=container`) or in a Python environment
  (`VLLM_MODE=venv`).
- The model `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, in a Hugging Face cache.
- uv (the study used 0.12.10) and Python 3.12 for the harness; `python3` on the login node for the loop's scripts.
- Network access from the GPU nodes to sec.gov, Yahoo Finance and DuckDuckGo, which the harness's free tools use.
- A name and contact email for sec.gov, which refuses automated tools that don't declare one (`FH_SEC_USER_AGENT`).
- For grading the practice set: Vals AI's [finance-agent-v2](https://github.com/vals-ai/finance-agent-v2) at `d1709a2`
  and NVIDIA's [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) at `49ffb81`, set up as `lab/runner/README-finance-agent-v2.md`
  describes, and a key file with an OpenAI key for the judge (GPT-5 mini) plus the keys NeMo Gym's server checks at
  startup (`OPENROUTER_API_KEY`, `SEC_API_KEY`, `TAVILY_API_KEY`, `TIINGO_API_KEY`).
- For the agents: an Anthropic API key, a CPU queue that allows week-long jobs, and the container image that
  `lab/loop/container/build.sh` builds (Node 22, Claude Code 2.1.322, the_lab.api at `95012ce`).
- For protocol v2: the four development benchmarks' question files and graders, and an OpenAI key to build the name
  lists.

## Set up

### Get the code

```bash
git clone https://github.com/LambdaLabsML/finance-autoresearch.git loop
cd loop
```

### Put the harness in place

The loop changes `harness/`, so it must be a tracked folder in your copy of this repository. The study started from
FinanceHarness commit `1573d093136bec259a4b816e18e594613bb78772`, tagged `finance-autoresearch-start` on the fork (11 hand fixes on top of upstream FinanceHarness,
before the loop), which is on the main branch of the public fork:

```bash
git clone https://github.com/sofasogood/FinanceHarness.git /tmp/financeharness
git -C /tmp/financeharness archive 1573d093136bec259a4b816e18e594613bb78772 | (mkdir harness && tar -x -C harness)
git add harness
git commit -m "Add FinanceHarness 1573d09 (the loop's starting harness) in harness/"
```

To start from the loop's final harness instead, archive the tag `finance-autoresearch-2026-11-30` (commit
`7386a3246248ed3158e79b5e128fae92bf5812a4`).

### Write a cluster profile

1. Copy `lab/clusters/example.env` to `lab/clusters/CLUSTER.env`, where `CLUSTER` is a name you choose.
2. Replace each `/path/to/...` and `<...>` value. The comments in the file say what each setting is.
3. Commit the profile. The loop's worktrees and remote checkouts are made from commits, so they don't see an
   uncommitted profile. A profile holds file locations and Slurm options only, never key values.

### Declare a contact for sec.gov

Create `~/.config/finance-autoresearch/private.env` (or set `LAB_PRIVATE_ENV` to another file), outside the
repository:

```bash
FH_SEC_USER_AGENT="Your Name you@example.com"
```

### Build the harness environment

```bash
./lab.sh env CLUSTER
```

## Run a small end-to-end example

These steps run the starting harness once on the practice set, grade it, and then score one harness change through the
helper under protocol v1, with you in the agent's place. They need a cluster profile, the practice-set grading
requirements, and two GPUs for the last part.

1. Run the 27 practice questions, one try each, all 27 at once:

   ```bash
   ./lab.sh submit CLUSTER smoke 1 27
   ./lab.sh status CLUSTER
   ```

   The run writes `$(./lab.sh rundir CLUSTER smoke)/qwen3.5-9b/`, with one folder per try (`q<question>-r<try>/`
   holds the answer, the transcript and the harness log), `vllm.log`, `versions.txt`, `gpu.csv` and `gpu_time.txt`.
   In the study, a pass of 27 tries took about 25 to 30 minutes on one GPU.

2. Grade it:

   ```bash
   GRADE_PROFILE=CLUSTER ./lab.sh grade "$(./lab.sh rundir CLUSTER smoke)/qwen3.5-9b" 1
   ```

   `graded.jsonl` gets one row per try; `rubric_partial_credit` is the try's score from 0 to 1, which the loop scales
   to 0 to 100.

3. Fill in `lab/loop/settings.example.env` in a copy outside the repository, set `LOOP_PROFILE=CLUSTER`, and load it:

   ```bash
   set -a; source /path/to/loop.env; set +a
   ```

4. Make the agents' clone and the loop folders, and give the agents the practice questions:

   ```bash
   git clone "$PWD" "$LOOP_AGENT_CLONE"
   mkdir -p "$LOOP_ROOT"/{requests,visible/results,state,control,slots}
   python3 -I lab/loop/make_visible_questions.py /path/to/finance-agent-v2/data/public.csv "$LOOP_ROOT/visible/questions.csv"
   ```

   The agents' instructions point them to `/visible/questions.csv`. Don't copy `public.csv` there instead: its
   `Rubric` column holds the grading checklists, which the agents must never see. The script keeps only the question
   id (`q00` to `q26`), the question type and the text.

   Run the helper from this checkout, which is the trusted one (`LOOP_TRUSTED`).

5. Build the name list the candidate check refuses, from the practice questions, and read it:

   ```bash
   OPENAI_API_KEY=... python3 -I lab/loop/v2/build_names.py /path/to/question_names.txt /path/to/finance-agent-v2/data/public.csv
   ```

   Set `LOOP_NAMES_FILE` to that file.

6. Set the starting bar from graded tries of the starting harness, here the run from step 1. The rule needs all 27
   questions; the study used 12 tries per question, from several runs (pass every run's `graded.jsonl`). This writes
   `state/best.json` and stores the tries in `state/candidates/start.json`, where the rule pools the bar's tries.

   ```bash
   python3 -I lab/loop/loop_state.py baseline "$LOOP_ROOT/state" "$(./lab.sh rundir CLUSTER smoke)/qwen3.5-9b/graded.jsonl"
   ```

7. Hold a GPU pair, and start the helper so that it runs passes on that pair:

   ```bash
   sbatch --export=ALL,SLOTS=$LOOP_ROOT/slots $SLURM_QUEUE_ARGS --gres=gpu:2 --cpus-per-task=64 --mem=128G \
     --time=12:00:00 --no-requeue -o "$LOOP_ROOT/slots/holder-%j.out" lab/jobs/b200_holder.sbatch
   LOOP_TAKE=any LOOP_CLUSTER=b200held LOOP_EVALUATE=evaluate.sh lab/loop/score_daemon.sh "$LOOP_AGENT_CLONE" &
   ```

   `SLURM_QUEUE_ARGS` comes from your profile: load it first with
   `set -a; source lab/clusters/CLUSTER.env; set +a`, or paste its value.

8. In the agents' clone, change something under `harness/`, commit it, and request a screen:

   ```bash
   cd "$LOOP_AGENT_CLONE"
   git commit -am "Harness: ..."
   LOOP_REQUESTS=$LOOP_ROOT/requests LOOP_RESULTS=$LOOP_ROOT/visible/results bash lab/loop/request_score.sh screen
   ```

   The script waits and prints the helper's log and the metrics line. Undecided changes continue with more tries in
   the same request; a keep is followed by three fresh tries of the new bar. Transcripts and per-question scores are
   in `$LOOP_ROOT/visible/<run>/`, and the bookkeeping in `$LOOP_ROOT/state/`.

To stop, create `$LOOP_ROOT/slots/stop` and end the helper.

To run the agents instead of step 8, with the loop settings loaded:

```bash
# Build their image as a CPU job (the profile must set CPU_SBATCH_ARGS), then set LAB_AGENT_IMAGE to its path.
lab/loop/container/build.sh /path/to/images/lab-agent-1.sqsh CLUSTER
# Folders the container jobs mount or log to, besides those from step 4.
mkdir -p "$LOOP_ROOT_B"/{state,control} "$LOOP_AGENT_HOME" "$LOOP_AGENT_HOME_B"
# Their instructions, and agent B's request script, in the agents' clone.
mkdir -p "$LOOP_AGENT_CLONE/.the_lab/bin"
cp lab/loop/PROMPT.md "$LOOP_AGENT_CLONE/.the_lab/PROMPT.md"
cat lab/loop/PROMPT.b.header.md lab/loop/PROMPT.md > "$LOOP_AGENT_CLONE/.the_lab/PROMPT.b.md"
cp lab/loop/request_score_b200.sh "$LOOP_AGENT_CLONE/.the_lab/bin/request_score_b200"
# One spend watchdog per agent.
lab/loop/watchdog.sh &
LOOP_ROOT=$LOOP_ROOT_B LOOP_AGENT_HOME=$LOOP_AGENT_HOME_B lab/loop/watchdog.sh &
# Agent A's container, which also runs the lab server, then agent B's once agent A's job is running.
set -a; source lab/clusters/CLUSTER.env; set +a
sbatch --export=NONE $CPU_SBATCH_ARGS -o "$LOOP_ROOT/state/agent-%j.out" lab/loop/container/agent.sbatch /path/to/loop.env
sbatch --export=NONE $CPU_SBATCH_ARGS -o "$LOOP_ROOT_B/state/agent-b-%j.out" lab/loop/container/agent-b.sbatch /path/to/loop.env
```

Agent B's requests carry `"gpu": "b200"`. In the study, agent A's passes ran on two remote GPUs (a helper with
`LOOP_V1_PROFILES` set) and agent B's on the held pair (a second helper with `LOOP_TAKE=b200`); the single helper of
step 7 (`LOOP_TAKE=any`) takes both agents' requests.

## Run protocol v2

Protocol v2 needs the four development benchmarks, which you provide under `BENCH_DIR` (set in the cluster profile):

```text
BENCH_DIR/
  splits.json                          {benchmark: {"analysis": [ids], "evaluation": [ids]}}
  fa2_27.txt                           27 lines, one per practice question (only its line count is read)
  grade_bench_subset.sh                grades FinanceBench: grade_bench_subset.sh financebench RUN_DIR 1
  financebench/questions.jsonl         the full question file; make_halves.py adds questions_{analysis,eval}.jsonl
  finsearchcomp/questions.jsonl, grade.py
  findeepresearch/questions.jsonl, grade.py
  finretrieval/questions.jsonl, reference.jsonl, grade.py     halves go to finretrieval-{analysis,eval}/
```

Each question file has one JSON object per line with `id` (or `question_id`) and `question`. Each grader reads a run
folder and writes one row per try, which `lab/loop/v2/scores.py` reads:

| Benchmark | Grader call | Output file and fields |
|---|---|---|
| FinSearchComp | `BENCH_PY grade.py RUN_DIR` | `finsearchcomp_graded.jsonl`: `question_id`, `score` (0 or 1) |
| FinRetrieval | `BENCH_PY grade.py RUN_DIR --bench-dir HALF_DIR` | `finretrieval_graded.jsonl`: `question_id`, `score` |
| FinanceBench | `grade_bench_subset.sh financebench RUN_DIR 1` | `graded.jsonl`: `financebench_id`, `reward` (0 or 1) |
| FinDeepResearch | `BENCH_PY grade.py RUN_DIR` | `findeepresearch_graded.jsonl`: `question_id`, `details.items[]` with `no`, `weight`, `weighted_mark`, `method` |

To prepare and start protocol v2:

1. Split each benchmark once, before any results, and keep the split fixed:

   ```bash
   python3 -I lab/loop/v2/make_split.py "$BENCH_DIR" SEED > "$BENCH_DIR/splits.json"
   python3 -I lab/loop/v2/make_halves.py "$BENCH_DIR/splits.json" "$BENCH_DIR"
   ```

2. Build the analysis halves' name list with `lab/loop/v2/build_names.py` (pass the four analysis-half files), read
   it, and add it to `LOOP_NAMES_FILE`.
3. Optionally, give the agents your own starting material through `seed_visible.sh`: earlier graded runs on the
   analysis halves (`SEED_BASELINES`) and notes (`SEED_AUDIT`). The study gave its agents the starting and the frozen
   harness's tries on the analysis halves and an audit of conventions in the harness; that audit is not published.
4. Measure the starting bar and follow the start-up steps in [`lab/loop/v2/README.md`](lab/loop/v2/README.md).

## Citation

If you use this work, please cite the write-up ([`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository"
button gives the same in APA and BibTeX):

```bibtex
@misc{jain2026financeautoresearch,
  author       = {Jain, Devina},
  title        = {How {AI} Agents Made an Open Model a Better Finance Researcher},
  howpublished = {Finance Autoresearch at Lambda},
  year         = {2026},
  month        = nov,
  url          = {https://lambdalabsml.github.io/finance-autoresearch/},
  note         = {Code: https://github.com/LambdaLabsML/finance-autoresearch}
}
```

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Copyright 2026 Lambda, Inc. FinanceHarness, which
the loop improves and which you place in `harness/`, is by Yijia Xiao and is also licensed under Apache 2.0.
