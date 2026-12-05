"""Run FinanceHarness on the 27 Finance Agent v2 public questions, one process per try.

  $FH_PYTHON -I run_financeharness.py KIND MODEL OUT_DIR REPEATS CONCURRENCY [QUESTIONS]

KIND and MODEL are as in fh_one.py. QUESTIONS: omitted or 0 for all 27 (or all of QUESTIONS_JSONL), N for the first N, or a comma-separated
list of question numbers (e.g. 0,3,6). Each try runs in its own process, so one crash cannot stop the others.
FinanceHarness checks its 2-hour limit only between steps; a try still running 15 minutes past the limit is
stopped here and recorded as having run out of time, with no answer.
A try whose process fails without writing generation.json writes one line to OUT_DIR/errors.jsonl instead,
so it is never read as a scored answer. Tries that already have generation.json are skipped (resume).

Environment: FH_PYTHON, the interpreter with the public FinanceHarness installed, runs each try; FA2_KEYS is a
KEY=VALUE file holding OPENAI_API_KEY (gpt) and GEMINI_API_KEY (gemini). Key values are never printed.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
LIMIT_S = 2 * 60 * 60  # Vals' limit per question
GRACE_S = 15 * 60
VENDOR_KEY = {"gpt": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def read_env(path: Path) -> dict:
    """KEY=VALUE lines of a .env file (no python-dotenv needed)."""
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    return values


def question_count() -> int:
    """27 Finance Agent v2 questions, or as many as QUESTIONS_JSONL holds when it is set."""
    if os.environ.get("QUESTIONS_JSONL"):
        return sum(1 for line in open(os.environ["QUESTIONS_JSONL"]) if line.strip())
    return 27


def question_list(spec: str) -> list:
    """The question numbers a QUESTIONS argument names (see the module docstring)."""
    total = question_count()
    if "," in spec:
        numbers = [int(x) for x in spec.split(",")]
        assert all(0 <= n < total for n in numbers) and len(set(numbers)) == len(numbers), f"bad question list {spec}"
        return numbers
    return list(range(int(spec or 0) or total))


def environment(kind: str, keys: Path) -> dict:
    """Vals' limits in FinanceHarness's own settings, plus the vendor key from keys."""
    env = dict(os.environ, MAX_RUN_DURATION_S=str(LIMIT_S), MAX_LLM_CALL_PER_RUN="1000000")  # no step limit
    if kind in VENDOR_KEY:
        name = VENDOR_KEY[kind]
        env[name] = read_env(keys)[name]
    if kind == "local":
        assert env.get("LOCAL_BASE_URL"), "LOCAL_BASE_URL must point at the vLLM server"
    return env


async def main(kind: str, model: str, out: Path, repeats: int, concurrency: int, questions: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    python = os.environ["FH_PYTHON"]
    env = environment(kind, Path(os.environ["FA2_KEYS"]))
    todo = [(i, r) for i in questions for r in range(repeats)
            if not (out / f"q{i:02d}-r{r}" / "generation.json").exists()]
    print(f"{kind}/{model}: {len(todo)} tries to run", flush=True)
    semaphore = asyncio.Semaphore(concurrency)

    async def one(i: int, r: int) -> None:
        task_id = f"q{i:02d}-r{r}"
        (out / task_id).mkdir(exist_ok=True)
        async with semaphore:
            started = time.monotonic()
            with open(out / task_id / "fh.log", "w") as log:
                proc = await asyncio.create_subprocess_exec(
                    python, "-I", str(HERE / "fh_one.py"), kind, model, str(i), str(r), str(out),
                    env=env, stdout=log, stderr=log)
                try:
                    code = await asyncio.wait_for(proc.wait(), LIMIT_S + GRACE_S)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
                    (out / task_id / "generation.json").write_text(json.dumps(
                        {"task_id": task_id, "status": "max_time", "data": "", "model": model,
                         "termination": "killed_after_limit", "elapsed_s": time.monotonic() - started}))
                    print(f"{task_id}: stopped {GRACE_S // 60} min past the limit", flush=True)
                    return
            if not (out / task_id / "generation.json").exists():
                record = {"task_id": task_id, "exit_code": code, "seconds": time.monotonic() - started,
                          "log_tail": (out / task_id / "fh.log").read_text(errors="replace")[-3000:]}
                with open(out / "errors.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")
                print(f"{task_id}: failed, exit {code}", flush=True)

    await asyncio.gather(*(one(i, r) for i, r in todo))


if __name__ == "__main__":
    kind, model, out, repeats, concurrency = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    asyncio.run(main(kind, model, out, repeats, concurrency, question_list(sys.argv[6] if len(sys.argv) > 6 else "")))
