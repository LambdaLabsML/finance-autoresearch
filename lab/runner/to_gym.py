"""Turn a run's answers into NeMo Gym rollouts, so NVIDIA's grader can score them with `gym eval reverify`.

  $GYM_DIR/.venv/bin/python -I to_gym.py RUN_DIR MODEL REPEATS [LIMIT]

Reads RUN_DIR/q<question>-r<repeat>/generation.json and writes RUN_DIR/gym_inputs.jsonl and
RUN_DIR/gym_rollouts.jsonl. Each rollout's response holds one submit_final_result call carrying the final
answer, which is all the grader reads (`verify` in NeMo Gym's finance_agent_v2 resources server).
A try that ended without an answer (time limit, or no submission) gets an empty response and scores 0,
as in Vals' harness. A try that raised has no generation file; it is left out and listed in
RUN_DIR/gym_missing.json, so an infrastructure failure is never scored as a wrong answer.

Environment: GYM_DIR, a NeMo Gym checkout whose finance_agent_v2 dataset has been prepared
(`gym eval prepare --benchmark finance_agent_v2`); VALS_QUESTIONS, Vals' data/public.csv.
"""
import csv
import json
import os
import sys
from pathlib import Path

AGENT = "finance_agent_v2_benchmark_agent"  # the benchmark's agent name in NVIDIA's config


def dataset() -> Path:
    return Path(os.environ["GYM_DIR"]) / "benchmarks/finance_agent_v2/data/vals_v2_public_27q.jsonl"


def response(model: str, task_id: str, answer: str) -> dict:
    """A minimal Responses-API response: one submit_final_result call, or no output when there is no answer."""
    output = []
    if answer:
        call = f"vals-{task_id}"
        output = [{"type": "function_call", "name": "submit_final_result", "call_id": call, "id": call,
                   "status": "completed", "arguments": json.dumps({"final_result": answer})}]
    return {"id": f"vals-{task_id}", "created_at": 0.0, "model": model, "object": "response", "output": output,
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "metadata": {"source": "vals-finance-agent-v2"}}


def convert(run: Path, model: str, repeats: int, limit: int = 0) -> dict:
    rows = [json.loads(line) for line in dataset().read_text().splitlines() if line.strip()]
    with open(os.environ["VALS_QUESTIONS"], newline="") as f:
        vals_order = [r["Question"] for r in csv.DictReader(f)]
    # The runners index questions by their order in public.csv; the grader's rows must be the same questions.
    assert [r["question"] for r in rows] == vals_order, "dataset and public.csv list different questions"
    inputs, rollouts, missing, statuses = [], [], [], {}
    for i, row in enumerate(rows[: limit or None]):
        for r in range(repeats):
            task_id = f"q{i:02d}-r{r}"
            entry = row | {"task_source": AGENT, "_ng_task_index": i, "_ng_rollout_index": r, "agent_ref": {"name": AGENT}}
            inputs.append(entry)
            path = run / task_id / "generation.json"
            if not path.exists():
                missing.append(task_id)
                continue
            generation = json.loads(path.read_text())
            status = generation["status"]
            statuses[status] = statuses.get(status, 0) + 1
            answer = generation["data"] if status == "success" else ""
            rollouts.append(entry | {"response": response(model, task_id, answer), "vals_status": status})
    (run / "gym_inputs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in inputs))
    (run / "gym_rollouts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rollouts))
    (run / "gym_missing.json").write_text(json.dumps(missing, indent=1) + "\n")
    return {"inputs": len(inputs), "rollouts": len(rollouts), "missing": len(missing), "statuses": statuses}


if __name__ == "__main__":
    run, model, repeats = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    print(json.dumps(convert(run, model, repeats, int(sys.argv[4]) if len(sys.argv) > 4 else 0)))
