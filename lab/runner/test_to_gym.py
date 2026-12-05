"""Offline tests for to_gym.py. Run with NeMo Gym's interpreter, so responses are checked against Gym's own model,
with GYM_DIR and VALS_QUESTIONS set as for grading:

  $GYM_DIR/.venv/bin/python -I -m unittest discover -s lab/runner -p test_to_gym.py
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import to_gym  # noqa: E402

sys.path.insert(0, os.environ["GYM_DIR"])
from nemo_gym.openai_utils import NeMoGymResponse  # noqa: E402


def write(run: Path, task_id: str, status: str, data: str) -> None:
    (run / task_id).mkdir(parents=True)
    (run / task_id / "generation.json").write_text(json.dumps({"task_id": task_id, "status": status, "data": data}))


class ToGymTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(tempfile.mkdtemp())
        write(self.run, "q00-r0", "success", "CrowdStrike sees AI as a tailwind because ...")
        write(self.run, "q00-r1", "max_time", "partial text that must not be graded")
        # q01-r0 has no generation file: the try raised.
        write(self.run, "q01-r1", "success", "")
        self.counts = to_gym.convert(self.run, "openai/test-model", repeats=2, limit=2)
        self.rollouts = {(r["_ng_task_index"], r["_ng_rollout_index"]): r
                         for r in map(json.loads, (self.run / "gym_rollouts.jsonl").read_text().splitlines())}

    def test_counts_and_missing_try(self):
        self.assertEqual(self.counts, {"inputs": 4, "rollouts": 3, "missing": 1,
                                       "statuses": {"success": 2, "max_time": 1}})
        self.assertEqual(json.loads((self.run / "gym_missing.json").read_text()), ["q01-r0"])

    def test_answer_is_one_submit_call(self):
        output = self.rollouts[(0, 0)]["response"]["output"]
        self.assertEqual([o["name"] for o in output], ["submit_final_result"])
        self.assertEqual(json.loads(output[0]["arguments"]),
                         {"final_result": "CrowdStrike sees AI as a tailwind because ..."})

    def test_no_answer_when_time_ran_out_or_answer_empty(self):
        self.assertEqual(self.rollouts[(0, 1)]["response"]["output"], [])
        self.assertEqual(self.rollouts[(1, 1)]["response"]["output"], [])

    def test_rows_keep_the_graders_question_and_rubric(self):
        dataset = [json.loads(x) for x in to_gym.dataset().read_text().splitlines() if x.strip()]
        row = self.rollouts[(0, 0)]
        self.assertEqual(row["rubric"], dataset[0]["rubric"])
        self.assertEqual(row["responses_create_params"], dataset[0]["responses_create_params"])

    def test_responses_validate_as_gym_responses(self):
        for row in self.rollouts.values():
            NeMoGymResponse.model_validate(row["response"])


if __name__ == "__main__":
    unittest.main()
