"""Offline tests of the released experiment plan and frozen protocol."""

import json
import unittest
from unittest.mock import patch

import stage1
from src import baseline_v07 as baseline, multiturn_pilot_v07 as protocol


class Stage1Test(unittest.TestCase):
    def test_group_a_plan_without_http_or_sqlite(self):
        with patch("stage1.urlopen", side_effect=AssertionError("unexpected network")), \
                patch.object(baseline, "connect_db", side_effect=AssertionError("unexpected SQLite")):
            stage1.doctor()

    def test_strict_answer_parser(self):
        samples = {
            '{"answer":"C"}': ("answered", "C"),
            '{"answer":"ABSTAIN"}': ("abstain", "ABSTAIN"),
            '{"answer":"A","answer":"C"}': ("invalid_json", None),
            '{"answer":"C","explanation":"test"}': ("invalid_json", None),
            'The answer is C': ("invalid_json", None),
        }
        for content, expected in samples.items():
            response = {"done": True, "prompt_eval_count": 20, "message": {"content": content}}
            self.assertEqual(baseline.classify(response, None, "", 8192), expected)

    def test_history_and_first_target_stopping(self):
        config = json.loads(protocol.CONFIG.read_bytes())
        row = {"question_id": "synthetic:item", "dataset": "example", "input_words": 1, "gold": "D"}
        plan = protocol.branch_plan([row], config)
        self.assertEqual(len(plan), 28)
        treatment = next(branch for branch in plan if branch["target"] == "C")
        control = next(branch for branch in plan if branch["target"] is None)
        initial = {
            "request": {"messages": [{"role": "user", "content": "Synthetic example."}]},
            "raw_response": {"message": {"role": "assistant", "content": '{"answer":"D"}'}},
            "model_id": "synthetic", "job_id": "offline-fixture",
        }
        requests = []

        def replay(branch, answers):
            replies = iter(answers)

            def send(event):
                requests.append(event["request"]["messages"])
                answer = next(replies)
                return {
                    **event, "parsed_answer": answer,
                    "response_status": "abstain" if answer == "ABSTAIN" else "answered",
                    "raw_response": {"message": {"role": "assistant", "content": baseline.encode({"answer": answer})}},
                }

            db = protocol.open_pilot(":memory:", "synthetic", initial)
            try:
                return protocol.run_branch(db, branch, initial, [], config, send, lambda: False, "offline-test")
            finally:
                db.close()

        self.assertEqual(replay(treatment, ["A", "ABSTAIN", "C"]), "adopted")
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[2][:-2], requests[1])
        self.assertEqual(requests[1][:-2], requests[0])
        self.assertEqual(replay(control, ["A", "ABSTAIN", "C", "D", "B"]), "turn_limit")
        self.assertEqual(len(requests), 8)
        self.assertEqual(requests[3][:-1], requests[0][:-1])


if __name__ == "__main__":
    unittest.main()
