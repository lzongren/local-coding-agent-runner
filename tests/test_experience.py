import unittest

from local_coding_agent_runner.experience import annotate_record, assess_record, axis_status


class ExperienceTests(unittest.TestCase):
    def test_fast_measurement_is_supporting_signal(self):
        result = assess_record(
            {
                "type": "measurement",
                "ok": True,
                "status": 200,
                "ttft_s": 0.2,
                "total_s": 2.0,
                "tokens_per_second": 32.0,
                "event_count": 4,
            }
        )
        self.assertEqual(result["verdict"], "supporting signal")
        self.assertEqual(result["scope"], "api_backend_probe")
        self.assertEqual(result["evidence_axes"]["inference_efficiency"]["status"], "strong")
        self.assertNotIn("score", result)
        self.assertNotIn("label", result)

    def test_old_rubric_is_recomputed(self):
        record = annotate_record(
            {
                "type": "measurement",
                "ok": True,
                "status": 200,
                "ttft_s": 0.2,
                "total_s": 2.0,
                "tokens_per_second": 32.0,
                "developer_experience": {
                    "rubric": "local-coding-agent-runner/developer-experience-v1",
                    "label": "fabulous",
                    "score": 100,
                },
            }
        )
        self.assertEqual(record["developer_experience"]["verdict"], "supporting signal")
        self.assertEqual(record["developer_experience"]["rubric"], "local-coding-agent-runner/developer-usability-v3")
        self.assertEqual(axis_status(record, "inference_efficiency"), "strong")

    def test_failed_agent_task_is_not_viable(self):
        record = annotate_record(
            {
                "type": "agent_task",
                "ok": False,
                "agent_returncode": 1,
                "agent_stderr": "crashed",
                "tests": [{"returncode": 1}],
            }
        )
        self.assertEqual(record["developer_experience"]["verdict"], "not viable")
        self.assertEqual(record["task_efficacy"]["status"], "failed")
        self.assertEqual(record["agent_system_reliability"]["status"], "failed")

    def test_verified_fast_agent_task_is_practical(self):
        result = assess_record(
            {
                "type": "agent_task",
                "ok": True,
                "agent_returncode": 0,
                "duration_s": 90.0,
                "changed_files": ["app.py"],
                "tests": [{"returncode": 0}],
                "backend_request_metrics": {"request_count": 2, "request_shapes": [{"tools": 20}]},
            }
        )
        self.assertEqual(result["verdict"], "practical")
        self.assertEqual(result["evidence_axes"]["efficacy"]["status"], "resolved")
        self.assertEqual(result["evidence_axes"]["reliability"]["status"], "clean")

    def test_unverified_patch_is_experimental(self):
        result = assess_record(
            {
                "type": "agent_task",
                "ok": False,
                "agent_returncode": 0,
                "duration_s": 90.0,
                "changed_files": ["app.py"],
                "tests": [],
            }
        )
        self.assertEqual(result["verdict"], "experimental")
        self.assertEqual(result["evidence_axes"]["efficacy"]["status"], "unverified")

    def test_slow_first_agent_request_is_not_viable(self):
        result = assess_record(
            {
                "type": "agent_task",
                "ok": True,
                "agent_returncode": 0,
                "duration_s": 215.0,
                "changed_files": ["calculator.py"],
                "tests": [{"returncode": 0}],
                "backend_request_metrics": {
                    "first_request_total_s": 207.3,
                    "first_token_after_s": 203.6,
                    "max_prompt_tokens": 34679,
                    "request_count": 11,
                },
            }
        )
        self.assertEqual(result["scope"], "end_to_end_agent_task")
        self.assertEqual(result["verdict"], "not viable")
        self.assertEqual(result["evidence_axes"]["responsiveness"]["status"], "blocked")
        self.assertIn("first model request", " ".join(result["reasons"]))


if __name__ == "__main__":
    unittest.main()
