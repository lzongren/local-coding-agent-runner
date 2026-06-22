import json
import tempfile
import unittest
from pathlib import Path

from local_coding_agent_runner.visualize import load_result_files, write_html_report


class VisualizeTests(unittest.TestCase):
    def test_write_html_report_for_measurement_and_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "result.jsonl"
            result.write_text(
                "\n".join(
                    [
                        json.dumps({"type": "metadata", "suite": "suite", "description": "demo"}),
                        json.dumps(
                            {
                                "type": "measurement",
                                "run": "api",
                                "model": "qwen",
                                "prompt": "p",
                                "ok": True,
                                "status": 200,
                                "backend": "rapid-mlx",
                                "protocol": "anthropic_messages",
                                "repetition": 1,
                                "prompt_chars": 42,
                                "max_tokens": 64,
                                "load_s": 1.5,
                                "ttft_s": 0.1,
                                "total_s": 1.2,
                                "tokens_per_second": 10.0,
                                "event_count": 3,
                                "estimated_output_chars": 120,
                                "usage_output_tokens": 24,
                                "rss_before_bytes": 1048576,
                                "rss_after_bytes": 2097152,
                            }
                        ),
                        json.dumps(
                            {
                                "type": "agent_task",
                                "run": "agent",
                                "agent": "command",
                                "task": "fix",
                                "ok": False,
                                "agent_command": ["agent", "run"],
                                "agent_returncode": 1,
                                "agent_stdout": "hello",
                                "agent_stderr": "failed",
                                "tests": [{"returncode": 1}],
                                "changed_files": ["app.py"],
                                "git_status": " M app.py",
                                "git_diff_stat": "app.py | 1 +",
                                "backend_start": {"ok": True},
                                "backend_stop": {"message": "stopped"},
                                "backend_request_metrics": {
                                    "request_count": 1,
                                    "request_shapes": [{"model": "qwen", "tools": 32}],
                                    "requests": [{"prompt_tokens": 34841, "completion_tokens": 12}],
                                    "cache_fetches": [{"cached_tokens": 36341}],
                                    "first_token_after_s_values": [219.3],
                                    "raw_excerpt": "log line",
                                    "first_request_prompt_tokens": 34841,
                                    "max_prompt_tokens": 36466,
                                    "first_token_after_s": 219.3,
                                    "first_request_total_s": 223.36,
                                    "max_cached_tokens": 36341,
                                    "max_remaining_prefill_tokens": 34836,
                                    "aggregate_total_s": 307.84,
                                    "aggregate_output_tokens_per_second": 3.14,
                                },
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out = Path(tmp) / "report.html"
            write_html_report([result], out)
            html = out.read_text(encoding="utf-8")
            records = load_result_files([result])
        self.assertEqual(records[1]["suite"], "suite")
        self.assertIn("API Measurements", html)
        self.assertIn("Agent Tasks", html)
        self.assertIn("Agent Backend Metrics", html)
        self.assertIn("Agent Backend Request Details", html)
        self.assertIn("Agent Run Details", html)
        self.assertIn("Usability Verdict", html)
        self.assertIn("Evidence Axes", html)
        self.assertIn("Task Efficacy", html)
        self.assertIn("Agent Reliability", html)
        self.assertIn("supporting signal", html)
        self.assertIn("not viable", html)
        self.assertNotIn("Avg Score", html)
        self.assertIn("Prompt Chars", html)
        self.assertIn("Usage Out Tokens", html)
        self.assertIn("RSS Before MiB", html)
        self.assertIn("Operating Condition", html)
        self.assertIn("request_shapes", html)
        self.assertIn("agent_command", html)
        self.assertIn("git_diff_stat", html)
        self.assertIn("task_efficacy", html)
        self.assertIn("agent_system_reliability", html)
        self.assertIn("app.py", html)
        self.assertIn("34,841".replace(",", ""), html)
        self.assertIn("219.300", html)
        self.assertIn("developer_experience", records[1])


if __name__ == "__main__":
    unittest.main()
