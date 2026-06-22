import json
import glob
import tempfile
import unittest
from pathlib import Path

from local_coding_agent_runner.config import load_agent_task_suite, load_benchmark_suite


class ConfigTests(unittest.TestCase):
    def test_load_benchmark_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "demo",
                        "description": "test",
                        "operating_condition": "controlled-idle",
                        "hardware": {"machine": "test"},
                        "runs": [
                            {
                                "name": "run",
                                "backend": "rapid-mlx",
                                "protocol": "anthropic_messages",
                                "model": "qwen",
                                "repetitions": 2,
                                "prompts": [{"name": "p", "prompt": "hello", "max_tokens": 8}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            suite = load_benchmark_suite(path)
        self.assertEqual(suite.suite, "demo")
        self.assertEqual(suite.operating_condition, "controlled-idle")
        self.assertEqual(suite.runs[0].repetitions, 2)
        self.assertEqual(suite.runs[0].prompts[0].max_tokens, 8)

    def test_load_agent_task_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "tasks",
                        "description": "test",
                        "operating_condition": "developer-realistic",
                        "runs": [
                            {
                                "name": "claude-qwen",
                                "agent": "claude_code",
                                "backend": "rapid-mlx",
                                "model": "qwen",
                                "operating_condition": "controlled-idle",
                                "args": ["--flag"],
                            }
                        ],
                        "tasks": [
                            {
                                "name": "task",
                                "repo": "/tmp/repo",
                                "prompt": "do it",
                                "command": ["echo", "{prompt}"],
                                "tests": [["true"]],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            suite = load_agent_task_suite(path)
        self.assertEqual(suite.runs[0].agent, "claude_code")
        self.assertEqual(suite.runs[0].backend, "rapid-mlx")
        self.assertEqual(suite.operating_condition, "developer-realistic")
        self.assertEqual(suite.runs[0].operating_condition, "controlled-idle")
        self.assertEqual(suite.runs[0].args, ["--flag"])
        self.assertEqual(suite.tasks[0].tests, [["true"]])

    def test_litellm_codex_profile_defaults_to_backend_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "tasks",
                        "tasks": [{"name": "task", "repo": "/tmp/repo", "prompt": "do it"}],
                        "runs": [
                            {
                                "name": "codex-litellm",
                                "agent": "codex_cli",
                                "backend": "litellm",
                                "model": "qwen",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            suite = load_agent_task_suite(path)
        self.assertEqual(suite.runs[0].profile, "litellm")

    def test_rejects_unsupported_agent_backend_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "tasks",
                        "tasks": [{"name": "task", "repo": "/tmp/repo", "prompt": "do it"}],
                        "runs": [{"name": "bad", "agent": "claude_code", "backend": "lmstudio"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not supported by agent"):
                load_agent_task_suite(path)

    def test_rejects_command_suite_without_any_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "tasks",
                        "tasks": [{"name": "task", "repo": "/tmp/repo", "prompt": "do it"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "command is required"):
                load_agent_task_suite(path)

    def test_rejects_unsupported_experiment_backend_protocol_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "demo",
                        "runs": [
                            {
                                "name": "bad",
                                "backend": "rapid-mlx",
                                "protocol": "openai_chat",
                                "model": "qwen",
                                "prompts": [{"name": "p", "prompt": "hi"}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "protocol openai_chat"):
                load_benchmark_suite(path)

    def test_rejects_empty_benchmark_prompt_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(
                json.dumps(
                    {
                        "suite": "demo",
                        "runs": [
                            {
                                "name": "empty",
                                "backend": "rapid-mlx",
                                "protocol": "anthropic_messages",
                                "model": "qwen",
                                "prompts": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "at least one prompt"):
                load_benchmark_suite(path)

    def test_rejects_empty_agent_task_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.json"
            path.write_text(json.dumps({"suite": "tasks", "tasks": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one task"):
                load_agent_task_suite(path)

    def test_repository_configs_are_loadable_and_validated(self):
        root = Path(__file__).resolve().parents[1]
        for raw_path in glob.glob(str(root / "configs" / "*.json")):
            path = Path(raw_path)
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
            if "prompts" in json.dumps(data.get("runs", [])):
                suite = load_benchmark_suite(path)
                self.assertIn(suite.operating_condition, {"controlled-idle", "developer-realistic", "unspecified"})
            else:
                suite = load_agent_task_suite(path)
                self.assertIn(suite.operating_condition, {"controlled-idle", "developer-realistic", "unspecified"})


if __name__ == "__main__":
    unittest.main()
