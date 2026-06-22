import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from local_coding_agent_runner.cli import main


class FakeStart:
    ok = True
    message = "ready"


class FakeLMStudioBackend:
    port = 1234
    base_url = "http://127.0.0.1:1234"
    default_model = "lm-model"
    default_context = 32768
    used = False
    stop_called = 0
    stop_outcome = "stopped"

    def __init__(self):
        type(self).used = True

    def status(self):
        return SimpleNamespace(running=False, healthy=False)

    def model_loaded(self, model):
        return False

    def start(self, timeout_s=60.0):
        return FakeStart()

    def stop(self):
        type(self).stop_called += 1
        return type(self).stop_outcome


class FakeLiteLLMBackend:
    base_url = "http://127.0.0.1:4000"
    used = False

    def __init__(self):
        type(self).used = True

    def status(self):
        return SimpleNamespace(running=True, healthy=True)

    def start(self, timeout_s=60.0):
        return FakeStart()


class FakeRapidMLXBackend:
    used = False
    stop_called = 0
    stop_outcome = "not running"

    def __init__(self):
        type(self).used = True

    def status(self):
        return SimpleNamespace(running=False, healthy=False, pid=None)

    def stop(self):
        type(self).stop_called += 1
        return type(self).stop_outcome


class CliTests(unittest.TestCase):
    def test_help_uses_legacy_shape(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["help"])
        text = stdout.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("local-agent ", text)
        self.assertIn("local-agent up [alias]", text)
        self.assertIn("local-agent down [--all]", text)
        self.assertIn("Experiment commands (secondary):", text)
        self.assertIn("alias lca=local-agent", text)
        self.assertIn("--backend litellm|lmstudio", text)
        self.assertIn("LLM_CODEX_BACKEND", text)
        self.assertIn("default: litellm", text)

    def test_unknown_command_prints_legacy_help(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["bogus"])
        self.assertEqual(code, 2)
        self.assertIn("unknown subcommand: bogus", stderr.getvalue())
        self.assertIn("local-agent up [alias]", stdout.getvalue())

    def test_codex_defaults_to_litellm_backend(self):
        FakeLMStudioBackend.used = False
        FakeLiteLLMBackend.used = False
        calls = []
        stdout = io.StringIO()
        with patch.dict(os.environ, {"LITELLM_API_KEY": "test-key"}, clear=True):
            with patch("local_coding_agent_runner.cli.command_exists", return_value=True):
                with patch("local_coding_agent_runner.cli.LMStudioBackend", FakeLMStudioBackend):
                    with patch("local_coding_agent_runner.cli.LiteLLMBackend", FakeLiteLLMBackend):
                        with patch("local_coding_agent_runner.cli.subprocess.call", side_effect=lambda args, env=None: calls.append((args, env)) or 0):
                            with redirect_stdout(stdout):
                                code = main(["codex", "exec", "hello"])
        self.assertEqual(code, 0)
        self.assertFalse(FakeLMStudioBackend.used)
        self.assertTrue(FakeLiteLLMBackend.used)
        self.assertEqual(calls[0][0], ["codex", "-p", "litellm", "exec", "hello"])
        self.assertEqual(calls[0][1]["OPENAI_API_KEY"], "test-key")
        self.assertIn("LiteLLM endpoint ready", stdout.getvalue())

    def test_codex_can_route_to_lmstudio_backend_explicitly(self):
        FakeLMStudioBackend.used = False
        FakeLiteLLMBackend.used = False
        calls = []
        stdout = io.StringIO()
        with patch("local_coding_agent_runner.cli.command_exists", return_value=True):
            with patch("local_coding_agent_runner.cli.LMStudioBackend", FakeLMStudioBackend):
                with patch("local_coding_agent_runner.cli.LiteLLMBackend", FakeLiteLLMBackend):
                    with patch("local_coding_agent_runner.cli.subprocess.call", side_effect=lambda args, env=None: calls.append((args, env)) or 0):
                        with redirect_stdout(stdout):
                            code = main(["codex", "--backend", "lmstudio", "exec", "hello"])
        self.assertEqual(code, 0)
        self.assertTrue(FakeLMStudioBackend.used)
        self.assertFalse(FakeLiteLLMBackend.used)
        self.assertEqual(calls[0][0], ["codex", "-p", "lmstudio", "exec", "hello"])
        self.assertIn("LMSTUDIO_API_KEY", calls[0][1])
        self.assertIn("profile 'lmstudio'", stdout.getvalue())

    def test_codex_can_route_to_litellm_backend(self):
        FakeLMStudioBackend.used = False
        FakeLiteLLMBackend.used = False
        calls = []
        stdout = io.StringIO()
        with patch.dict(os.environ, {"LITELLM_API_KEY": "test-key"}, clear=False):
            with patch("local_coding_agent_runner.cli.command_exists", return_value=True):
                with patch("local_coding_agent_runner.cli.LMStudioBackend", FakeLMStudioBackend):
                    with patch("local_coding_agent_runner.cli.LiteLLMBackend", FakeLiteLLMBackend):
                        with patch("local_coding_agent_runner.cli.subprocess.call", side_effect=lambda args, env=None: calls.append((args, env)) or 0):
                            with redirect_stdout(stdout):
                                code = main(["codex", "--backend", "litellm", "--profile", "local-mql", "exec", "hello"])
        self.assertEqual(code, 0)
        self.assertFalse(FakeLMStudioBackend.used)
        self.assertTrue(FakeLiteLLMBackend.used)
        self.assertEqual(calls[0][0], ["codex", "-p", "local-mql", "exec", "hello"])
        self.assertEqual(calls[0][1]["OPENAI_API_KEY"], "test-key")
        self.assertEqual(calls[0][1]["LITELLM_API_KEY"], "test-key")
        self.assertIn("LiteLLM endpoint ready", stdout.getvalue())

    def test_codex_litellm_missing_proxy_fails_fast_with_setup_hint(self):
        class MissingLiteLLMBackend(FakeLiteLLMBackend):
            default_model = "qwen3-coder-30b"

            def status(self):
                return SimpleNamespace(running=False, healthy=False)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.dict(os.environ, {}, clear=True):
            with patch("local_coding_agent_runner.cli.command_exists", side_effect=lambda name: name == "codex"):
                with patch("local_coding_agent_runner.cli.LiteLLMBackend", MissingLiteLLMBackend):
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        code = main(["codex", "exec", "hello"])
        self.assertEqual(code, 1)
        self.assertIn("LiteLLM endpoint is not ready", stderr.getvalue())
        self.assertIn("uv tool install 'litellm[proxy]'", stderr.getvalue())
        self.assertIn("--backend lmstudio", stderr.getvalue())

    def test_codex_help_has_no_backend_side_effects(self):
        FakeLMStudioBackend.used = False
        calls = []
        stdout = io.StringIO()
        with patch("local_coding_agent_runner.cli.command_exists", return_value=True):
            with patch("local_coding_agent_runner.cli.LMStudioBackend", FakeLMStudioBackend):
                with patch("local_coding_agent_runner.cli.subprocess.call", side_effect=lambda args, env=None: calls.append((args, env)) or 0):
                    with redirect_stdout(stdout):
                        code = main(["codex", "--help"])
        self.assertEqual(code, 0)
        self.assertFalse(FakeLMStudioBackend.used)
        self.assertEqual(calls[0][0], ["codex", "--help"])

    def test_claude_help_has_no_backend_side_effects(self):
        FakeRapidMLXBackend.used = False
        calls = []
        stdout = io.StringIO()
        with patch("local_coding_agent_runner.cli.command_exists", return_value=True):
            with patch("local_coding_agent_runner.cli.RapidMLXBackend", FakeRapidMLXBackend):
                with patch("local_coding_agent_runner.cli.subprocess.call", side_effect=lambda args, env=None: calls.append((args, env)) or 0):
                    with redirect_stdout(stdout):
                        code = main(["claude", "--help"])
        self.assertEqual(code, 0)
        self.assertFalse(FakeRapidMLXBackend.used)
        self.assertEqual(calls[0][0], ["claude", "--help"])

    def test_down_all_flag_stops_rapid_and_lmstudio(self):
        FakeRapidMLXBackend.used = False
        FakeRapidMLXBackend.stop_called = 0
        FakeRapidMLXBackend.stop_outcome = "not running"
        FakeLMStudioBackend.used = False
        FakeLMStudioBackend.stop_called = 0
        FakeLMStudioBackend.stop_outcome = "stopped"
        stdout = io.StringIO()

        with patch("local_coding_agent_runner.cli.RapidMLXBackend", FakeRapidMLXBackend):
            with patch("local_coding_agent_runner.cli.LMStudioBackend", FakeLMStudioBackend):
                with redirect_stdout(stdout):
                    code = main(["down", "--all"])

        self.assertEqual(code, 0)
        self.assertTrue(FakeRapidMLXBackend.used)
        self.assertTrue(FakeLMStudioBackend.used)
        self.assertEqual(FakeRapidMLXBackend.stop_called, 1)
        self.assertEqual(FakeLMStudioBackend.stop_called, 1)
        self.assertIn("not running", stdout.getvalue())
        self.assertIn("-> stopped lmstudio", stdout.getvalue())

    def test_bench_run_returns_failure_for_empty_measurements(self):
        stdout = io.StringIO()
        with patch("local_coding_agent_runner.cli.load_benchmark_suite", return_value=object()):
            with patch("local_coding_agent_runner.cli.run_suite", return_value=[{"type": "metadata"}]):
                with redirect_stdout(stdout):
                    code = main(["bench", "run", "--config", "suite.json"])
        self.assertEqual(code, 1)
        self.assertIn("0/0 measurements ok", stdout.getvalue())

    def test_bench_tasks_returns_failure_for_failed_task_record(self):
        stdout = io.StringIO()

        def fake_run_task_suite(suite, out_dir):
            path = out_dir / "tasks.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"type":"agent_task","ok":false}\n', encoding="utf-8")
            return path

        with patch("local_coding_agent_runner.cli.load_agent_task_suite", return_value=object()):
            with patch("local_coding_agent_runner.cli.run_task_suite", side_effect=fake_run_task_suite):
                with redirect_stdout(stdout):
                    code = main(["bench", "tasks", "--config", "tasks.json", "--out-dir", "/private/tmp/local-agent-cli-test"])
        self.assertEqual(code, 1)
        self.assertIn("0/1 tasks ok", stdout.getvalue())

    def test_bench_swebench_returns_failure_for_failed_evaluator_record(self):
        stdout = io.StringIO()

        def fake_run_swebench_evaluation(**kwargs):
            path = kwargs["out_dir"] / "swebench.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"type":"swebench_evaluation","ok":false}\n', encoding="utf-8")
            return path

        with patch("local_coding_agent_runner.cli.validate_predictions", return_value=[]):
            with patch("local_coding_agent_runner.cli.run_swebench_evaluation", side_effect=fake_run_swebench_evaluation):
                with redirect_stdout(stdout):
                    code = main(
                        [
                            "bench",
                            "swebench",
                            "--predictions",
                            "predictions.jsonl",
                            "--out-dir",
                            "/private/tmp/local-agent-cli-test",
                        ]
                    )
        self.assertEqual(code, 1)
        self.assertIn("0/1 evaluator runs ok", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
