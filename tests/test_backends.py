import unittest
from types import SimpleNamespace
from unittest.mock import patch

from local_coding_agent_runner.backends import LMStudioBackend, LiteLLMBackend, RapidMLXBackend


class BackendTests(unittest.TestCase):
    def test_litellm_status_uses_openai_models_endpoint(self):
        calls = []

        def fake_get_json(url, timeout=5.0):
            calls.append((url, timeout))
            return SimpleNamespace(ok=True)

        with patch("local_coding_agent_runner.backends.get_json", side_effect=fake_get_json):
            status = LiteLLMBackend(base_url="http://127.0.0.1:4567").status()
        self.assertTrue(status.healthy)
        self.assertEqual(status.backend, "litellm")
        self.assertEqual(calls, [("http://127.0.0.1:4567/v1/models", 5.0)])

    def test_litellm_start_reports_readiness(self):
        with patch("local_coding_agent_runner.backends.get_json", return_value=SimpleNamespace(ok=True)):
            result = LiteLLMBackend(base_url="http://127.0.0.1:4567").start(model="qwen", timeout_s=1.0)
        self.assertTrue(result.ok)
        self.assertEqual(result.backend, "litellm")
        self.assertEqual(result.model, "qwen")

    def test_lmstudio_status_handles_missing_lms(self):
        with patch("local_coding_agent_runner.backends.command_exists", return_value=False):
            status = LMStudioBackend().status()
        self.assertFalse(status.running)
        self.assertFalse(status.healthy)
        self.assertIn("lms", status.message)

    def test_rapid_stop_can_stop_healthy_unmanaged_listener(self):
        backend = RapidMLXBackend(port=9999)
        backend.state.get_server = lambda name: None
        with patch.object(backend, "status", return_value=SimpleNamespace(running=True, healthy=True)):
            with patch("local_coding_agent_runner.backends.listening_pids", return_value=[123]):
                with patch("local_coding_agent_runner.backends.terminate_pid", return_value="stopped") as terminate:
                    outcome = backend.stop()
        self.assertEqual(outcome, "stopped")
        terminate.assert_called_once_with(123, 15.0)

    def test_rapid_stop_reports_unmanaged_running_without_pid(self):
        backend = RapidMLXBackend(port=9999)
        backend.state.get_server = lambda name: None
        with patch.object(backend, "status", return_value=SimpleNamespace(running=True, healthy=True)):
            with patch("local_coding_agent_runner.backends.listening_pids", return_value=[]):
                outcome = backend.stop()
        self.assertEqual(outcome, "unmanaged-running")


if __name__ == "__main__":
    unittest.main()
