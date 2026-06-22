import unittest
from pathlib import Path
from unittest.mock import patch

from local_coding_agent_runner.agent_tasks import _agent_command, _parse_rapid_mlx_log
from local_coding_agent_runner.config import AgentRun, AgentTask


class AgentMetricsTests(unittest.TestCase):
    def test_parse_rapid_mlx_agent_request_metrics(self):
        metrics = _parse_rapid_mlx_log(
            "\n".join(
                [
                    "INFO:vllm_mlx.routes.anthropic:[REQUEST] POST /v1/messages (anthropic) stream=True model='qwen3-coder-30b' max_tokens=32000 msgs=3 total_chars=16454 system_chars=3 tools=35",
                    "INFO:vllm_mlx.scheduler:[cache_fetch] request=03ef17af-c06 HIT prompt_tokens=34755 cached=34708 remaining=47 time=0.003s",
                    "INFO:vllm_mlx.engine_core:[stream_outputs] 03ef17af-c06 first token after 1.2s",
                    "INFO:vllm_mlx.routes.anthropic:Anthropic messages (stream): prompt=34755 + completion=58 tokens in 4.74s (12.2 tok/s)",
                ]
            )
        )
        self.assertEqual(metrics["request_count"], 1)
        self.assertEqual(metrics["first_request_prompt_tokens"], 34755)
        self.assertEqual(metrics["first_token_after_s"], 1.2)
        self.assertEqual(metrics["max_cached_tokens"], 34708)
        self.assertEqual(metrics["max_remaining_prefill_tokens"], 47)
        self.assertEqual(metrics["request_shapes"][0]["tools"], 35)

    def test_codex_agent_command_uses_litellm_profile_and_key(self):
        run = AgentRun(name="codex-litellm", agent="codex_cli", backend="litellm", model="qwen", profile="litellm")
        task = AgentTask(name="task", repo="/tmp/repo", prompt="fix it")
        with patch.dict("os.environ", {"LITELLM_API_KEY": "litellm-key"}, clear=False):
            command, env = _agent_command(run, task, Path("/tmp/repo"), {})
        self.assertEqual(command, ["codex", "-p", "litellm", "exec", "fix it"])
        self.assertEqual(env["OPENAI_API_KEY"], "litellm-key")
        self.assertEqual(env["LITELLM_API_KEY"], "litellm-key")
        self.assertNotIn("LMSTUDIO_API_KEY", env)

    def test_codex_agent_command_uses_lmstudio_profile_and_key(self):
        run = AgentRun(name="codex-lmstudio", agent="codex_cli", backend="lmstudio", model="qwen", profile="lmstudio")
        task = AgentTask(name="task", repo="/tmp/repo", prompt="fix it")
        with patch.dict("os.environ", {"LMSTUDIO_API_KEY": "lm-key"}, clear=False):
            command, env = _agent_command(run, task, Path("/tmp/repo"), {})
        self.assertEqual(command, ["codex", "-p", "lmstudio", "exec", "fix it"])
        self.assertEqual(env["LMSTUDIO_API_KEY"], "lm-key")
        self.assertNotIn("OPENAI_API_KEY", env)

    def test_claude_agent_command_uses_anthropic_env(self):
        run = AgentRun(name="claude", agent="claude_code", backend="rapid-mlx", model="qwen", args=["--flag"])
        task = AgentTask(name="task", repo="/tmp/repo", prompt="fix it")
        command, env = _agent_command(run, task, Path("/tmp/repo"), {})
        self.assertEqual(command, ["claude", "-p", "fix it", "--flag"])
        self.assertEqual(env["ANTHROPIC_MODEL"], "qwen")
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8000")


if __name__ == "__main__":
    unittest.main()
