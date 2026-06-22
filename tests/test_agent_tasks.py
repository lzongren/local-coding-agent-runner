import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from local_coding_agent_runner.agent_tasks import run_task
from local_coding_agent_runner.config import AgentRun, AgentTask


class AgentTaskTests(unittest.TestCase):
    def test_task_prompt_env_uses_public_name_and_legacy_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            workspace = Path(tmp) / "workspace"
            source.mkdir()
            workspace.mkdir()
            (source / "README.md").write_text("demo\n", encoding="utf-8")
            task = AgentTask(name="task", repo=str(source), prompt="do it")
            run = AgentRun(
                name="run",
                agent="command",
                start_backend=False,
                command=[
                    "python3",
                    "-c",
                    (
                        "import os; "
                        "assert os.environ['LOCAL_CODING_AGENT_RUNNER_TASK_PROMPT'] == 'do it'; "
                        "assert os.environ['LOCAL_LLM_TASK_PROMPT'] == 'do it'; "
                        "assert os.environ['LOCAL_CODING_AGENT_RUNNER_TASK_REPO']; "
                        "assert os.environ['LOCAL_LLM_TASK_REPO']; "
                        "print(os.environ['LOCAL_CODING_AGENT_RUNNER_TASK_PROMPT'])"
                    ),
                ],
            )

            record = run_task(task, workspace, run)

        self.assertTrue(record["ok"])
        self.assertEqual(record["agent_stdout"].strip(), "do it")

    def test_stop_after_cleanup_runs_when_agent_command_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            workspace = Path(tmp) / "workspace"
            source.mkdir()
            workspace.mkdir()
            (source / "README.md").write_text("demo\n", encoding="utf-8")
            task = AgentTask(name="task", repo=str(source), prompt="do it")
            run = AgentRun(name="run", agent="codex_cli", backend="lmstudio", model="qwen", stop_after=True)

            with patch("local_coding_agent_runner.agent_tasks.command_exists", return_value=False):
                with patch("local_coding_agent_runner.agent_tasks._prepare_backend", return_value={"backend": "lmstudio", "ok": True}):
                    with patch("local_coding_agent_runner.agent_tasks._agent_command", side_effect=RuntimeError("boom")):
                        with patch("local_coding_agent_runner.agent_tasks._stop_backend", return_value={"backend": "lmstudio", "message": "stopped"}) as stop:
                            record = run_task(task, workspace, run)

        self.assertFalse(record["ok"])
        self.assertEqual(record["error"], "boom")
        self.assertEqual(record["backend_stop"]["message"], "stopped")
        stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
