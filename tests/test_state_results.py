import json
import tempfile
import unittest
from pathlib import Path

from local_coding_agent_runner.results import write_outputs
from local_coding_agent_runner.state import ManagedServer, StateStore


class StateAndResultTests(unittest.TestCase):
    def test_state_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.json")
            server = ManagedServer(
                backend="rapid-mlx",
                pid=123,
                model="qwen",
                host="127.0.0.1",
                port=8000,
                base_url="http://127.0.0.1:8000",
                log_file="/tmp/log",
                started_at=1.0,
                command=["rapid-mlx", "serve", "qwen"],
            )
            store.set_server(server)
            loaded = store.get_server("rapid-mlx")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.model, "qwen")

    def test_write_outputs(self):
        records = [
            {
                "type": "measurement",
                "suite": "suite",
                "run": "run",
                "backend": "rapid-mlx",
                "protocol": "anthropic_messages",
                "model": "qwen",
                "prompt": "p",
                "repetition": 1,
                "ok": True,
                "status": 200,
                "ttft_s": 0.1,
                "total_s": 1.0,
                "tokens_per_second": 10.0,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            jsonl, csv_path, md_path = write_outputs("suite", records, Path(tmp))
            self.assertTrue(jsonl.exists())
            self.assertTrue(csv_path.exists())
            self.assertTrue(md_path.exists())
            first = json.loads(jsonl.read_text(encoding="utf-8").splitlines()[0])
            csv_text = csv_path.read_text(encoding="utf-8")
            md_text = md_path.read_text(encoding="utf-8")
        self.assertEqual(first["run"], "run")
        self.assertEqual(first["developer_experience"]["verdict"], "supporting signal")
        self.assertIn("developer_experience_verdict", csv_text)
        self.assertIn("supporting signal", csv_text)
        self.assertIn("Inference", md_text)


if __name__ == "__main__":
    unittest.main()
