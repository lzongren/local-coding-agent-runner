import sys
import unittest

from local_coding_agent_runner.proc import run_command


class ProcTests(unittest.TestCase):
    def test_run_command_returns_structured_timeout(self):
        result = run_command(
            [sys.executable, "-c", "import time; print('start'); time.sleep(2)"],
            timeout=0.1,
        )
        self.assertEqual(result.returncode, 124)
        self.assertFalse(result.ok)
        self.assertIn("timed out", result.stderr)


if __name__ == "__main__":
    unittest.main()
