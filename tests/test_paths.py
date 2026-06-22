import os
import unittest
from pathlib import Path
from unittest.mock import patch

from local_coding_agent_runner.paths import default_rapid_mlx_bin


class PathTests(unittest.TestCase):
    def test_rapid_mlx_bin_env_override_wins(self):
        with patch.dict(os.environ, {"RAPID_MLX_BIN": "/opt/rapid-mlx"}, clear=False):
            with patch("local_coding_agent_runner.paths.shutil.which", return_value="/usr/local/bin/rapid-mlx"):
                self.assertEqual(default_rapid_mlx_bin(), Path("/opt/rapid-mlx"))

    def test_rapid_mlx_bin_uses_path(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("local_coding_agent_runner.paths.shutil.which", return_value="/usr/local/bin/rapid-mlx"):
                self.assertEqual(default_rapid_mlx_bin(), Path("/usr/local/bin/rapid-mlx"))

    def test_rapid_mlx_bin_falls_back_to_command_name(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("local_coding_agent_runner.paths.shutil.which", return_value=None):
                with patch("local_coding_agent_runner.paths.home", return_value=Path("/private/tmp/no-such-local-agent-home")):
                    self.assertEqual(default_rapid_mlx_bin(), Path("rapid-mlx"))


if __name__ == "__main__":
    unittest.main()
